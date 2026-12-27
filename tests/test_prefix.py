"""Compare tree gradients to independent full-vocabulary PEFT and causal rows."""

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config

from hematrain.config import Train
from hematrain.prefix import MAX_NODES, check_model, pack
from hematrain.training import supervised_loss


def test_tree_ancestry_positions_and_target_multiplicity():
    # Histories 1-3-8 and 1-4-8 must be distinct despite identical last tokens.
    ids = torch.tensor([[1, 3, 8, 2, 0], [1, 4, 8, 2, 0], [1, 3, 8, 9, 2]])
    selected = ids[:, 1:] != 0
    batch = pack(ids, ids.ne(0), selected, "cpu")
    assert batch.input_ids.tolist() == [[1, 3, 8, 4, 8, 9]]
    assert batch.position_ids.tolist() == [[0, 1, 2, 1, 2, 3]]
    assert batch.keep[batch.selectors].tolist() == [0, 1, 2, 0, 3, 4, 0, 1, 2, 5]
    ancestors = [[0], [0, 1], [0, 1, 2], [0, 3], [0, 3, 4], [0, 1, 2, 5]]
    assert [row.nonzero().flatten().tolist() for row in batch.attention_mask[0, 0]] == ancestors


@pytest.mark.parametrize("cls", [LlamaConfig, Qwen2Config, Qwen3Config])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_shared_targets_match_full_ce_and_every_lora_gradient(cls, checkpoint):
    torch.manual_seed(105)
    config = cls(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        attention_dropout=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
        use_cache=False,
        tie_word_embeddings=False,
    )
    base = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    check_model(base.config)
    if checkpoint:
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "lm_head"],
        ),
    ).train()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.03)
    ids = torch.tensor([[1, 5, 6, 7, 8, 2, 2], [1, 5, 6, 9, 8, 2, 2], [1, 5, 6, 7, 8, 11, 2]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1]])
    labels = torch.tensor(
        [
            [-100, -100, -100, 7, 8, 2, -100],
            [-100, -100, -100, 9, 8, 2, -100],
            [-100, -100, -100, -100, 8, 11, 2],
        ]
    )
    ordinary = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    expected = F.cross_entropy(
        ordinary[:, :-1].reshape(-1, 64), labels[:, 1:].reshape(-1), reduction="sum"
    )
    expected.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    batch = dict(input_ids=ids, attention_mask=mask, labels=labels)
    sizes = []

    def see_tree(module, args, kwargs):
        sizes.append(tuple(kwargs["input_ids"].shape))

    hook = model.register_forward_pre_hook(see_tree, with_kwargs=True)
    actual = supervised_loss(model, batch, torch.device("cpu"), prefix_sharing=True)
    actual.backward()
    hook.remove()
    assert sizes == [(1, 8)]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    for name, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, gradients[name], rtol=3e-5, atol=1e-6)


def test_wide_and_long_trees_fall_back_before_quadratic_allocation(monkeypatch):
    import numpy as np

    monkeypatch.setattr(np, "eye", lambda *args, **kwargs: pytest.fail("allocated mask"))
    for rows, width in ((1, 64), (2, 32), (1, MAX_NODES + 2), (2, MAX_NODES), (32, 40), (128, 1024)):
        ids = torch.arange(rows * width).reshape(rows, width)
        assert pack(ids, torch.ones_like(ids), torch.ones_like(ids[:, 1:]), "cpu") is None


def test_opt_in_validation_and_replay_identity():
    job = {"data": "data", "output": "out", "steps": 2}
    standard = Train.parse(job)
    assert "prefix_sharing" not in standard.identity()
    assert "retain_rollout_weights" not in standard.identity()
    assert Train.parse({**job, "prefix_sharing": True}).identity() != standard.identity()
    for options in (
        {"prefix_sharing": 1},
        {"retain_rollout_weights": True},
        {"mode": "grpo", "retain_rollout_weights": True},
        {"strategy": "fsdp", "retain_rollout_weights": True},
    ):
        with pytest.raises(ValueError):
            Train.parse({**job, **options})
    config = dict(
        model_type="llama",
        attention_dropout=0,
        _attn_implementation="sdpa",
        rope_parameters={"rope_type": "default"},
    )
    for bad in (
        {"model_type": "unknown"},
        {"attention_dropout": 0.1},
        {"_attn_implementation": "eager"},
        {"layer_types": ["sliding_attention"]},
        {"rope_parameters": {"rope_type": "dynamic"}},
    ):
        with pytest.raises(ValueError, match="prefix_sharing"):
            check_model(SimpleNamespace(**{**config, **bad}))

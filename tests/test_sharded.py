from dataclasses import replace

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from hematrain.config import Train
from hematrain.model import load, tiny
from hematrain.sharded import BlockReader


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("family", ["llama", "mistral", "qwen2", "qwen3"])
def test_blockwise_load_matches_eager_on_multiple_files(tmp_path, tied, family):
    base, tok = tiny()
    if family != "llama":
        cfg = AutoConfig.for_model(
            family,
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            tie_word_embeddings=tied,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            use_cache=False,
        )
        base = AutoModelForCausalLM.from_config(cfg)
    base.config.tie_word_embeddings = tied
    if tied:
        base.tie_weights()
    base.save_pretrained(tmp_path, max_shard_size="32KB", safe_serialization=True)
    tok.save_pretrained(tmp_path)
    cfg = Train("data", "out", 3, model=str(tmp_path))
    normal, _ = load(cfg)
    lazy, _ = load(replace(cfg, strategy="fsdp"))
    assert all(p.is_meta for p in lazy.parameters() if not p.requires_grad)
    reader = BlockReader(lazy, cfg.model)
    for layer in lazy.get_base_model().model.layers:
        reader.materialize(layer)
        assert not any(p.is_meta for p in layer.parameters())
    assert lazy.get_base_model().model.embed_tokens.weight.is_meta
    reader.materialize(lazy)
    reader.check_complete(lazy)
    for (ka, a), (kb, b) in zip(normal.named_parameters(), lazy.named_parameters(), strict=True):
        assert ka == kb
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    ids = torch.tensor([[1, 45, 21, 32, 2]])
    torch.testing.assert_close(lazy(input_ids=ids).logits, normal(input_ids=ids).logits, rtol=0, atol=0)

    # A shared prefill for an unequal, left-padded batch must agree with the
    # distribution seen by the learner, including after the group diverges.
    from hematrain.training import _policy, decode_group

    lazy.eval()
    with torch.no_grad():
        ids = torch.tensor([[0, 1, 6], [1, 65, 11]]).repeat_interleave(3, dim=0)
        past = None
        for step in range(4):
            mask = ids.ne(0).long()
            ref = _policy(lazy, ids, mask).logits[:, -1:]
            logits, past = decode_group(lazy, ids, mask, past, 3)
            torch.testing.assert_close(logits, ref, rtol=1e-5, atol=1e-6)
            ids = torch.cat([ids, torch.arange(10, 16)[:, None] + step], dim=1)

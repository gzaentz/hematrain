import json
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from hematrain.data import BatchStream, JsonlDataset

pytest.importorskip("trl")
baseline = import_module("benchmarks.trl_baseline")


@pytest.fixture
def local_data(tmp_path):
    records = [
        {"prompt": "one two", "response": "three"},
        {"text": "one two three four"},
        {"prompt": "one", "response": "two three four"},
        {"text": "four three two"},
    ]
    (tmp_path / "train.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    cfg = SimpleNamespace(
        data=str(tmp_path),
        shards=["train.jsonl"],
        max_length=12,
        seed=19,
        lr=0.002,
        steps=2,
        prefetch=0,
        clip=0.0,
        device="cpu",
        dtype="float32",
        mode="sft",
    )
    vocab = {
        token: i
        for i, token in enumerate(["[PAD]", "[BOS]", "[EOS]", "[UNK]", "one", "two", "three", "four"])
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    return cfg, tokenizer


def make_model(cfg, tokenizer):
    torch.manual_seed(cfg.seed)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attention_dropout=0.0,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = get_peft_model(
        LlamaForCausalLM(config),
        LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    return model, tokenizer


def test_stream_preserves_native_order_and_labels(local_data):
    cfg, tokenizer = local_data
    with JsonlDataset(cfg.data, cfg.shards) as dataset:
        stream = BatchStream(
            dataset, tokenizer, mode="sft", max_length=cfg.max_length, batch_size=2, seed=cfg.seed
        )
        native = list(stream.batches(epoch=1, drop_last=True))
        batches = baseline.StreamBatches(stream, global_batch=2, micro_batch=1)
        batches.set_epoch(1)
        micros = list(batches)
        assert len(batches) == len(micros) == 4
        for i, batch in enumerate(native):
            pair = micros[2 * i : 2 * i + 2]
            assert torch.equal(torch.cat([m["input_ids"] for m in pair]), batch["input_ids"])
            assert torch.equal(torch.cat([m["attention_mask"] for m in pair]), batch["attention_mask"])
            expected = batch["labels"].clone()
            expected[:, 0] = -100
            assert torch.equal(torch.cat([m["labels"] for m in pair]), expected)


def test_paired_stream_matches_rank_collation_and_drops_global_tail(local_data):
    cfg, tokenizer = local_data
    from pathlib import Path

    Path(cfg.data, "train.jsonl").write_text(
        "".join(
            json.dumps({"prompt": "one " * (i % 5 + 1), "response": "two " * (i % 3 + 1)}) + "\n"
            for i in range(19)
        ),
        encoding="utf-8",
    )
    with JsonlDataset(cfg.data, cfg.shards) as dataset:
        stream = BatchStream(
            dataset, tokenizer, mode="sft", max_length=cfg.max_length, batch_size=2, seed=cfg.seed
        )
        for epoch in (0, 1, 2):
            for rank in (0, 1):
                native = stream.batches(epoch=epoch, rank=rank, world_size=2, drop_last=True)
                batches = baseline.StreamBatches(
                    stream, global_batch=8, micro_batch=2, rank=rank, world_size=2
                )
                batches.set_epoch(epoch)
                actual = list(batches)
                assert len(actual) == len(batches) == 4  # Two updates, two microbatches each.
                try:
                    for i, batch in enumerate(actual):
                        expected = next(native)
                        assert expected["positions"] == [4 * i + rank, 4 * i + rank + 2]
                        assert torch.equal(batch["input_ids"], expected["input_ids"])
                        assert torch.equal(batch["attention_mask"], expected["attention_mask"])
                        labels = expected["labels"].clone()
                        labels[:, 0] = -100
                        assert torch.equal(batch["labels"], labels)
                finally:
                    native.close()


def test_real_trl_peft_training_matches_native(local_data):
    cfg, tokenizer = local_data
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model, _ = make_model(cfg, tokenizer)
        native = deepcopy(model)
        optimizer = torch.optim.AdamW(
            (p for p in native.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=0.0
        )
        measured_tokens = 0
        last_loss = None
        with JsonlDataset(cfg.data, cfg.shards) as dataset:
            stream = BatchStream(
                dataset, tokenizer, mode="sft", max_length=cfg.max_length, batch_size=2, seed=cfg.seed
            )
            step = 0
            for epoch in range(2):
                for batch in stream.batches(epoch=epoch, drop_last=True):
                    labels = batch["labels"]
                    denominator = labels[:, 1:].ne(-100).sum()
                    optimizer.zero_grad()
                    total = torch.tensor(0.0)
                    for row in range(2):
                        logits = native(
                            input_ids=batch["input_ids"][row : row + 1],
                            attention_mask=batch["attention_mask"][row : row + 1],
                        ).logits
                        loss = (
                            torch.nn.functional.cross_entropy(
                                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                labels[row : row + 1, 1:].reshape(-1),
                                ignore_index=-100,
                                reduction="sum",
                            )
                            / denominator
                        )
                        total += loss.detach()
                        loss.backward()
                    optimizer.step()
                    if step >= 1:
                        measured_tokens += denominator.item()
                    last_loss = total.item()
                    step += 1
                    if step == cfg.steps + 1:
                        break
                if step == cfg.steps + 1:
                    break
        report = baseline.run_baseline(
            cfg,
            {"global_batch": 2, "micro_batch": 1},
            warmup=1,
            model_loader=lambda _: (model, tokenizer),
        )
        assert report["steps"] == 2
        assert len(report["warmup_losses"]) == 1 and len(report["losses"]) == 2
        assert report["samples"] == 4
        assert report["tokens"] == measured_tokens
        assert report["seconds"] > 0 and report["tokens_per_second"] > 0
        assert report["peak_rss_bytes"] > 0 and report["peak_cuda_bytes"] == 0
        assert report["final_loss"] == pytest.approx(last_loss, abs=1e-5)
        for (name, actual), (_, expected) in zip(
            model.named_parameters(), native.named_parameters(), strict=True
        ):
            assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5), name
    finally:
        torch.set_num_threads(previous_threads)


def test_baseline_rejects_invalid_batches(local_data):
    cfg, tokenizer = local_data
    with pytest.raises(ValueError, match="positive multiple"):
        baseline.run_baseline(
            cfg, {"global_batch": 3, "micro_batch": 2}, 0, model_loader=lambda _: (None, tokenizer)
        )


def test_shared_loss_scaling_matches_full_logits(local_data, monkeypatch):
    cfg, tokenizer = local_data
    model, _ = make_model(cfg, tokenizer)
    measurements = baseline.Measurements()
    trainer = SimpleNamespace(
        args=SimpleNamespace(average_tokens_across_devices=True), measurements=measurements
    )
    monkeypatch.setattr(baseline.dist, "get_world_size", lambda: 2)
    ids = torch.tensor([[1, 4, 5, 2], [1, 6, 7, 2]])
    labels = torch.tensor([[-100, -100, 5, 2], [-100, 6, 7, 2]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}
    logits = model(input_ids=ids, attention_mask=inputs["attention_mask"], use_cache=False).logits
    expected = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), reduction="sum"
    ) * (2 / 9)
    observed = baseline.SharedLossSFTTrainer.compute_loss(
        trainer, model, inputs, num_items_in_batch=torch.tensor(9)
    )
    torch.testing.assert_close(observed, expected)
    assert measurements.tokens.item() == 5 and measurements.samples == 2
    assert observed.requires_grad
    with pytest.raises(ValueError, match="global target count"):
        baseline.SharedLossSFTTrainer.compute_loss(trainer, model, inputs)

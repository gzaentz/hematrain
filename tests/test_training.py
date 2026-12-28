import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hematrain.config import Train
from hematrain.grpo import grpo_loss, make_rollout
from hematrain.model import export, load
from hematrain.training import _policy, append_metrics, decode_group, lease, supervised_loss


def test_lease_requires_exclusive_managed_output(tmp_path):
    root = tmp_path / "job"
    with lease(root):
        marker = (root / ".writer").read_bytes()
        with pytest.raises(ValueError, match="another writer"):
            with lease(root):
                pytest.fail("overlapping writers")
        append_metrics(root, {"step": 5})
    with lease(root):
        assert (root / ".writer").read_bytes() != marker
        append_metrics(root, {"step": 6})
    assert (root / "metrics.jsonl").read_text().splitlines() == ['{"step": 5}', '{"step": 6}']
    bad = tmp_path / "bad"
    bad.mkdir()
    file = bad / "metrics.jsonl"
    file.write_text("dataset")
    with pytest.raises(ValueError, match="empty"):
        with lease(bad):
            pytest.fail("claimed a dataset")
    assert file.read_text() == "dataset"
    (bad / ".writer").write_text("other project")
    with pytest.raises(ValueError, match="ownership"):
        with lease(bad):
            pytest.fail("claimed someone else's lock")
    assert (bad / ".writer").read_text() == "other project"


@pytest.mark.parametrize("writable", [0o720, 0o702, 0o777])
def test_untrusted_writer_cannot_replace_lease(tmp_path, writable):
    root = tmp_path / "job"
    with lease(root):
        pass
    root.chmod(writable)
    with pytest.raises(ValueError, match="writable"):
        with lease(root):
            pytest.fail("accepted an output where another user could replace the lock")
    root.chmod(0o700)
    (root / ".writer").chmod(writable)
    with pytest.raises(ValueError, match="regular file"):
        with lease(root):
            pytest.fail("accepted a shared writable marker")


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("name", [".writer", "metrics.jsonl"])
def test_no_appending_through_links(tmp_path, hard, name):
    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "other"
    target.write_text("private")
    (os.link if hard else os.symlink)(target, root / name)
    with pytest.raises((OSError, ValueError)):
        if name == ".writer":
            with lease(root):
                pytest.fail("locked someone else's file")
        else:
            append_metrics(root, {"step": 1})
    assert target.read_text() == "private"


def test_warm_start_verifies_original_base(tmp_path):
    cfg = Train("data", "output", 1)
    model, _ = load(cfg)
    adapter = {k: p.detach() for k, p in model.named_parameters() if p.requires_grad}
    path = export(model, adapter, tmp_path, 1, "a" * 64)
    with pytest.raises(ValueError, match="base_id"):
        load(replace(cfg, adapter=str(path), seed=cfg.seed + 1))
    with pytest.raises(ValueError, match="target modules missing"):
        load(replace(cfg, targets=["q_proj", "made_up_projection"]))


@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_target_only_vocab_projection_matches_full_gradients(activation_checkpointing):
    cfg = Train(
        "data",
        "out",
        1,
        activation_checkpointing=activation_checkpointing,
        targets=["q_proj", "v_proj", "lm_head"],
    )
    model, _ = load(cfg)
    model.train()
    ids = torch.tensor([[1, 5, 9, 2, 0], [1, 11, 18, 24, 2]])
    mask = (ids != 0).long()
    labels = torch.tensor([[-100, -100, 9, 2, -100], [-100, -100, -100, 24, 2]])
    batch = dict(input_ids=ids, attention_mask=mask, labels=labels)
    expected = F.cross_entropy(
        model(input_ids=ids, attention_mask=mask).logits[:, :-1].reshape(-1, 100),
        labels[:, 1:].reshape(-1),
        reduction="sum",
    )
    expected.backward()
    grads = [p.grad.clone() for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    actual = supervised_loss(model, batch, torch.device("cpu"))
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for p, grad in zip((p for p in model.parameters() if p.requires_grad), grads, strict=True):
        torch.testing.assert_close(p.grad, grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("rows,keep", [(1, 2), (3, 0), (3, 1), (3, 3), (3, 5), (3, 8)])
def test_linux_cpu_policy_suffix_avoids_strided_projection(monkeypatch, rows, keep):
    monkeypatch.setattr("hematrain.training.sys", SimpleNamespace(platform="linux"))
    model, _ = load(Train("data", "out", 1, mode="grpo", targets=["q_proj", "v_proj", "lm_head"]))
    model.eval()
    ids = torch.tensor([[0, 0, 1, 7, 2], [1, 4, 9, 8, 2], [0, 1, 3, 4, 2]])[:rows]
    mask = ids.ne(0).long()
    parameters = [p for p in model.parameters() if p.requires_grad]
    expected = _policy(model, ids, mask).logits[:, -keep:]
    reference = torch.autograd.grad(expected.square().mean(), parameters)
    seen = []

    def capture(_, args):
        seen.append((args[0].shape[:2], args[0].is_contiguous()))

    handle = model.get_output_embeddings().register_forward_pre_hook(capture)
    actual = _policy(model, ids, mask, keep=keep).logits
    handle.remove()
    torch.testing.assert_close(actual, expected)
    gradients = torch.autograd.grad(actual.square().mean(), parameters)
    for a, b in zip(gradients, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert [shape for shape, _ in seen] == [expected.shape[:2]]
    if 1 < keep < ids.size(1):
        assert seen[0][1]


def test_prefill_once_per_prompt_and_causal_suffix():
    model, tokenizer = load(Train("data", "out", 1, mode="grpo"))
    model.eval()
    ids = torch.tensor([[0, 1, 6], [1, 65, 11]])
    mask = (ids != 0).long()
    groups, length = 3, 5
    shapes = []

    def record(_, args, kwargs):
        shapes.append(tuple(kwargs["input_ids"].shape))

    def forward(tokens, attention):
        return _policy(model, tokens, attention)

    def suffix(tokens, attention):
        return _policy(model, tokens, attention, keep=length + 1)

    def rollout(decode_forward=None):
        return make_rollout(
            forward,
            ids,
            mask,
            ["1", "2"],
            tokenizer,
            generator=torch.Generator().manual_seed(11),
            num_generations=groups,
            max_new_tokens=length,
            decode_forward=decode_forward,
        )

    expected = rollout()
    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    actual = rollout(lambda a, b, cache: decode_group(model, a, b, cache, groups))
    hook.remove()
    assert shapes == [(2, 3)] + [(6, 1)] * (length - 1)
    torch.testing.assert_close(actual.input_ids, expected.input_ids, rtol=0, atol=0)
    torch.testing.assert_close(actual.old_logps, expected.old_logps, rtol=1e-5, atol=1e-6)
    actual.advantages = torch.tensor([-1.0, 0.0, 1.0] * 2)
    loss, metrics = grpo_loss(suffix, actual)
    ref, reference_metrics = grpo_loss(forward, actual)
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(metrics["ratio_mean"], reference_metrics["ratio_mean"])
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in model.parameters())


@pytest.mark.parametrize("fail", [False, True])
def test_slow_export_signals_progress_and_completion_to_peers(monkeypatch, fail):
    from types import SimpleNamespace

    import hematrain.training as trainer

    # A multi-phase export lasting 12 s with a 5 s watchdog. Neither rank
    # should wait the full 12 s, and a failed writer must wake its peers.
    now, rank = 0, 0
    sent, pulses = [], [[], []]

    def notify(status, src):
        nonlocal now
        assert src == 0
        if not rank:
            sent.append((now, status.item()))
        else:
            now, value = sent.pop(0)
            status.fill_(value)

    def emit(*args, progress):
        nonlocal now
        for _ in range(3):
            now += 4
            progress()
        if fail:
            raise ValueError("bad export")
        return "delivered"

    monkeypatch.setattr(trainer, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(trainer, "pulse", lambda: pulses[rank].append(now))
    monkeypatch.setattr(trainer, "export", emit)
    monkeypatch.setattr(trainer.dist, "broadcast", notify)
    monkeypatch.setattr(trainer.dist, "get_rank", lambda: rank)
    for rank in (0, 1):
        now = 0
        args = (None, {}, "out", 1, "hash", "cpu")
        if fail:
            with pytest.raises(
                ValueError if not rank else RuntimeError, match="bad export|failed to publish"
            ):
                trainer._publish(*args)
        else:
            assert trainer._publish(*args) == (None if rank else "delivered")
    assert not sent and pulses[0] == pulses[1] == [0, 4, 8, 12, 12]


def test_recovery_waits_for_expiring_lease_without_breaking_it(tmp_path, monkeypatch):
    import fcntl

    import hematrain.training as trainer

    root = tmp_path / "job"
    original = fcntl.flock
    calls = []

    def delayed(fd, operation):
        calls.append(operation)
        if len(calls) == 1:
            raise BlockingIOError()
        original(fd, operation)

    monkeypatch.setattr(trainer.fcntl, "flock", delayed)
    monkeypatch.setattr(trainer.time, "sleep", lambda seconds: None)
    with lease(root, wait_seconds=10):
        assert calls == [fcntl.LOCK_EX | fcntl.LOCK_NB] * 2


def test_replica_digest_includes_frozen_state_metadata_and_tying():
    import copy

    from hematrain.distributed import replica_digest

    model = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
    model.register_buffer("rotation", torch.tensor(0.5), persistent=False)
    model.requires_grad_(False)
    model.alias = model.weight
    expected = replica_digest(model)
    for change in ("data", "shape", "stride", "trainable", "buffer", "alias", "order"):
        other = copy.deepcopy(model)
        assert replica_digest(other) == expected
        if change == "data":
            other.weight[0, 0].add_(1)
        if change == "shape":
            other.weight.data = other.weight.data.reshape(4, 16)
        if change == "stride":
            other.weight.data = other.weight.data.T.contiguous().T
        if change == "trainable":
            other.bias.requires_grad_(True)
        if change == "buffer":
            other.rotation.add_(1.0)
        if change == "alias":
            other.alias = torch.nn.Parameter(other.weight.clone(), requires_grad=False)
        if change == "order":
            other._parameters["weight"] = other._parameters.pop("weight")
        assert replica_digest(other) != expected, change


def test_replica_mismatch_stops_before_ddp(monkeypatch):
    import hematrain.distributed as distributed

    monkeypatch.setattr(distributed.dist, "get_world_size", lambda *_: 2)
    monkeypatch.setattr(distributed, "gather", lambda t: [t, t ^ 1])
    monkeypatch.setattr(distributed, "DDP", lambda *a, **kw: pytest.fail("wrapped mismatched weights"))
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="loaded model tensors"):
        distributed.wrap(model, Train("data", "out", 1), torch.device("cpu"), {})

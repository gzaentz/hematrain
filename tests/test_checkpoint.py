import hashlib
import json

import pytest
import torch

import hematrain.checkpoint as checkpoint
from hematrain.checkpoint import (
    CheckpointError,
    CheckpointMismatch,
    CheckpointStore,
    fingerprint_run,
)


@pytest.fixture
def store(tmp_path):
    return CheckpointStore(
        tmp_path / "shared" / "run",
        run_fingerprint=fingerprint_run({"base": "rev-1", "seed": 7}),
        keep_last=2,
    )


def save(store, step):
    return store.save(
        rank=0,
        step=step,
        data_cursor={"epoch": 1, "offset": step},
        adapter_state={"lora.A": torch.tensor([step, 2.0], requires_grad=True)},
        optimizer_state={
            "state": {0: {"step": torch.tensor(step)}},
            "param_groups": [{"lr": 0.01, "betas": (0.9, 0.99)}],
        },
        rng_states={0: {"torch": torch.get_rng_state()}, 1: {"python": (3, (1, 2), None)}},
        training_state={"scheduler": {"last_epoch": step}},
    )


def test_fingerprint_is_stable_and_sensitive():
    assert fingerprint_run({"a": 1, "b": [2]}) == fingerprint_run({"b": [2], "a": 1})
    assert fingerprint_run({"a": 1}) != fingerprint_run({"a": 2})
    with pytest.raises(TypeError):
        fingerprint_run({"a": float("nan")})


def test_round_trip_and_explicit_rank_guard(store):
    with pytest.raises(ValueError, match="rank zero"):
        store.save(rank=1, step=0, data_cursor={}, adapter_state={}, optimizer_state={}, rng_states={})
    assert not store.root.exists()
    path = save(store, 5)
    assert path.is_dir()
    result = store.load_latest()
    assert store.loaded_digest == hashlib.sha256((path / "state.pt").read_bytes()).hexdigest()
    assert result["step"] == 5 and result["data_cursor"]["offset"] == 5
    assert result["run_fingerprint"] == store.run_fingerprint
    assert result["adapter_state"]["lora.A"].tolist() == [5, 2]
    assert not result["adapter_state"]["lora.A"].requires_grad
    assert result["optimizer_state"]["param_groups"][0]["betas"] == (0.9, 0.99)
    assert set(result["rng_states"]) == {0, 1}
    assert result["training_state"]["scheduler"]["last_epoch"] == 5
    with pytest.raises(CheckpointError, match="exceed"):
        save(store, 5)


def test_empty_and_wrong_run_fail_closed(store):
    assert store.load_latest_or_none() is None
    with pytest.raises(CheckpointError):
        store.load_latest()
    save(store, 1)
    other = CheckpointStore(store.root, run_fingerprint=fingerprint_run({"base": "other"}))
    with pytest.raises(CheckpointMismatch):
        other.load_latest_or_none()
    with pytest.raises(CheckpointMismatch):
        save(other, 2)
    assert store.load_latest()["step"] == 1


@pytest.mark.parametrize("damage", ["payload", "manifest", "missing"])
def test_corruption_falls_back_and_can_republish_same_step(store, damage):
    save(store, 1)
    latest = save(store, 2)
    if damage == "payload":
        (latest / "state.pt").write_bytes(b"bad")
    elif damage == "manifest":
        (latest / "manifest.json").write_text("{")
    else:
        (latest / "state.pt").unlink()
    with pytest.warns(RuntimeWarning, match="Skipping invalid"):
        assert store.load_latest()["step"] == 1
    save(store, 2)
    assert store.load_latest()["step"] == 2


def test_all_corrupt_raises(store):
    path = save(store, 1)
    (path / "state.pt").write_bytes(b"bad")
    with pytest.warns(RuntimeWarning), pytest.raises(CheckpointError, match="No recoverable"):
        store.load_latest_or_none()


def test_interrupted_write_leaves_previous_checkpoint(store, monkeypatch):
    save(store, 1)

    def fail_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.torch, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        save(store, 2)
    assert store.load_latest()["step"] == 1
    assert not list(store.root.glob(".blood-pending-*"))


def test_failed_publication_leaves_previous_checkpoint(store, monkeypatch):
    save(store, 1)

    def fail_rename(*args, **kwargs):
        raise OSError("rename failed")

    monkeypatch.setattr(checkpoint.os, "rename", fail_rename)
    with pytest.raises(OSError, match="rename failed"):
        save(store, 2)
    assert store.load_latest()["step"] == 1
    assert not list(store.root.glob(".blood-pending-*"))


def test_retention_and_unrelated_files(store):
    first = save(store, 1)
    second = save(store, 2)
    unrelated = store.root / "notes.txt"
    unrelated.write_text("keep")
    third = save(store, 3)
    assert not first.exists()
    assert second.exists() and third.exists()
    assert unrelated.read_text() == "keep"
    (second / "user-notes.txt").write_text("keep")
    save(store, 4)
    assert (second / "user-notes.txt").read_text() == "keep"


def test_interrupted_first_write_is_empty_and_cleanup_is_scoped(store):
    store.root.mkdir(parents=True)
    (store.root / checkpoint._LOCK).touch()
    assert store.load_latest_or_none() is None
    (store.root / checkpoint._RUN).write_text(
        json.dumps({"version": 1, "run_fingerprint": store.run_fingerprint})
    )
    ident = "a" * 32
    pending = store.root / (".blood-pending-" + ident)
    pending.mkdir()
    (pending / "owner.json").write_text(json.dumps(store._owner(ident)))
    (pending / "state.pt").write_bytes(b"partial")
    foreign = store.root / (".blood-pending-" + "b" * 32)
    foreign.mkdir()
    (foreign / "user-file").write_text("keep")
    assert store.load_latest_or_none() is None
    save(store, 1)
    assert not pending.exists()
    assert (foreign / "user-file").read_text() == "keep"


def test_symlink_payload_rejected_and_never_deleted(store, tmp_path):
    save(store, 1)
    latest = save(store, 2)
    external = tmp_path / "external"
    external.write_bytes(b"keep")
    (latest / "state.pt").unlink()
    (latest / "state.pt").symlink_to(external)
    with pytest.warns(RuntimeWarning):
        assert store.load_latest()["step"] == 1
    save(store, 3)
    assert external.read_bytes() == b"keep"


class NotAllowed:
    pass


def test_restricted_loader_even_with_matching_digest(store):
    path = save(store, 1)
    payload = path / "state.pt"
    torch.save({"bad": NotAllowed()}, payload)
    manifest = json.loads((path / "manifest.json").read_text())
    data = payload.read_bytes()
    manifest.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.warns(RuntimeWarning), pytest.raises(CheckpointError, match="No recoverable"):
        store.load_latest()


def test_state_rejects_nonprimitive_objects(store):
    with pytest.raises(TypeError, match="Unsupported checkpoint state"):
        store.save(
            rank=0,
            step=1,
            data_cursor={},
            adapter_state={"a": torch.zeros(1)},
            optimizer_state={"bad": NotAllowed()},
            rng_states={0: {}},
        )
    assert not store.root.exists()


def test_async_owns_snapshot_and_never_acknowledges_before_publication(store, monkeypatch):
    from threading import Event

    entered, release = Event(), Event()
    original = store._publish

    def delayed(snapshot):
        entered.set()
        if not release.wait(timeout=10):
            raise RuntimeError("test release timeout")
        return original(snapshot)

    monkeypatch.setattr(store, "_publish", delayed)
    writer = checkpoint.CheckpointWriter(store, background=True, initial=0)
    t = torch.tensor([1.0])
    cursor = {"position": 8}
    try:
        writer.save(
            rank=0,
            step=1,
            data_cursor=cursor,
            adapter_state={"a": t},
            optimizer_state={"moment": t},
            rng_states={"cpu": t},
        )
        assert entered.wait(timeout=10)
        t.fill_(22)
        cursor["position"] = 99
        writer.poll()
        assert writer.durable_step == 0
        assert store.load_latest_or_none() is None
    finally:
        release.set()
        writer.close()
    assert writer.durable_step == 1
    state = store.load_latest()
    assert state["adapter_state"]["a"].item() == state["optimizer_state"]["moment"].item() == 1
    assert state["data_cursor"]["position"] == 8


def test_async_write_error_stops_next_save_and_preserves_previous(store, monkeypatch):
    save(store, 1)

    def fail(snapshot):
        raise OSError("simulated disk full")

    monkeypatch.setattr(store, "_publish", fail)
    writer = checkpoint.CheckpointWriter(store, background=True, initial=1)
    try:
        save(writer, 2)
        with pytest.raises(OSError, match="simulated disk full"):
            save(writer, 3)
    finally:
        writer.close()
    assert writer.durable_step == 1 and store.load_latest()["step"] == 1


def test_async_final_waits_and_leaves_no_pending_state(store):
    writer = checkpoint.CheckpointWriter(store, background=True, initial=0)
    try:
        save(writer, 1)
        writer.save(
            rank=0,
            step=2,
            final=True,
            adapter_state={"a": torch.ones(1)},
            data_cursor={},
            optimizer_state={},
            rng_states={"cpu": torch.get_rng_state()},
        )
        assert writer.durable_step == 2 and writer.pending is None
        assert store.load_latest()["step"] == 2
    finally:
        writer.close()

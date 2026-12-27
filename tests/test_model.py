import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file

import hematrain.model as models
from hematrain.config import Train


@pytest.fixture
def cfg(tmp_path):
    return Train(
        data=str(tmp_path / "unused"),
        output=str(tmp_path / "out"),
        steps=1,
        lora_rank=2,
        lora_alpha=4,
        targets=["q_proj", "v_proj", "lm_head"],
    )


@pytest.fixture
def trained(cfg):
    model, _ = models.load(cfg)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=0.1)
    adapter = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    return model.eval(), adapter


def test_peft_export_and_warm_start_preserve_logits(cfg, trained, tmp_path):
    model, adapter = trained
    fingerprint = "a" * 64
    dest = models.export(model, adapter, tmp_path, 12, fingerprint)
    assert models.export(model, adapter, tmp_path, 12, fingerprint) == dest
    warm, _ = models.load(replace(cfg, adapter=str(dest)))
    warm.eval()
    torch.manual_seed(cfg.seed)
    base, _ = models.tiny()
    portable = PeftModel.from_pretrained(base, str(dest), local_files_only=True).eval()
    inputs = torch.tensor([[1, 7, 8, 9]])
    with torch.no_grad():
        expected = model(inputs).logits
        torch.testing.assert_close(warm(inputs).logits, expected)
        torch.testing.assert_close(portable(inputs).logits, expected)


def test_export_rejects_corruption_and_changed_identity(cfg, trained, tmp_path):
    model, adapter = trained
    dest = models.export(model, adapter, tmp_path, 1, "a" * 64)
    with pytest.raises(ValueError, match="run_fingerprint"):
        models.export(model, adapter, tmp_path, 1, "b" * 64)
    changed = {k: v.clone() for k, v in adapter.items()}
    changed[next(iter(changed))].add_(1)
    with pytest.raises(ValueError, match="adapter_digest"):
        models.export(model, changed, tmp_path, 1, "a" * 64)
    weights = dest / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="manifest"):
        models.export(model, adapter, tmp_path, 1, "a" * 64)
    with pytest.raises(ValueError, match="manifest"):
        models.load(replace(cfg, adapter=str(dest)))


def test_warm_start_checks_marker_digest_against_weights(cfg, trained, tmp_path):
    model, adapter = trained
    dest = models.export(model, adapter, tmp_path, 1, "a" * 64)
    path = dest / "hematrain.json"
    marker = json.loads(path.read_text())
    marker["adapter_digest"] = "b" * 64
    path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="digest does not match"):
        models.load(replace(cfg, adapter=str(dest)))


def test_no_overwrite_even_if_destination_appears_during_publish(trained, tmp_path, monkeypatch):
    model, adapter = trained
    publish = models._rename_noreplace

    def race(stage, dest):
        dest.mkdir()
        publish(stage, dest)

    monkeypatch.setattr(models, "_rename_noreplace", race)
    with pytest.raises(ValueError):
        models.export(model, adapter, tmp_path, 1, "a" * 64)
    assert (tmp_path / "adapter-000000000001").is_dir()
    assert not list((tmp_path / "adapter-000000000001").iterdir())
    assert not list(tmp_path.glob(".export-*"))


@pytest.mark.parametrize(
    "key,value",
    [
        ("use_rslora", True),
        ("use_dora", True),
        ("lora_dropout", 0.1),
        ("rank_pattern", {"q_proj": 3}),
        ("alpha_pattern", {"q_proj": 8}),
        ("modules_to_save", ["lm_head"]),
        ("bias", "all"),
        ("init_lora_weights", "pissa"),
        ("target_modules", ["q_proj", "v_proj", "lm_head", "k_proj"]),
        ("unknown_feature", True),
    ],
)
def test_reject_unsupported_warm_start_settings(cfg, trained, tmp_path, key, value):
    model, adapter = trained
    exported = models.export(model, adapter, tmp_path / "published", 1, "a" * 64)
    external = tmp_path / "external"
    shutil.copytree(exported, external)
    (external / "hematrain.json").unlink()
    path = external / "adapter_config.json"
    config = json.loads(path.read_text())
    config[key] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="adapter"):
        models.load(replace(cfg, adapter=str(external)))


def test_reject_missing_or_extra_tensors(cfg, trained, tmp_path):
    model, adapter = trained
    exported = models.export(model, adapter, tmp_path / "published", 1, "a" * 64)
    external = tmp_path / "external"
    shutil.copytree(exported, external)
    (external / "hematrain.json").unlink()
    path = external / "adapter_model.safetensors"
    weights = load_file(path)
    weights.pop(next(iter(weights)))
    save_file(weights, path)
    with pytest.raises(ValueError, match="missing parameters"):
        models.load(replace(cfg, adapter=str(external)))


def test_nested_shards_are_hashed(tmp_path):
    root = tmp_path / "model"
    shard = root / "nested" / "part.safetensors"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"first")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer.weight": "nested/part.safetensors"}})
    )
    before = models.directory_digest(str(root))
    shard.write_bytes(b"second")
    assert models.directory_digest(str(root)) != before


@pytest.mark.parametrize(
    "shard",
    [
        "../outside.safetensors",
        "/tmp/outside.safetensors",
        "nested/../part.safetensors",
        "C:\\outside.safetensors",
        "nested//part.safetensors",
    ],
)
def test_weight_index_rejects_escapes(tmp_path, shard):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": shard}}))
    with pytest.raises(ValueError, match="unsafe weight shard"):
        models.directory_digest(str(tmp_path))


def test_hf_snapshot_blob_links_are_supported_but_other_escapes_rejected(tmp_path):
    cache = tmp_path / "models--org--model"
    root = cache / "snapshots" / ("a" * 40)
    blobs = cache / "blobs"
    root.mkdir(parents=True)
    blobs.mkdir()
    blob = blobs / ("b" * 64)
    blob.write_bytes(b"weights")
    (root / "model.safetensors").symlink_to(Path("../../blobs") / blob.name)
    digest = models.directory_digest(str(root))
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "model.safetensors").write_bytes(b"weights")
    assert models.directory_digest(str(copy)) == digest
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    (root / "config.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes snapshot"):
        models.directory_digest(str(root))


def test_unverified_external_adapter_requires_opt_in(cfg, trained, tmp_path):
    model, adapter = trained
    exported = models.export(model, adapter, tmp_path / "published", 1, "a" * 64)
    (exported / "hematrain.json").unlink()
    external = replace(cfg, adapter=str(exported))
    with pytest.raises(ValueError, match="no verified base ID"):
        models.load(external)
    warm, _ = models.load(replace(external, allow_unverified_adapter=True))
    for name, p in warm.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p, adapter[name])


def test_kl_reference_frozen_at_warm_start_and_excluded_from_export(cfg, trained, tmp_path):
    from hematrain.training import reference_policy

    model, adapter = trained
    exported = models.export(model, adapter, tmp_path / "published", 1, "a" * 64)
    job = replace(cfg, mode="grpo", beta=0.1, adapter=str(exported))
    policy, _ = models.load(job)
    policy.eval()
    x = torch.tensor([[1, 45, 15, 44, 2]])
    with torch.no_grad():
        initial = policy(x).logits
        with reference_policy(policy):
            assert not any(p.requires_grad for p in policy.parameters())
            torch.testing.assert_close(policy(x).logits, initial)
        active = {k: p for k, p in policy.named_parameters() if p.requires_grad}
        assert set(active) == set(adapter)
        for p in active.values():
            p.add_(0.05)
        assert not torch.allclose(initial, policy(x).logits)
        with reference_policy(policy):
            torch.testing.assert_close(policy(x).logits, initial)
        with pytest.raises(RuntimeError, match="injected"):
            with reference_policy(policy):
                raise RuntimeError("injected")
        assert policy.active_adapter == "default"
        updated = models.export(policy, active, tmp_path / "updated", 2, "b" * 64)
        assert not (updated / "reference").exists()
        base_kl, _ = models.load(replace(job, kl_reference="base"))
        with reference_policy(base_kl):
            assert not torch.allclose(base_kl(x).logits, initial)


def test_nfs_atomic_link_is_portable_and_never_replaced(cfg, trained, tmp_path, monkeypatch):
    import errno

    model, adapter = trained

    def unsupported(*args):
        raise OSError(errno.EINVAL, "no RENAME_NOREPLACE")

    monkeypatch.setattr(models, "_rename_noreplace", unsupported)
    output = tmp_path / "shared"
    dst = models.export(model, adapter, output, 15, "b" * 64)
    assert dst.is_symlink() and dst.resolve().parent == output.resolve()
    original = dst.readlink()
    assert models.export(model, adapter, output, 15, "b" * 64) == dst
    assert dst.readlink() == original
    warm, _ = models.load(replace(cfg, adapter=str(dst)))
    torch.manual_seed(cfg.seed)
    base, _ = models.tiny()
    portable = PeftModel.from_pretrained(base, str(dst), local_files_only=True).eval()
    ids = torch.tensor([[1, 7, 8, 9]])
    with torch.no_grad():
        torch.testing.assert_close(portable(ids).logits, warm.eval()(ids).logits)
    with pytest.raises(ValueError, match="run_fingerprint"):
        models.export(model, adapter, output, 15, "a" * 64)
    assert dst.readlink() == original
    for name in ("../other", "/tmp", ".export-000000000014-abcdef12", ".export-000000000015-abc/in"):
        dst.unlink()
        dst.symlink_to(name)
        with pytest.raises(ValueError, match="publication"):
            models.load(replace(cfg, adapter=str(dst)))


@pytest.mark.parametrize("stale", [False, True])
def test_nfs_lost_reply_preserves_published_weights(trained, tmp_path, monkeypatch, stale):
    import errno

    model, adapter = trained
    publish = models._publish_directory

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "unsupported")

    def lost(source, dest):
        publish(source, dest)
        if stale:

            def negative_lookup(*args, **kwargs):
                raise FileNotFoundError(errno.ENOENT, "negative cache")

            monkeypatch.setattr(models.os, "readlink", negative_lookup)
        raise OSError(errno.EIO, "reply lost")

    monkeypatch.setattr(models, "_rename_noreplace", unsupported)
    monkeypatch.setattr(models, "_publish_directory", lost)
    with pytest.raises(OSError, match="reply lost"):
        models.export(model, adapter, tmp_path, 1, "a" * 64)
    monkeypatch.undo()
    path = models.export(model, adapter, tmp_path, 1, "a" * 64)
    assert path.is_symlink() and (path / "adapter_model.safetensors").is_file()


def test_nfs_existing_empty_directory_is_never_replaced(trained, tmp_path, monkeypatch):
    import errno

    model, adapter = trained

    def conflict(source, dest):
        dest.mkdir()
        raise OSError(errno.EINVAL, "no support")

    monkeypatch.setattr(models, "_rename_noreplace", conflict)
    with pytest.raises(ValueError, match="missing export files"):
        models.export(model, adapter, tmp_path, 1, "a" * 64)
    assert not list((tmp_path / "adapter-000000000001").iterdir())
    assert not list(tmp_path.glob(".export-*"))


def test_export_sends_progress_during_large_file_hash(tmp_path):
    import hashlib

    contents = b"x" * (2 * 1024 * 1024 + 3)
    path = tmp_path / "weights"
    path.write_bytes(contents)
    pulses = []
    assert models._file_hash(path, lambda: pulses.append(True)) == {
        "size": len(contents),
        "sha256": hashlib.sha256(contents).hexdigest(),
    }
    assert len(pulses) == 3


@pytest.mark.parametrize("nested", [False, True])
def test_grpo_never_crosses_longrope_boundary(cfg, monkeypatch, nested):
    tiny, tokenizer = models.tiny()
    spec = {"rope_type": "longrope", "original_max_position_embeddings": 144}
    tiny.config.rope_parameters = {"full_attention": spec} if nested else spec
    monkeypatch.setattr(models, "tiny", lambda: (tiny, tokenizer))
    job = replace(cfg, mode="grpo", max_length=128, max_new_tokens=17)
    with pytest.raises(ValueError, match="LongRoPE"):
        models.load(job)
    models._check_rollout_positions(tiny.config, 144)
    del spec["original_max_position_embeddings"]
    with pytest.raises(ValueError, match="LongRoPE"):
        models._check_rollout_positions(tiny.config, 144)


@pytest.mark.parametrize("force_link", [False, True])
def test_relative_output_and_absolute_temp_directory(trained, tmp_path, monkeypatch, force_link):
    import errno

    monkeypatch.chdir(tmp_path)
    if force_link:

        def unsupported(*args):
            raise OSError(errno.ENOTSUP, "link publication")

        monkeypatch.setattr(models, "_rename_noreplace", unsupported)
    model, adapter = trained
    path = models.export(model, adapter, Path("runs/copy"), 24, "c" * 64)
    assert path == Path("runs/copy/adapter-000000000024")
    assert (path / "adapter_model.safetensors").is_file()
    assert path.is_symlink() is force_link
    assert models.export(model, adapter, tmp_path / "runs/copy", 24, "c" * 64).samefile(path)
    with pytest.raises(ValueError, match="distinct names"):
        models._publish_directory(path, path.absolute())
    with pytest.raises(ValueError, match="one directory"):
        models._publish_directory(path, tmp_path / "another")

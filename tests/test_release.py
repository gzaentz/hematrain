import json

import pytest

from tools.release import check_members, digest, verify_binary, verify_linux_receipts


@pytest.mark.parametrize("unsafe", [["worker.py", "scratch.json"], ["worker.py"] * 2, []])
def test_build_includes_exact_inventory_once(unsafe):
    check_members("wheel", ["worker.py"], {"worker.py"})
    with pytest.raises(ValueError, match="inventory"):
        check_members("wheel", unsafe, {"worker.py"})


def test_binary_label_cannot_substitute_for_architecture(tmp_path):
    artifact = tmp_path / "launcher"
    artifact.write_bytes(b"hematrain 0.1.0-rc.1")
    artifact.chmod(0o755)
    with pytest.raises(ValueError, match="linux-x64"):
        verify_binary(artifact, "linux-x64", "0.1.0-rc.1")


@pytest.mark.parametrize("changed", ["worker", "linux-arm64", "linux-x64"])
def test_release_matches_measured_bits(tmp_path, changed):
    files = {k: tmp_path / k for k in ("worker", "linux-arm64", "linux-x64")}
    for k, path in files.items():
        path.write_bytes(k.encode())
    wheel = files["worker"]
    arm = dict(
        worker=wheel.name, worker_sha256=digest(wheel), launcher_sha256=digest(files["linux-arm64"])
    )
    x64 = {
        "worker": wheel.name,
        wheel.name + "_sha256": digest(wheel),
        "hematrain-linux-x64_sha256": digest(files["linux-x64"]),
    }
    (tmp_path / "linux-retention.json").write_text(json.dumps(arm))
    (tmp_path / "linux-x64.json").write_text(json.dumps(x64))
    verify_linux_receipts(wheel, files, tmp_path)
    files[changed].write_bytes(b"rebuilt")
    with pytest.raises(ValueError, match="differs from tested"):
        verify_linux_receipts(wheel, files, tmp_path)

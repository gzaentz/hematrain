import pytest

from tools.release import check_members, verify_binary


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

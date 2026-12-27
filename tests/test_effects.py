"""Compile forbidden changes against the actual Blood service boundary."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.blood_toolchain import VERSION

local = Path(f".tools/blood-{VERSION}/blood").resolve()
compiler = os.getenv("BLOOD") or (str(local) if local.is_file() else shutil.which("blood"))


@pytest.mark.skipif(not compiler, reason="install the pinned Blood compiler to check effects")
@pytest.mark.parametrize(
    ("service", "call"),
    [
        ("Fs", 'read_text("denied")?'),
        ("Net", "socket(.V4, .Stream)?"),
        ("Env", 'var("DENIED")'),
        ("Process", "self_path()?"),
    ],
)
def test_index_cannot_acquire_services(tmp_path, service, call):
    # Copy only package text. Compile the changed code without ever running it.
    for source in Path("conductor").glob("*.blood"):
        shutil.copyfile(source, tmp_path / source.name)
    index = tmp_path / "index.blood"
    signature, body = index.read_text().split("pub fn index_stream()", 1)
    marker = "let s = Scan {}"
    assert marker in body
    changed = body.replace(marker, f"let _ = std.sys.{service}.{call}\n    {marker}", 1)
    index.write_text(signature + "pub fn index_stream()" + changed)
    result = subprocess.run(
        [compiler, "check", "--no-color"], cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    diagnostic = result.stdout + result.stderr
    assert result.returncode != 0
    assert "service_wiring" in diagnostic and f"needs `std.sys.{service}`" in diagnostic, diagnostic
    assert "conductor.index_stream" in diagnostic, diagnostic

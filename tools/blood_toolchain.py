#!/usr/bin/env python3
"""Install the pinned compiler locally. No shell installer or global changes."""

import hashlib
import platform
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "0.0.25"
PINS = {
    "macos-arm64": "d480f13c805a11a829297fd5dcc9cb0cef71fbcbbacae87725dd3edaabdbe566",
    "linux-arm64": "68a0dd09f4386ee8a39c4120857e015fc94afa1830ca98341bb7a0fb294b2249",
    "linux-x86_64": "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84",
}


def main():
    system = platform.system().lower().replace("darwin", "macos")
    arch = platform.machine().lower().replace("aarch64", "arm64")
    target = system + "-" + arch
    if target not in PINS:
        raise SystemExit(f"no pinned toolchain for {target}")
    root = Path(".tools")
    root.mkdir(exist_ok=True)
    dest = root / f"blood-{VERSION}"
    if dest.exists():
        raise SystemExit(f"{dest} exists. Use make build, or move it aside before reinstalling.")
    url = (
        f"https://github.com/anomalyco/blood/releases/download/v{VERSION}/"
        f"blood-{VERSION}-{target}.tar.gz"
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "compiler.tar.gz"
        with urllib.request.urlopen(url, timeout=120) as response, path.open("xb") as out:
            shutil.copyfileobj(response, out)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != PINS[target]:
                raise SystemExit("Blood compiler checksum mismatch")
        stage = Path(tmp) / "toolchain"
        with tarfile.open(path, "r:gz") as archive:
            archive.extractall(stage, filter="data")
        stage.rename(dest)
    print(f"Blood {VERSION} ready in {dest}")


if __name__ == "__main__":
    main()

"""Assemble verified native launcher bundles alongside the sdist and worker wheel."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import platform
import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHES = {"linux-x64": 62, "linux-arm64": 183, "macos-arm64": 0x0100000C}
INSTALL = """# Start here

Use a clean Python 3.12 environment. First install the PyTorch 2.16 build
matching your hardware, then run these commands from this folder.

    python -m pip install wheels/hematrain-*.whl
    export HEMATRAIN_PYTHON="$(command -v python)"
    bin/hematrain plan examples/local.json
    bin/hematrain qualify examples/local.json
    bin/hematrain run examples/local.json
    bin/hematrain run examples/grpo.json

Read docs/operations.md and SECURITY.md before connecting workers.
The trainer consumes real compute. The offline plan runs without workers.
Source builds and development tests use the separate source distribution.
"""


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_members(artifact, names, expected):
    """Refuse stale build output and untracked files picked up by a manifest glob."""
    actual = set(names)
    if len(actual) != len(names) or expected != actual:
        raise ValueError(
            f"unexpected {artifact} inventory: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}, duplicate entries={len(names) - len(actual)}"
        )


def verify_binary(path, target, label):
    with path.open("rb") as stream:
        head = stream.read(64)
    if target.startswith("linux"):
        ok = head[:6] == b"\x7fELF\x02\x01" and int.from_bytes(head[18:20], "little") == ARCHES[target]
    else:
        ok = head[:4] == b"\xcf\xfa\xed\xfe" and int.from_bytes(head[4:8], "little") == ARCHES[target]
    if (
        not ok
        or not os.access(path, os.X_OK)
        or ("hematrain " + label).encode() not in path.read_bytes()
    ):
        raise ValueError(f"expected executable HemaTrain {label} for {target} at {path}")


def member(archive, name, payload, *, executable=False):
    info = tarfile.TarInfo(name)
    info.mode = 0o755 if executable else 0o644
    info.size = len(payload)
    info.mtime = 0
    archive.addfile(info, io.BytesIO(payload))


def build_bundle(out, name, source, wheel, binary):
    target = out / (name + ".tar.gz")
    with (
        target.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as gzip_stream,
    ):
        with tarfile.open(fileobj=gzip_stream, mode="w") as archive:
            member(archive, name + "/bin/hematrain", binary.read_bytes(), executable=True)
            member(archive, name + "/wheels/" + wheel.name, wheel.read_bytes())
            member(archive, name + "/INSTALL.md", INSTALL.encode())
            for path in source:
                member(
                    archive,
                    name + "/" + path.as_posix(),
                    path.read_bytes(),
                    executable=os.access(path, os.X_OK),
                )
    with tarfile.open(target, "r:gz") as check:
        expected = {name + "/bin/hematrain": binary, name + "/wheels/" + wheel.name: wheel}
        if len(check.getmembers()) != len(source) + 3:
            raise ValueError("incomplete bundle")
        for key, path in expected.items():
            stream = check.extractfile(key)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != digest(path):
                raise ValueError("bundle failed read-back")
    return target


def verify_linux_receipts(wheel, launchers, receipts):
    """Require the same artifacts exercised on each Linux architecture."""
    import json

    arm = json.loads((receipts / "linux-retention.json").read_bytes())
    x64 = json.loads((receipts / "linux-x64.json").read_bytes())
    if not (
        arm["worker"] == x64["worker"] == wheel.name
        and arm["worker_sha256"] == x64[wheel.name + "_sha256"] == digest(wheel)
    ):
        raise ValueError("release wheel differs from tested Linux worker")
    expected = {
        "linux-arm64": arm["launcher_sha256"],
        "linux-x64": x64["hematrain-linux-x64_sha256"],
    }
    for target, value in expected.items():
        if target not in launchers or digest(launchers[target]) != value:
            raise ValueError(f"release launcher differs from tested {target} binary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launchers", nargs="*", help="target=path, otherwise bundle the current host")
    parser.add_argument(
        "--match-linux",
        action="store_true",
        help="require the worker and both Linux binaries to match release measurements",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    label = version.replace("rc", "-rc.")
    out = Path("dist")
    wheel = out / f"hematrain-{version}-py3-none-any.whl"
    sdist = out / f"hematrain-{version}.tar.gz"
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode().strip("\0").split("\0")
    worker = {name for name in files if name.startswith("hematrain/") and name.endswith(".py")}
    if "hematrain/worker.py" not in worker:
        raise ValueError("missing worker source in Git")
    with zipfile.ZipFile(wheel) as archive:
        metadata = {
            f"hematrain-{version}.dist-info/{name}"
            for name in ("METADATA", "RECORD", "top_level.txt", "WHEEL", "licenses/LICENSE")
        }
        check_members(wheel, archive.namelist(), worker | metadata)
        if archive.testzip() is not None:
            raise ValueError("wheel CRC error")
        license_path = f"hematrain-{version}.dist-info/licenses/LICENSE"
        if archive.read(license_path) != Path("LICENSE").read_bytes():
            raise ValueError("stale wheel license")
        for path in map(Path, worker):
            if path.is_symlink() or archive.read(str(path)) != path.read_bytes():
                raise ValueError(f"stale worker wheel: {path}")

    # Restrict release inputs to the tracked, reviewed source tree.
    source = []
    for filename in sorted(files):
        path = Path(filename)
        if path.parts[0] in {
            "docs",
            "examples",
            "conductor",
            "third_party",
            "benchmarks",
            "tools",
            "tests",
        } or filename in {"README.md", "SECURITY.md", "CHANGELOG.md", "LICENSE"}:
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"invalid source for release bundle: {path}")
            source.append(path)
    required = {Path("LICENSE"), Path("third_party/blood/LICENSE"), Path("examples/local.json")}
    if not required.issubset(source):
        raise ValueError("missing required notices or examples in Git")
    with tarfile.open(sdist, "r:gz") as archive:
        tracked = (
            {str(p) for p in source} | worker | {"Makefile", "pyproject.toml", "uv.lock", "MANIFEST.in"}
        )
        metadata = {"PKG-INFO", "setup.cfg"} | {
            "hematrain.egg-info/" + name
            for name in (
                "PKG-INFO",
                "SOURCES.txt",
                "requires.txt",
                "top_level.txt",
                "dependency_links.txt",
            )
        }
        if any(
            not (m.isfile() or m.isdir()) or ".." in Path(m.name).parts or m.name.startswith("/")
            for m in archive
        ):
            raise ValueError("unexpected path or special file in source distribution")
        check_members(
            sdist,
            [m.name for m in archive if m.isfile()],
            {f"hematrain-{version}/{item}" for item in tracked | metadata},
        )
        for path in map(Path, tracked):
            stream = archive.extractfile(f"hematrain-{version}/{path}")
            if stream is None or stream.read() != path.read_bytes():
                raise ValueError(f"stale source distribution: {path}")
    host = (
        platform.system().lower().replace("darwin", "macos")
        + "-"
        + platform.machine().lower().replace("aarch64", "arm64").replace("x86_64", "x64")
    )
    artifacts = [wheel, sdist]
    launchers = {}
    for arg in args.launchers or [host + "=bin/hematrain"]:
        target, _, value = arg.partition("=")
        if target not in ARCHES or target in launchers:
            parser.error("expected unique target=path for " + ", ".join(ARCHES))
        binary = Path(value)
        verify_binary(binary, target, label)
        launchers[target] = binary
    if args.match_linux:
        verify_linux_receipts(wheel, launchers, ROOT / "benchmarks/results/rc2")
    for target, binary in launchers.items():
        artifacts.append(build_bundle(out, f"hematrain-{label}-{target}", source, wheel, binary))
    checks = "".join(f"{digest(path)}  {path.name}\n" for path in sorted(artifacts))
    (out / "SHA256SUMS").write_text(checks, encoding="ascii")
    print(checks, end="")


if __name__ == "__main__":
    main()

"""Read-only receipt collection for the two-guest CPU experiment in docs/vm-lab.md.

The controller has preconfigured pinned aliases hta and htb. This tool never
starts training, mutates remote state or interrupts guests.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .compare import write_new
from .crossover import check_peer_digests, worker_source_digest
from .pretrained import DIGESTS, MODEL, REVISION, evaluate, public_splits, read_model

HOSTS = ("hta", "htb")
RUNTIME = (
    b"""
import hashlib, json, platform, torch, transformers, peft, hematrain
from importlib.metadata import version
from pathlib import Path
"""
    + inspect.getsource(worker_source_digest).encode()
    + b"""
packages = ("torch", "peft", "transformers", "tokenizers", "accelerate")
print(json.dumps(dict(kernel=platform.release(), arch=platform.machine(), python=platform.python_version(),
    dependencies={name: version(name) for name in packages},
    torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__, hematrain=hematrain.__version__,
    worker_source_sha256=worker_source_digest(Path(hematrain.__file__).parent))))
"""
)


def fetch(host, *command, script=None):
    # Only fixed commands and paths from this experiment, never interpolated log contents.
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-T", "--", host, *command],
        input=script or b"",
        capture_output=True,
        timeout=180,
        check=True,
    ).stdout


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def boot(host):
    return fetch(host, "sha256sum", "/proc/sys/kernel/random/boot_id").split()[0].decode()


def launches(path, host):
    return [line.split()[0] for line in fetch(host, "cat", path).decode().splitlines()]


def runtime(host):
    return json.loads(fetch(host, "/opt/ht/py/bin/python", "-", script=RUNTIME))


def wheel_source_digest(wheel):
    with zipfile.ZipFile(wheel) as archive:
        return worker_source_digest(zipfile.Path(archive, "hematrain/"))


def check_runtimes(runtimes, expected_source=None):
    if len(runtimes) != 2:
        raise ValueError("expected two guest runtimes")
    identities = [{k: v for k, v in r.items() if k != "kernel"} for r in runtimes]
    source = identities[0].get("worker_source_sha256", "")
    if (
        len(source) != 64
        or any(c not in "0123456789abcdef" for c in source)
        or identities[0] != identities[1]
        or (expected_source is not None and source != expected_source)
    ):
        raise ValueError("guest runtime or installed worker source mismatch")


def witness(folder):
    records = []
    for host, count in zip(HOSTS, (13, 7), strict=True):
        fingerprint = boot(host)
        info = fetch(host, "uname", "-srmi").decode().strip()
        runs = {}
        for layout in ("plain", "shared"):
            seen = launches(f"/opt/ht/launch-{layout}.boots", host)
            if seen != [fingerprint] * count:
                raise ValueError(f"unexpected node launches for {host}/{layout}")
            report = folder / f"scale-{layout}.json"
            runs[layout] = dict(
                id=json.loads(report.read_bytes())["id"], launches=len(seen), report=digest(report)
            )
        files = ["sft/train.jsonl", "grpo/train.jsonl", *("model/" + k for k in DIGESTS)]
        physical = fetch(host, "sha256sum", *("/opt/ht/" + f for f in files), "/usr/local/bin/hematrain")
        inputs = {p: h for h, p in (line.split() for line in physical.decode().splitlines())}
        fs, options = fetch(host, "findmnt", "-n", "-o", "FSTYPE,OPTIONS", "/mnt/ht").decode().split()
        # Keep the relevant mount options, excluding private addresses.
        mount = sorted(set(options.split(",")) & {"vers=4.2", "hard", "rw", "proto=tcp"})
        if fs != "nfs4" or len(mount) != 4:
            raise ValueError("expected writable NFSv4.2 clients with hard TCP mounts")
        records.append(
            dict(
                boot=fingerprint,
                kernel=info,
                runs=runs,
                inputs=inputs,
                runtime=runtime(host),
                nfs4=mount,
            )
        )
    check_peer_digests([entry["boot"] for entry in records])
    check_runtimes([entry["runtime"] for entry in records])
    if records[0]["inputs"] != records[1]["inputs"]:
        raise ValueError("guest input or launcher hashes disagree")
    write_new(folder / "boots.json", records)


def capture(folder, records, request_stop):
    """Time from requesting a stop to the surviving worker's next ready event."""
    outage = {}
    started = time.perf_counter()
    with (folder / "loss.jsonl").open("x") as log:
        for line in records:
            log.write(line)
            log.flush()
            if not line.startswith('{"event"'):
                continue
            row = json.loads(line)
            if (
                row["event"] == "step"
                and not outage
                and row["world"] == 2
                and row["attempt"] == 0
                and 6 <= row["step"] < 14
                and row["durable_step"] >= 4
            ):
                outage.update(after_step=row["step"], durable=row["durable_step"])
                stopped = time.perf_counter()
                observation = request_stop()
                if observation is not None:
                    outage["hypervisor"] = observation
            elif row["event"] == "ready" and outage and row["world"] == 1:
                outage.update(restored=row["step"], seconds_to_ready=time.perf_counter() - stopped)
            elif row["event"] == "done":
                outage.update(done=row, elapsed_seconds=time.perf_counter() - started)
    if (
        "restored" not in outage
        or "done" not in outage
        or outage["done"]["step"] != 16
        or outage["restored"] < outage["durable"]
        or outage["restored"] != outage["done"]["resumed_from"]
    ):
        raise ValueError("did not recover the full policy after writer loss")
    write_new(folder / "failure.json", outage)
    return outage


def alert():
    print(
        "Requesting power-off of disposable hta now. Use the separate VM console.",
        file=sys.stderr,
        flush=True,
    )


def events(folder, label):
    records = (folder / (label + ".jsonl")).read_text().splitlines()
    return [json.loads(line) for line in records if line.startswith('{"event"')]


def grade(adapter, model, held_out, step, fingerprint, base_id):
    from hematrain.model import _verify_export

    with TemporaryDirectory() as tmp:
        export = Path(tmp)
        for file in ("adapter_config.json", "adapter_model.safetensors", "hematrain.json", "README.md"):
            (export / file).write_bytes(fetch("htb", "cat", adapter + "/" + file))
        manifest = _verify_export(export, step=step, fingerprint=fingerprint, base_id=base_id)
        score = evaluate(model, export, held_out=held_out, batch_size=16)
        return dict(
            evaluation=score,
            manifest=manifest,
            adapter_sha256=digest(export / "adapter_model.safetensors"),
        )


def collect(args):
    from hematrain.model import directory_digest

    folder = args.lab
    boots = json.loads((folder / "boots.json").read_bytes())
    ids = [record["boot"] for record in boots]
    check_peer_digests(ids)
    if ids[1] != boot("htb"):
        raise ValueError("survivor boot changed")
    runtimes = [record["runtime"] for record in boots]
    check_runtimes(runtimes, wheel_source_digest(args.wheel))
    survivor_runtime = runtime("htb")
    if survivor_runtime != runtimes[1]:
        raise ValueError("survivor runtime changed")
    for b in (4, 8):
        trial = json.loads((folder / f"vm-crossover-{b}.json").read_bytes())
        if trial["environment"]["boot_digests"] != ids:
            raise ValueError("crossover boot IDs disagree")
    outage = json.loads((folder / "failure.json").read_bytes())
    sft, policy = events(folder, "sft"), events(folder, "loss")
    if [r["step"] for r in sft if r["event"] == "step"] != list(range(1, 145)):
        raise ValueError("incomplete SFT")
    updates = {r["step"]: r for r in policy if r["event"] == "step"}
    read_model(args.model)
    base = directory_digest(str(args.model))
    splits = public_splits(args.banking77)
    hashes = [
        hashlib.sha256("".join(json.dumps(row) + "\n" for row in rows).encode()).hexdigest()
        for rows in splits
    ]
    assessment = {}
    for name, log, step in (("shared", sft, 144), ("policy", policy, 16)):
        path = f"/mnt/ht/{name}/adapter-{step:012d}"
        if log[-1]["adapter"] != path:
            raise ValueError("unexpected adapter destination")
        assessment[name] = grade(path, args.model, splits[2], step, log[0]["fingerprint"], base)
        print(name, assessment[name]["evaluation"]["exact_with_eos"], "of 160", flush=True)
    return dict(
        boot_digests=ids,
        scale_witness=boots,
        split_sha256=hashes,
        snapshot=MODEL,
        revision=REVISION,
        seed=42,
        outage_boots=[launches(f"/mnt/ht/launch-loss-{h}.boots", "htb") for h in HOSTS],
        worker_sha256=digest(args.wheel),
        launcher_sha256=digest(args.binary),
        image_sha256=digest(args.image),
        runtime=survivor_runtime,
        topology=args.topology,
        storage=args.storage,
        assessment=assessment,
        sft=dict(
            ready=sft[0],
            steps=[e for e in sft if e["event"] == "step"],
            done=sft[-1],
            reopened=events(folder, "sft-reopen")[-1],
        ),
        outage=outage,
        grpo=policy,
        reopened=events(folder, "reopened"),
        committed_completions=int(sum(r["sequence_count"] for r in updates.values())),
        committed_tokens=sum(r["tokens"] for r in updates.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path, required=True)
    sub = p.add_subparsers(dest="phase", required=True)
    sub.add_parser("witness", help="read both kernel identities and launch counts before the outage")
    sub.add_parser(
        "capture", help="capture a GRPO stream on stdin and time a separately operated outage"
    )
    parser = sub.add_parser("grade", help="verify exports and score on the controller after the outage")
    for flag in ("image", "wheel", "binary", "model", "banking77"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("topology", "storage"):
        parser.add_argument("--" + flag, required=True)
    args = p.parse_args()
    if args.phase == "witness":
        witness(args.lab)
    elif args.phase == "capture":
        capture(args.lab, sys.stdin, alert)
    else:
        receipt = collect(args)
        from .report import check_guest_run

        check_guest_run(receipt)
        write_new(args.lab / "vm-loss.json", receipt)


if __name__ == "__main__":
    main()

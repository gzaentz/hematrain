#!/usr/bin/env python3
"""Disposable OpenSSH lab for the Blood controller and two real network peers.

Run from the repo root. Requires a Linux binary matching the Docker architecture.
No host mounts, published ports, existing credentials or host SSH configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import uuid
from contextlib import ExitStack
from functools import partial
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, help="dedicated Docker context")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument(
        "--wheel", type=Path, help="install the packaged worker offline instead of copying sources"
    )
    parser.add_argument(
        "--async-checkpoint",
        action="store_true",
        help="kill after observing the first durable async publication",
    )
    parser.add_argument("--image", default="hematrain-lab:local")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--prefix-sharing", action="store_true", help="enable sharing in recovery jobs")
    parser.add_argument(
        "--retain-rollout-weights",
        action="store_true",
        help="retain sharded decode weights in recovery jobs",
    )
    parser.add_argument("--strategy", choices=["ddp", "fsdp", "hsdp", "diloco"], default="ddp")
    parser.add_argument(
        "--spare", action="store_true", help="start a replacement host instead of shrinking"
    )
    parser.add_argument(
        "--grpo", action="store_true", help="run a GRPO phase with the recovered adapter"
    )
    parser.add_argument(
        "--loss-phase",
        choices=("sft", "grpo"),
        default="sft",
        help="inject the host failure in this phase (requires --grpo for policy training)",
    )
    parser.add_argument(
        "--qualify", action="store_true", help="exercise all legal failover placements first"
    )
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--kill-controller",
        action="store_true",
        help="power off the controller during SFT, verify worker shutdown and explicitly relaunch",
    )
    parser.add_argument("--compare", type=int, default=0, help="alternating trials against ordinary DDP")
    parser.add_argument(
        "--compare-with",
        choices=("diloco", "fp16", "fp16-prefix", "int8", "int12", "prefix"),
        default="diloco",
    )
    parser.add_argument("--compare-only", action="store_true", help="end after traffic comparison")
    parser.add_argument(
        "--banking77", type=Path, help="public data for the prefix or FP16 workflow comparison"
    )
    parser.add_argument("--model", type=Path, help="compare with the pinned local SmolLM2 snapshot")
    parser.add_argument(
        "--limited-image", help="tc helper for a 5 Mbit/s, 20 ms egress link per isolated training peer"
    )
    args = parser.parse_args()
    if args.report and (os.path.lexists(args.report) or not args.report.parent.is_dir()):
        parser.error("use a new report name in an existing directory")
    if args.report:
        from benchmarks.compare import write_new
    if args.compare and (args.prefix_sharing or args.retain_rollout_weights):
        parser.error("use --compare-with prefix to measure an optimization in isolation")
    if args.retain_rollout_weights and (args.strategy not in ("fsdp", "hsdp") or not args.grpo):
        parser.error("weight retention requires a sharded GRPO phase")
    if args.compare_with == "prefix":
        if not args.model or not args.banking77 or args.compare % 2 or args.limited_image:
            parser.error("prefix needs --model, --banking77 and paired runs on the direct link")
    elif args.banking77 or args.compare_with == "fp16-prefix":
        if (
            args.compare_with not in ("fp16", "fp16-prefix")
            or not args.model
            or not args.banking77
            or args.compare != 3
            or not args.limited_image
        ):
            parser.error(
                "public FP16 needs --compare-with fp16 or fp16-prefix, --banking77, "
                "--model, --compare 3 and --limited-image"
            )
    if args.loss_phase == "grpo" and (not args.grpo or args.compare_only):
        parser.error("--loss-phase grpo requires a GRPO training phase")
    if args.kill_controller and (args.spare or args.compare or args.loss_phase != "sft"):
        parser.error("controller loss uses two live peers and no additional injected faults")
    if args.async_checkpoint and args.compare:
        parser.error("communication comparisons use synchronous checkpoints")
    if args.compare_with != "diloco" and not args.compare:
        parser.error("--compare-with requires --compare")
    if (args.compare_only or args.limited_image) and not args.compare:
        parser.error("--compare-only and --limited-image require --compare")
    if args.limited_image and not args.compare_only:
        parser.error("the constrained link is scoped to --compare-only")
    if args.model:
        if not args.compare_only or args.workers != 1 or args.spare:
            parser.error("the pretrained comparison requires --compare-only and two single-rank peers")
        from benchmarks.pretrained import DIGESTS, read_model, records

        read_model(args.model)
    if args.compare < 0 or args.compare > 20:
        parser.error("compare must be between 0 and 20")
    docker = ["docker", "--context", args.context]
    tag = f"ht-{uuid.uuid4().hex[:10]}"
    peers = [f"{tag}-n{i}" for i in range(3 if args.spare else 2)]
    control = f"{tag}-control"
    results = {
        "topology": "isolated Linux containers on one Docker host",
        "strategy": args.strategy,
        "spare": args.spare,
        "workers_per_host": args.workers,
        "async_checkpoint": args.async_checkpoint,
        "worker": args.wheel.name if args.wheel else "source",
        "loss_phase": args.loss_phase,
    }

    if args.kill_controller:
        results["lost_role"] = "controller"
    if args.compare_only:
        results = {"topology": results["topology"]}

    results["launcher_sha256"] = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    if args.wheel:
        results["worker_sha256"] = hashlib.sha256(args.wheel.read_bytes()).hexdigest()

    def run(*cmd, stdin=None, fail=True, timeout=90):
        return subprocess.run(
            [*docker, *cmd], input=stdin, capture_output=True, text=True, check=fail, timeout=timeout
        ).stdout.strip()

    def execute(name, *cmd, user="trainer", stdin=None, timeout=90):
        return run("exec", "-i", "--user", user, name, *cmd, stdin=stdin, timeout=timeout)

    def deliver(name, source, target, digest):
        run("cp", str(source), f"{name}:{target}")
        if execute(name, "sha256sum", "--", target).split()[0] != digest:
            raise RuntimeError(f"lab copy changed: {source.name}")

    def write(name, path, text):
        execute(name, "sh", "-c", 'umask 077; cat > "$1"', "write", path, stdin=text)

    def verify_idle(peer, output):
        # Run inside the dedicated training container, never on the host.
        # Do not launch replacements while a stranded worker can still write.
        execute(
            peer,
            "python3",
            "-c",
            """
import fcntl, psutil, sys, time
end = time.monotonic() + 20
while True:
    peers = [p for p in psutil.process_iter(["cmdline"])
             if {"hematrain.worker", "hematrain.fleet"} & set(p.info["cmdline"] or [])]
    if not peers:
        break
    if time.monotonic() >= end:
        raise RuntimeError("worker or supervisor still live after loss of controller")
    time.sleep(0.2)
with open(sys.argv[1] + "/.writer", "r+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
""",
            output,
        )

    def launch(mode, job, *, kill=False):
        write(control, "/home/trainer/job.json", json.dumps(job))
        t0 = time.perf_counter()
        events = []
        killed = None
        resumed = None
        controller_fault = kill and args.kill_controller
        for leg in range(2 if controller_fault else 1):
            with subprocess.Popen(
                [
                    *docker,
                    "exec",
                    "--user",
                    "trainer",
                    control,
                    "/usr/local/bin/hematrain",
                    mode,
                    "/home/trainer/job.json",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ) as proc:
                for line in proc.stdout:
                    if not line.startswith('{"event"'):
                        print(line.rstrip(), flush=True)
                        continue
                    event = json.loads(line)
                    events.append(event)
                    if event["event"] != "step" or event["committed"]:
                        print(line.rstrip(), flush=True)
                    if (
                        kill
                        and event["event"] == "step"
                        and event["durable_step"] >= 4
                        and event["step"] < job["train"]["steps"]
                        and killed is None
                    ):
                        results["observed_step_at_loss"] = event["step"]
                        results["durable_step_at_loss"] = event["durable_step"]
                        killed = time.perf_counter()
                        run("kill", control if controller_fault else peers[0])
                    if killed and event["event"] == "ready" and resumed is None:
                        resumed = time.perf_counter()
                        results["restart_seconds"] = round(resumed - killed, 4)
                        results["recovered_step"] = event["step"]
                        results["recovered_world"] = event["world"]
                status = proc.wait(timeout=20)
            if controller_fault and leg == 0:
                if not killed or status != 137 or events[-1]["event"] == "done":
                    raise RuntimeError("controller fault did not interrupt a running job")
                for peer in peers:
                    verify_idle(peer, job["train"]["output"])
                results["idle_peers_with_free_lock"] = len(peers)
                results["idle_seconds"] = round(time.perf_counter() - killed, 4)
                results["relaunch"] = "explicit"
                run("start", control)
            elif status:
                raise RuntimeError(f"{mode} failed with status {status}")
        if mode == "run" and not args.compare_only:
            ready = [row for row in events if row["event"] == "ready"]
            for key in ("prefix_sharing", "retain_rollout_weights"):
                if not ready or any(row[key] != job["train"].get(key, False) for row in ready):
                    raise RuntimeError(f"unexpected {key} setting after recovery")
        if mode == "run" and job["train"]["output"].startswith("/shared/compare"):
            if not events or events[-1]["event"] != "done":
                raise RuntimeError("benchmark failed")
            return events
        results[mode if mode != "run" else job["train"].get("mode", "sft")] = {
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "events": events,
        }
        if kill:
            if (
                not resumed
                or results["recovered_step"] < results["durable_step_at_loss"]
                or results["recovered_world"]
                != args.workers * (2 if args.spare or controller_fault else 1)
                or results["recovered_step"] >= job["train"]["steps"]
            ):
                raise RuntimeError("did not resume the published checkpoint with the expected placement")
        if mode == "qualify":
            proof = [e for e in events if e["event"] == "qualified"]
            if [e["world"] for e in proof] != [
                args.workers * n for n in ([2, 2, 1] if args.spare else [2, 1])
            ]:
                raise RuntimeError("did not exercise all drill placements")
            if any(
                e["weights_saved"] or e["resumed_from"] or e["tokens"] != 8 * e["local_steps"]
                for e in proof
            ):
                raise RuntimeError("qualification mutated state or changed the batch")
            if execute(peers[0], "ls", "-A", job["train"]["output"]) != ".writer":
                raise RuntimeError("qualification wrote persistent training state")
        elif mode == "probe":
            if len(events) != 4 or any(e["world"] != 2 * args.workers for e in events):
                raise RuntimeError("probe did not exercise both peers")
        elif events[-1]["event"] != "done" or events[-1]["step"] != job["train"]["steps"]:
            raise RuntimeError("training did not complete")
        return events

    with ExitStack() as cleanup:
        run("network", "create", "--internal", tag)
        cleanup.callback(run, "network", "rm", tag, fail=False)
        run("volume", "create", tag)
        cleanup.callback(run, "volume", "rm", tag, fail=False)
        for name in [control, *peers]:
            run(
                "run",
                "-d",
                "--network",
                tag,
                "--name",
                name,
                "--mount",
                f"type=volume,source={tag},target=/shared",
                args.image,
                "sleep",
                "infinity",
            )
            cleanup.callback(run, "rm", "-f", name, fail=False)
            if args.wheel:
                path = "/tmp/" + args.wheel.name
                deliver(name, args.wheel, path, results["worker_sha256"])
                execute(
                    name,
                    "python3",
                    "-m",
                    "pip",
                    "install",
                    "--no-index",
                    "--no-deps",
                    "--force-reinstall",
                    path,
                    user="root",
                )
                execute(name, "python3", "-m", "pip", "check")
            else:
                run("cp", "hematrain", f"{name}:/usr/local/lib/python3.12/site-packages/hematrain")
            run("cp", "examples", f"{name}:/lab/examples")
            deliver(name, args.binary, "/usr/local/bin/hematrain", results["launcher_sha256"])
            execute(name, "chown", "trainer:trainer", "/shared", user="root")
        execute(
            control, "ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", "/home/trainer/.ssh/id_ed25519"
        )
        pub = execute(control, "cat", "/home/trainer/.ssh/id_ed25519.pub")
        known = []
        for peer in peers:
            write(peer, "/home/trainer/.ssh/authorized_keys", "restrict " + pub + "\n")
            execute(peer, "ssh-keygen", "-A", user="root")
            host_key = execute(peer, "cat", "/etc/ssh/ssh_host_ed25519_key.pub", user="root")
            known.append(f"{peer} {host_key}\n")
            execute(
                peer,
                "/usr/sbin/sshd",
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "PermitRootLogin=no",
                "-o",
                "AllowUsers=trainer",
                user="root",
            )
        write(control, "/home/trainer/.ssh/known_hosts", "".join(known))
        job = json.loads(Path("examples/local.json").read_text())
        cluster = job["cluster"]
        cluster.update(
            nodes=[dict(host=p, address=p) for p in peers],
            workers=args.workers,
            target_nodes=2,
            min_nodes=1,
            retries=4,
        )
        job["train"].update(
            output="/shared/copy",
            data="/lab/examples/sft",
            steps=24,
            strategy=args.strategy,
            checkpoint_every=4,
            async_checkpoint=args.async_checkpoint,
            # Keep the normal training timeout for the larger model. Only
            # tiny-model fault drills need a shorter progress watchdog.
            timeout_seconds=300 if args.model else 90,
        )
        if args.prefix_sharing:
            job["train"]["prefix_sharing"] = True
            cluster["micro_batch"] = cluster["global_batch"] // (2 * args.workers)
        if args.compare:
            from benchmarks.network import compare

            if args.model:
                # Only the six pinned public files enter this isolated volume.
                # Dataset, snapshot and validation are outside the timed run.
                execute(control, "mkdir", "/shared/snapshot", "/shared/tickets")
                for filename in DIGESTS:
                    source = (args.model / filename).resolve(strict=True)
                    run("cp", str(source), f"{control}:/shared/snapshot/{filename}", timeout=300)
                execute(control, "chmod", "-R", "a+rX", "/shared/snapshot", user="root")
                if args.banking77:
                    execute(control, "mkdir", "/shared/rollouts")
                else:
                    write(
                        control,
                        "/shared/tickets/train.jsonl",
                        "".join(json.dumps(x) + "\n" for x in records(0)),
                    )
                run("cp", "benchmarks/pretrained.py", f"{peers[0]}:/lab/pretrained_probe.py")
                execute(
                    peers[0],
                    "python3",
                    "-c",
                    "from pathlib import Path; from pretrained_probe import read_model; "
                    "read_model(Path('/shared/snapshot'))",
                    timeout=300,
                )
            if args.limited_image:
                # The short-lived helper joins only the disposable peer namespace.
                # Neither training nor SSH processes receive extra capabilities.
                links = []
                for peer in peers[:2]:
                    helper = [
                        "run",
                        "--rm",
                        "--network",
                        "container:" + peer,
                        "--cap-add",
                        "NET_ADMIN",
                        args.limited_image,
                        "tc",
                    ]
                    run(
                        *helper,
                        "qdisc",
                        "add",
                        "dev",
                        "eth0",
                        "root",
                        "netem",
                        "delay",
                        "20ms",
                        "rate",
                        "5mbit",
                    )
                    description = run(*helper, "qdisc", "show", "dev", "eth0")
                    if (
                        "netem" not in description
                        or "20ms" not in description
                        or "5Mbit" not in description
                    ):
                        raise RuntimeError(f"unexpected link configuration: {description}")
                    links.append(description)
                results["egress_discipline"] = links
            results["worker"] = args.wheel.name if args.wheel else "source"
            if args.banking77:
                from benchmarks.network import precision_study, prefix_study
                from benchmarks.pretrained import public_splits

                def stage(path, text):
                    write(control, path, text)

                splits = public_splits(args.banking77)
                if args.compare_with == "prefix":
                    results["prefix"] = prefix_study(job, peers, launch, args.compare, splits, stage)
                else:
                    results["precision"] = precision_study(
                        job,
                        peers,
                        launch,
                        execute,
                        splits,
                        stage,
                        share=args.compare_with == "fp16-prefix",
                    )
                results.pop("probe", None)
                if args.report:
                    write_new(args.report, results)
                return
            results["communication"] = compare(
                job,
                peers[:2],
                partial(execute, timeout=300) if args.model else execute,
                launch,
                args.compare,
                pretrained=bool(args.model),
                candidate=args.compare_with,
            )
            print(json.dumps(results["communication"]["median"]), flush=True)
            if args.compare_only:
                if args.report:
                    write_new(args.report, results)
                return
        if args.strategy == "diloco":
            job["train"].update(local_steps=2, outer_lr=0.7, outer_momentum=0.9, lr=0.005)
        launch("qualify" if args.qualify else "probe", job)
        events = launch("run", job, kill=args.loss_phase == "sft")
        if args.grpo:
            second = json.loads(Path("examples/grpo.json").read_text())
            second["cluster"] = cluster.copy()
            if args.loss_phase == "sft" and not args.kill_controller:
                second["cluster"].update(nodes=cluster["nodes"][1:], target_nodes=len(peers) - 1)
            if args.strategy == "diloco":
                second["train"].update(local_steps=2, outer_lr=0.7, outer_momentum=0.9)
            second["train"].update(
                adapter=events[-1]["adapter"],
                data="/lab/examples/grpo",
                output="/shared/policy",
                async_checkpoint=args.async_checkpoint,
                strategy=args.strategy,
                checkpoint_every=4,
                timeout_seconds=90,
            )
            if args.prefix_sharing:
                second["train"]["prefix_sharing"] = True
            if args.retain_rollout_weights:
                second["train"].update(retain_rollout_weights=True, max_new_tokens=4)
            rl = launch("run", second, kill=args.loss_phase == "grpo")
            updates = {row["step"]: row for row in rl if row["event"] == "step"}
            width = second["train"].get("local_steps", 1)
            if sorted(updates) != list(range(width, second["train"]["steps"] + 1, width)):
                raise RuntimeError("GRPO did not finish every window")
            expected = width * cluster["global_batch"] * second["train"]["generations"]
            if any(e["sequence_count"] != expected for e in updates.values()):
                raise RuntimeError("GRPO changed the global rollout batch")
            results["grpo_nonzero_reports"] = sum(e["grad_norm"] > 0 for e in updates.values())
            results["grpo_total_reports"] = len(updates)
            if not results["grpo_nonzero_reports"]:
                raise RuntimeError("GRPO produced no updates")
    if args.report:
        write_new(args.report, results)
    print("Two-node recovery verified.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{exc}\n{exc.stderr}") from exc

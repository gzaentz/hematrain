# Losing the writer machine

## RC2 with a pretrained model

The [RC2 lab measurements](../benchmarks/rc2.md#two-linux-guests) use the same network and NFS layout with two new guests. Each VM has two vCPUs, 4 GiB of memory and a 9 GiB disk. The [Ubuntu ARM64 image](https://cloud-images.ubuntu.com/releases/noble/release-20261213/ubuntu-24.04-server-cloudimg-arm64.img) has SHA-256 `ea34206e23c020547e9545654f3ac9369bfd6e02b5d29e0686b143a14cbe73a7`. No host home directory, SSH agent or user keys are shared. Both clients access the same NFS mount and read the pinned base model from local storage. An independent controller can reach each guest over SSH. Use two disposable machines and isolated storage for the outage exercise.

### Prepare and qualify

Start from the [RC2 study](../benchmarks/rc2.md#reproduce-rc2). Use its seed 42 job files and its three pinned BANKING77 source files. Install the released Linux launcher, Python 3.12, CPU PyTorch and the worker wheel on each guest. Stage the model as `/opt/ht/model`. Copy `sft-data` and `policy-data` as `/opt/ht/sft` and `/opt/ht/grpo` on both guests. Select empty output paths under the qualified NFS mount. Keep the output readable only by the training user. The collector assumes the SSH aliases `hta` and `htb`, the interpreter `/opt/ht/py/bin/python` and the mount point `/mnt/ht`. Point the aliases to your disposable guests, pin their host keys and replace the two example addresses with their private IPv4 addresses. Port 2049 for NFS, the rendezvous ports and Gloo’s dynamically assigned ports must be reachable only on the trusted test network.

On Ubuntu both guests need `nfs-common`, `python3-venv` and `libgomp1`. The survivor also needs `nfs-kernel-server`. Follow the [storage layout below](#rc1-archive) with the two current guest addresses. Both clients must mount the export even when the surviving worker also runs the server. A directory shared directly by the hypervisor may have different locking behavior. Confirm that `findmnt -n -o FSTYPE,OPTIONS /mnt/ht` shows NFSv4.2, TCP, a hard mount and write access on both machines.

On the controller, generate the job files and qualify the minimum and target placements.

```sh
export HEMATRAIN_REMOTE_PYTHON=/opt/ht/py/bin/python
mkdir -p runs/rc2-vm
python - <<'PY'
import json
from pathlib import Path

nodes = [dict(host="hta", address="192.168.104.1"),
         dict(host="htb", address="192.168.104.3")]
study = Path("runs/rc2-study/stages-42")
out = Path("runs/rc2-vm")

def emit(name, job):
    with (out / f"{name}.json").open("x") as f:
        print(json.dumps(job, indent=2), file=f)

for name, src, port in [("shared", "shared", 29880), ("plain", "ddp", 29870),
                        ("policy", "grpo_shared", 29890)]:
    job = json.loads((study / f"{src}.json").read_text())
    job["cluster"].update(nodes=nodes, workers=1, target_nodes=2, min_nodes=1,
                          global_batch=4, micro_batch=2, retries=4, port=port)
    cfg = job["train"]
    cfg.update(model="/opt/ht/model", data="/opt/ht/sft", output=f"/mnt/ht/{name}",
               timeout_seconds=240, async_checkpoint=True)
    if name == "policy":
        cfg.update(data="/opt/ht/grpo", steps=16, checkpoint_every=4,
                   adapter="/mnt/ht/shared/adapter-000000000144")
    emit(name, job)
    if name == "policy":
        job["cluster"].update(nodes=nodes[1:], target_nodes=1)
        emit("reopen", job)
PY
bin/hematrain qualify runs/rc2-vm/shared.json
```

Both placements must qualify without saving weights. Before timing, install this shell wrapper as `/opt/ht/launch-plain` and `/opt/ht/launch-shared` with mode 0700 on both guests. Use fresh log files for each experiment.

```sh
#!/bin/sh
set -eu
umask 077
identity=$(sha256sum /proc/sys/kernel/random/boot_id)
printf '%s\n' "$identity" >> "$0.boots"
printf '{"event":"guest_boot","digest":"%s"}\n' "${identity%% *}"
exec /opt/ht/py/bin/python "$@"
```

Run the two measurements serially on the controller.

```sh
for layout in shared plain; do
  HEMATRAIN_REMOTE_PYTHON="/opt/ht/launch-$layout" \
    python -m benchmarks.fleet "runs/rc2-vm/$layout.json" --switch scale_out \
      --repeats 6 --warmup 8 --steps 40 --report "runs/rc2-vm/scale-$layout.json" || exit 1
done
```

Each invocation writes the kernel digest to the local log and emits it directly to the timing controller. The benchmark keeps the digests from each measured launch. For each layout, count one probe and twelve training starts on the first guest. The second guest must log one probe and six training starts. Every line per guest must refer to the same kernel boot and the guests must be different. These records do not prove separate hardware. The wrapper overhead is in the whole-launch measurement. The timing trials disable retries and produce distinct, disposable training outputs. The [measurement guide](optimization.md#does-another-host-save-time) explains how to read the ratios.

### Isolate the PyTorch update on separate kernels

Stage the same `benchmarks` Python sources and `benchmarks/guest-python` under `/mnt/shared/benchmarks` on each guest. Put the public `categories.json`, `train.csv` and `test.csv` in `/mnt/shared/banking77`. Both processes use Gloo over private IPv4. Keep the rendezvous and Gloo ports private. Run the [two-host comparison](optimization.md#from-one-controller) on the controller once the scaling trials release the port. Only the placement comes from the job. Each command uses a fresh output path on the controller.

```sh
export HEMATRAIN_REMOTE_PYTHON=/opt/ht/py/bin/python
lab=runs/rc2-vm
for batch in 4 8; do
  python -m benchmarks.crossover --cluster "$lab/shared.json" --checkout /mnt/shared \
    --model /opt/ht/model --banking77 /mnt/shared/banking77 --batch "$batch" \
    --repeats 6 --report "$lab/vm-crossover-$batch.json" || exit 1
done
```

The crossover holds two independent learners in each process. They alternate order on every update. Both ranks must agree on the input hash, platform, relevant versions, settings and final measurement record. They compare SHA-256 digests of the Linux boot IDs to reject two interfaces on the same kernel. Compare those digests with the launch logs. Each of the six epochs starts fresh. All warmup and timed losses must meet the same tolerance as the launch tests. At each epoch end the relative L2 distance between adapters must be at most 0.001. These measurements exclude loading, tokenization and saving. Each timed update records the slower rank's elapsed time and the sum of both ranks' process CPU seconds. The latter includes CPU time spent on communication. It cannot account for time lost while the hypervisor deschedules a guest.

### Compare complete CPU training loops

Use this test to include the data stream, tokenizer and optimizer in the measured interval. Each arm starts in fresh processes. Both hosts must have the same local `/opt/ht/sft/train.jsonl` and a writable shared parent directory for `train.output`. The reference independently reconstructs that file from BANKING77. The controller checks HemaTrain's reported workload against the expected data and model checksums, optimizer settings and package versions. The job supplies placement, data and output locations and the worker timeout. The benchmark fixes the remaining settings. It never resumes the supplied job.

Keep the release wheel and pinned CPU libraries in `/opt/ht/py`. Put optional dependencies in separate environments. Install Python 3.12, a C++ compiler, Python development headers and a system Ninja executable on both guests. Ubuntu provides the last three as `g++ python3-dev ninja-build`. DeepSpeed launches `ninja` on the noninteractive SSH path even if the corresponding Python package is in the virtual environment. Run the following in each guest. The reference environments read the core environment through a path file. The core environment stays unchanged. The [wrapper](../benchmarks/guest-python) checks the native thread count and records the boot on every launch. Both reference processes check their own thread counts and compare boot digests.

```sh
set -e
cd /opt/ht
py/bin/python -m pip list --format=freeze > core.lock
for env in trl zero; do
  python3.12 -m venv "$env"
  echo /opt/ht/py/lib/python3.12/site-packages > "$env/lib/python3.12/site-packages/hematrain.pth"
done
trl/bin/python -m pip install -c core.lock trl==1.20.0 datasets==5.2.0
zero/bin/python -m pip install -c core.lock 'setuptools>=75' wheel ninja packaging
export DS_ACCELERATOR=cpu DS_BUILD_OPS=0 MAX_JOBS=1
zero/bin/python -m pip install --no-build-isolation -c core.lock deepspeed==0.20.4
zero/bin/python -c 'from deepspeed.comm.torch import build_shm_op; build_shm_op()'
for env in py trl zero; do
  "$env/bin/python" -m pip check
  install -m 0700 /mnt/shared/benchmarks/guest-python "$env/bin/guest-python"
done
```

DeepSpeed can still compile its shared-memory extension when the communication backend starts. The explicit build above does that once before timing. These guests have one process each and use Gloo between hosts. PyTorch uses the same DDP settings as HemaTrain, including deferred gradient copies, with an independent training loop. The TRL control uses `SFTTrainer` with a matched stream and global target count. The separate `trl-shared` control substitutes HemaTrain's cross entropy inside that loop. It measures trainer-loop overhead and cannot establish a win over TRL's own loss.

On the controller, select one reference and batch size per invocation. We ran all four at both 4 and 8. Run one at a time and keep any rejection file.

```sh
ref=deepspeed
batch=4
case "$ref" in
  ddp) env=py ;;
  trl|trl-shared) env=trl ;;
  deepspeed) env=zero ;;
esac
name="$lab/vm-$ref-$batch"
HEMATRAIN_REMOTE_PYTHON="/opt/ht/$env/bin/guest-python" python -m benchmarks.crossover \
  --cluster "$lab/shared.json" --checkout /mnt/shared \
  --model /opt/ht/model --banking77 /mnt/shared/banking77 \
  --reference "$ref" --batch "$batch" --repeats 6 --timeout 1200 \
  --report "$name.json" --diagnostic "$name-rejected.json"
```

Order alternates across six pairs. The first 32 examples warm up each process. Time covers the next 160 examples through the last optimizer step, including the slower worker's time. A final untimed HemaTrain update keeps checkpointing outside this window. The controller rejects missing updates, inconsistent ranks, mismatched workloads and any warmup or measured step outside the [loss tolerance](../benchmarks/rc2.md#how-to-read-the-speed-tests). A rejected numerical comparison exits nonzero and writes the diagnostic without timings. The command leaves a distinct sibling of the configured output on the shared volume for every native trial.

### Compare complete GRPO jobs

Finish the scale tests and collect both guest identities before interrupting either machine. Train the shared SFT adapter once, then reopen it to verify the export.

```sh
set -eo pipefail
lab=runs/rc2-vm
python -m benchmarks.guest --lab "$lab" witness
bin/hematrain run "$lab/shared.json" > "$lab/sft.jsonl"
bin/hematrain run "$lab/shared.json" > "$lab/sft-reopen.jsonl"
HEMATRAIN_REMOTE_PYTHON=/opt/ht/trl/bin/guest-python python -m benchmarks.online \
  --lab "$lab" --model models/SmolLM2-135M-Instruct --banking77 data/banking77 \
  --report "$lab/vm-online.json"
```

This [experiment](../benchmarks/online.py) expects the aliases, shared mount, model, adapters and script locations shown here. The last two input paths are local to the controller for independent evaluation. Both trainers start from the exact same step-144 adapter. The controller alternates which goes first over seeds 42–47. Each rank processes two prompts per batch and generates four replies per prompt. We reorder the input to TRL's unshuffled sampler to match HemaTrain's rank assignments, including the beginning-of-sequence token. The reward callback checks example IDs on every generation batch.

TRL runs `GRPOTrainer.train()` with its own generation and optimizer. Both jobs train for eight batches and two optimizer steps per batch, save optimizer checkpoints after updates 8 and 16 and export an adapter. Startup, generation, training, checkpointing, export and shutdown count. A fresh Transformers model grades each export outside the clock. A speed ratio requires at least 144 correct codes with EOS out of 160 for every final adapter. Compare the grades with the starting adapter too. This fixed budget does not measure time to first reach a score. Sampling, reward normalization and implementation-specific saves differ. See [the objective comparison](research.md#comparing-grpo-learners).

### Reserve questions for the learning check

Keep both training guests running and all exports intact. The [protocol](../benchmarks/rc2.md#additional-test-of-policy-learning) fixes a second starting point at exactly one supervised epoch. The script uses the same shard and optimizer as the first 48 steps of the original job. It requires the same two guests, with no retry. Use the same `lab` directory and fresh output paths.

```sh
set -eo pipefail
lab=runs/rc2-vm
python - "$lab" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
job = json.loads((root / "shared.json").read_bytes())
job["cluster"].update(min_nodes=2, retries=0)
job["train"].update(steps=48, output="/mnt/ht/early")
with (root / "early.json").open("x") as f:
    print(json.dumps(job, indent=2), file=f)
PY
HEMATRAIN_REMOTE_PYTHON=/opt/ht/py/bin/guest-python \
  bin/hematrain run "$lab/early.json" > "$lab/early.jsonl"
HEMATRAIN_REMOTE_PYTHON=/opt/ht/trl/bin/guest-python python -m benchmarks.online \
  --lab "$lab" --model models/SmolLM2-135M-Instruct --banking77 data/banking77 \
  --sft-steps 48 --report "$lab/vm-online-48.json"
python -m benchmarks.holdout --lab "$lab" --model models/SmolLM2-135M-Instruct \
  --banking77 data/banking77 --report "$lab/vm-holdout.json"
```

The [holdout evaluator](../benchmarks/holdout.py) uses only examples outside the supervised, reinforcement and official test splits. It verifies the source data, checks the order and hash of all 347 reserved prompts, and grades the two initial adapters and every final adapter. It checks export weights and PEFT configuration. For TRL it also reproduces every official evaluation from the stored adapter. The configuration hashes correspond to the lab's exact model path and the two possible orders of the target modules. The evaluation runs on the controller and contributes no time to the speed comparison.

### Isolate the effect of sharing on the weaker policy

We observed a quality gap between the two trainers from the one-epoch adapter. To check whether sharing caused it, run the same six HemaTrain trials with sharing disabled. Run this diagnostic only after completing the other two-guest experiments that need timings, before the power cut. It uses the original official questions. It records no timing comparison and does not access the additional 347 questions.

```sh
set -e
HEMATRAIN_REMOTE_PYTHON=/opt/ht/py/bin/guest-python python - runs/rc2/vm models/SmolLM2-135M-Instruct data/banking77 <<'PY'
from pathlib import Path
import os, sys, uuid
from benchmarks import guest, online
from benchmarks.compare import launch_native, write_new
from benchmarks.pretrained import DIGESTS, directory_identity, public_splits, read_model
from hematrain.config import decode

lab, model, data = map(Path, sys.argv[1:])
read_model(model)
rows = public_splits(data)[2]
base = directory_identity(DIGESTS)
spec = decode((lab / "policy.json").read_text())
spec["cluster"].update(min_nodes=2, retries=0)
record = []
for seed in online.SEEDS:
    cfg = online.trial(seed, True, uuid.uuid4().hex, 48)
    cfg["prefix_sharing"] = False
    spec["train"] = cfg
    job = lab / f"ordinary-{seed}.json"
    write_new(job, spec)
    events = launch_native(["bin/hematrain", "run", job], env=os.environ.copy(), timeout=1200)
    (ready,) = [e for e in events if e["event"] == "ready"]
    dest = cfg["output"] + "/adapter-000000000008"
    online.check(events[-1].get("adapter") == dest, "ordinary export")
    grade = guest.grade(dest, model, rows, 8, ready["fingerprint"], base)
    fields = "step cursor attempt world tokens reward_mean loss committed sequence_count".split()
    steps = [{k:e[k] for k in fields} for e in events if e["event"] == "step"]
    record.append(dict(seed=seed, ready=ready, steps=steps, **grade,
                       boots=[e for e in events if e["event"] == "guest_boot"]))
    print("Recorded ordinary run", seed, flush=True)
write_new(lab / "vm-ordinary.json", record)
PY
```

Compare all outcomes with the corresponding HemaTrain grades in `vm-online-48.json`, pairing by seed. The [offline checks](../benchmarks/report.py) also compare each update’s loss, reward mean, target count and training cursor. Matching aggregate counts cannot prove that every sampled token was identical.

### Check the same actions and loss formula

This extra test runs on the controller using the Mac TRL environment. Keep the verified guest aliases available to retrieve the adapter. Check the copied manifest against the recorded step-48 parent before running either comparison. The local `policy-data` folder below is the one from the [Mac reproduction](../benchmarks/rc2.md#reproduce-rc2).

```sh
lab=runs/rc2-vm
out=runs/rc2-study
python - "$lab" <<'PY'
import json, sys
from pathlib import Path
from benchmarks import guest, online
from hematrain.model import _verify_export
root = Path(sys.argv[1])
dest = root / "early-adapter"
dest.mkdir()
parent = json.loads((root / "vm-online-48.json").read_bytes())["parent"]["manifest"]
for name in ("adapter_config.json", "adapter_model.safetensors", "hematrain.json", "README.md"):
    with (dest / name).open("xb") as output:
        output.write(guest.fetch("htb", "cat", online.PARENTS[48] + "/" + name))
assert _verify_export(dest, step=48, fingerprint=parent["run_fingerprint"],
                      base_id=parent["base_id"]) == parent
PY
```

Run these commands separately. The observed outcome for each was a nonzero exit with `GRPO losses differ` on batch 16, rank 1. Inspect the corresponding `-rejected.json` and check that no times survived. Other errors, including a missing result file, are not evidence of a reproduced rejection.

```sh
python -m benchmarks.policy_steps --model models/SmolLM2-135M-Instruct \
  --adapter "$lab/early-adapter" --data "$out/stages-42/policy-data" \
  --steps 8 --repeats 6 --report "$lab/policy-early.json"
```

```sh
python -m benchmarks.policy_steps --model models/SmolLM2-135M-Instruct \
  --adapter "$lab/early-adapter" --data "$out/stages-42/policy-data" \
  --steps 8 --repeats 2 --probe-rows --report "$lab/policy-early-probe.json"
```

The second command turns off sharing and adds two untimed checks before the TRL optimizer steps. The first compares the objectives at identical token scores. The second recomputes ordinary token scores with the same TRL policy weights. The extra forwards make this mode unsuitable for timing, even if the numerical checks pass.

### Interrupt GRPO

Before the interruption, install one further wrapper, `/opt/ht/launch-loss`, mode 0700. Omit the `guest_boot` print used for timing. Change the log path from `"$0.boots"` to `/mnt/ht/launch-loss-hta.boots` on the writer and `/mnt/ht/launch-loss-htb.boots` on the survivor. The shared logs outlive the first guest. The [collector](../benchmarks/guest.py) expects pinned SSH aliases `hta` and `htb`. Both guests must have the Linux launcher installed as `/usr/local/bin/hematrain`. Keep the Python environment at `/opt/ht/py`.

```sh
bin/hematrain qualify "$lab/policy.json"
HEMATRAIN_REMOTE_PYTHON=/opt/ht/launch-loss bin/hematrain run "$lab/policy.json" \
  | python -m benchmarks.guest --lab "$lab" capture
bin/hematrain run "$lab/reopen.json" > "$lab/reopened.jsonl"
```

The second SFT launch must reopen step 144. The collector retains the full 144-step SFT trace. The offline report rebuilds the expected run identities from the pinned inputs, worker package versions and export checksums. It rejects a policy started from any other supervised export. After GRPO step six with at least step four durable, cut power to **the disposable first guest only**. Time the interval until the next `ready` event. The second guest must resume at or beyond the last observed durable checkpoint. Verify its data cursor and finish the entire 16-batch run. The last command reopens the final export. The completed job covers two epochs of 32 prompts, each with four responses. Sum valid actions only over committed batches. Replayed batches replace earlier attempts. The final `done` event counts only the successful attempt's tokens and samples.

The `capture` command prints a request on standard error. It has no power controls. The timer includes the operator delay between the request and the actual power cut. The measured run used the same `capture` function with a callback that stopped just the disposable writer guest in the lab's dedicated virtual machine namespace. It recorded the step stream and outage interval in `loss.jsonl` and `failure.json`. The callback also captured both VM statuses from the hypervisor before the job and immediately after a forced stop. The witness records the NFS mount flags and launcher hashes. The collector compares both installed Python packages with the wheel.

After recovery, set `image` to the original guest disk image. Describe the actual setup in the two text fields. From the controller run

```sh
python -m benchmarks.guest --lab "$lab" grade \
  --image "$image" --wheel dist/hematrain-0.1.0rc2-py3-none-any.whl \
  --binary bin/hematrain-linux-arm64 --model models/SmolLM2-135M-Instruct \
  --banking77 data/banking77 --topology "Two ARM64 guests on one host, two vCPUs each" \
  --storage "NFS 4.2 with root squash on the survivor"
```

The collector reads the two adapters over SSH into temporary storage, verifies their manifests against the training fingerprints and base model, and grades the held-out set with stock Transformers and PEFT in batches of 16. The `vm-loss.json` record binds the per-query results to the export hashes and includes the input and boot checks. The evaluation tests usability of the recovered policy. Changing rank count prevents a direct comparison with the sampled trajectory of an uninterrupted run.

## RC1 archive

The [two-guest record](../benchmarks/results/linux-vm.json) tests something a pair of containers with one kernel cannot demonstrate. Can a new writer take a shared filesystem lock after the guest holding it disappears? The controller, surviving worker and file server must all survive this exercise.

### Lab boundary

One Apple Silicon host ran the controller and two independent Ubuntu 24.04 ARM64 virtual machines (Linux 6.8, Lima 2.2.0, VZ, user-v2 private networking). Each had two virtual CPUs, 3 GiB of memory and a 9 GiB disk. Both ran the same worker wheel with CPU PyTorch and one Gloo rank per guest. The [Ubuntu image](https://cloud-images.ubuntu.com/releases/noble/release-20260705/ubuntu-24.04-server-cloudimg-arm64.img) had SHA-256 `7df0201546f75b8bcc1044594c806c35749421ad3c9bc1be2a3ab806cfae39cc`.

These are separate kernels, SSH servers and private network interfaces on a shared physical host. This cannot establish recovery from physical host failure, loss of shared storage or a network partition. Use only dedicated disposable machines for fault injection. Keep the controller, credentials, and outputs independent of the machine being interrupted.

### Storage setup

- Expose a scratch directory containing only the example inputs at `/mnt/shared`. Both guests could see the same files via VirtioFS. A two-host `qualify` using a fresh output there failed with **output lock is not visible across nodes**. If this happens, change the storage backend. Do not disable the lock check.
- Provide a separate NFS 4.2 volume. In this test the surviving worker exported an empty directory with mode 0700, owned by the training UID. Both guests used that same UID and mounted the export as clients. The export allowed only the two guest addresses with `rw,sync,root_squash,fsid=0,no_subtree_check` on the private test network. The mount at `/mnt/ht` used `vers=4.2,proto=tcp,hard,nosuid,nodev,noexec,lookupcache=none,actimeo=0`. Use authenticated storage and restrict network reachability in production.
- The Linux client rejected no-replace directory rename on this volume. HemaTrain published a relative link to a fully synced immutable directory. Keep the link and target together. The [checkpoint contract](checkpoints.md) explains the required filesystem behavior and what validation covers.

### Reproduce

Prepare the two hosts as in the [operations guide](operations.md#prepare-the-hosts). Provide pinned SSH aliases `hta` and `htb`. Put the example directories under `/mnt/shared/examples`. Adjust the private addresses below to match the guests. Start with an empty output. These paths refer to the workers.

```sh
mkdir -p runs/vm
python - <<'PY'
import json
from pathlib import Path

nodes = [{"host": "hta", "address": "192.168.104.1"},
         {"host": "htb", "address": "192.168.104.3"}]
for name, example, port in [("sft", "local", 29778), ("policy", "grpo-diloco", 29806)]:
    spec = json.loads(Path(f"examples/{example}.json").read_text())
    policy = name == "policy"
    spec["cluster"].update(nodes=nodes, workers=1, target_nodes=2, min_nodes=1,
                           port=port, retries=4 if policy else 3)
    spec["train"].update(timeout_seconds=240, async_checkpoint=True,
                         data="/mnt/shared/examples/" + ("grpo" if policy else "sft"),
                         output="/mnt/ht/" + name)
    if policy:
        spec["train"].update(steps=32, checkpoint_every=4,
                             adapter="/mnt/ht/sft/adapter-000000000024")
    Path(f"runs/vm/{name}.json").write_text(json.dumps(spec))
    if policy:
        spec["cluster"].update(nodes=nodes[1:], target_nodes=1)
        Path("runs/vm/check.json").write_text(json.dumps(spec))
PY
bin/hematrain qualify runs/vm/sft.json
bin/hematrain run runs/vm/sft.json
bin/hematrain run runs/vm/sft.json
bin/hematrain qualify runs/vm/policy.json
bin/hematrain run runs/vm/policy.json
```

Check that each qualification reports worlds 2 and 1 with `weights_saved=false`. The repeated SFT run should report a validated export at step 24. During the policy run, watch the controller's JSON events. Once a `step` reports `durable_step >= 4` and training is still under way, power off **only the disposable first guest** through the hypervisor, without a guest shutdown. Leave the supervisor and second machine alone.

Measure from requesting power-off to the survivor’s next `ready`. The restored step must be at least the last observed durable step. The writer can publish between that observation and the outage. Expect a changed-layout warning, fresh inner AdamW state and restored outer state. Count each completed two-batch window once, including replayed windows only at their final occurrence. Sixteen windows of four prompts per batch and eight generations per prompt account for 1,024 completions. This is the committed trajectory, excluding discarded work. Finally run `bin/hematrain run runs/vm/check.json` and verify `resumed=true` at step 32. This check reads and validates the exported adapter.

Recovery can take a full NFS lease period. The test used a 240-second worker timeout. Other volumes can take longer. A failed NFS server can stall hard mounts indefinitely.

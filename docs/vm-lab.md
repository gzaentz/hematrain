# Losing the writer machine

The [two-guest record](../benchmarks/results/linux-vm.json) tests something a pair of containers with one kernel cannot demonstrate. Can a new writer take a shared filesystem lock after the guest holding it disappears? The controller, surviving worker and file server must all survive this exercise.

## Lab boundary

One Apple Silicon host ran the controller and two independent Ubuntu 24.04 ARM64 virtual machines (Linux 6.8, Lima 2.2.0, VZ, user-v2 private networking). Each had two virtual CPUs, 3 GiB of memory and a 9 GiB disk. Both ran the same worker wheel with CPU PyTorch and one Gloo rank per guest. The [Ubuntu image](https://cloud-images.ubuntu.com/releases/noble/release-20260705/ubuntu-24.04-server-cloudimg-arm64.img) had SHA-256 `7df0201546f75b8bcc1044594c806c35749421ad3c9bc1be2a3ab806cfae39cc`.

These are separate kernels, SSH servers and private network interfaces on a shared physical host. This cannot establish recovery from physical host failure, loss of shared storage or a network partition. Use only dedicated disposable machines for fault injection. Keep the controller, credentials, and outputs independent of the machine being interrupted.

## Storage setup

- Expose a scratch directory containing only the example inputs at `/mnt/shared`. Both guests could see the same files via VirtioFS. A two-host `qualify` using a fresh output there failed with **output lock is not visible across nodes**. If this happens, change the storage backend. Do not disable the lock check.
- Provide a separate NFS 4.2 volume. In this test the surviving worker exported an empty directory with mode 0700, owned by the training UID. Both guests used that same UID and mounted the export as clients. The export allowed only the two guest addresses with `rw,sync,root_squash,fsid=0,no_subtree_check` on the private test network. The mount at `/mnt/ht` used `vers=4.2,proto=tcp,hard,nosuid,nodev,noexec,lookupcache=none,actimeo=0`. Use authenticated storage and restrict network reachability in production.
- The Linux client rejected no-replace directory rename on this volume. HemaTrain published a relative link to a fully synced immutable directory. Keep the link and target together. The [checkpoint contract](checkpoints.md) explains the required filesystem behavior and what validation covers.

## Reproduce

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

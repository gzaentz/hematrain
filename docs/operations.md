# Operating HemaTrain

## Install

The tested interpreter is Python 3.12 on Apple Silicon and 64-bit Linux. The native control program and Python runtime are separate. Use one release across the fleet. The controller can be a Mac while workers are Linux. The launcher checks the worker protocol before starting training.

The prebuilt **macOS ARM64** launcher targets macOS 15.0 or newer. The **Linux ARM64 and x86-64** launchers reference glibc symbols through 2.34. Use a recent glibc distribution such as Debian Bookworm. Check Python wheel requirements independently. Build from source to target another supported system.

### From a release bundle

Verify the archive against `SHA256SUMS` from a trusted copy of the release. Extract it, change into its top-level directory, and install the included wheel in an isolated environment. Example for macOS or a Linux CPU machine with a compatible PyTorch build available on its normal index

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install wheels/hematrain-*.whl
export HEMATRAIN_PYTHON="$PWD/.venv/bin/python"
bin/hematrain --version
bin/hematrain probe examples/local.json
bin/hematrain run examples/local.json
```

On Linux, choose the [official PyTorch installation](https://pytorch.org/get-started/locally/) matching the driver and hardware first. The worker pins PyTorch 2.16.0. A CPU-only Linux environment can use `python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu` before installing the wheel. For GPUs install a compatible CUDA build with NCCL. Match build variants on all ranks. A Python wheel does not contain the native executable.

### From source

```sh
uv sync --locked --extra dev --extra bench
. .venv/bin/activate
make toolchain
make test
make demo
```

The source lock targets public PyPI. For specialized CUDA or CPU wheel indexes use the wheel route and check `python -m pip check`. The compiler needs Clang and a platform SDK. If the pinned Blood toolchain is already on PATH, skip `make toolchain`. The bootstrap recognizes macOS ARM64, Linux ARM64 and Linux x86-64. Use a fresh copy of the examples if an earlier development version created incompatible output.

## Prepare the hosts

1. Use a controller outside the worker failure domain. Provision a trusted private IPv4 fabric with peer access for Gloo or NCCL, including their dynamic ports. Restrict ingress to the job participants. [Security requirements](../SECURITY.md) apply to workers and shared storage.
2. Install the same wheel and dependencies on each host, including spares. A dedicated account and `/opt/hematrain/bin/python` work well. On each host put the matching native executable on the **noninteractive SSH PATH** as `hematrain` for the Blood indexer. A remote worker without it uses the Python indexer. The `ready.indexer` field describes rank zero only. Each host needs the configured number of visible GPUs or CPU slots. GPU numbering starts at local rank zero.
3. Configure trusted SSH aliases and verify host keys out of band. Check every active and spare host with the noninteractive commands below. Put nonstandard ports and jump hosts in the controller's SSH configuration. The launcher disables agent forwarding and forwarding requests. It does not copy credentials or synchronize environments.
4. Stage an immutable, unquantized, local Hugging Face causal-LM snapshot, including tokenizer files and model safetensors, on every active and spare host. Make identical JSONL shards available at the same absolute paths. Local disks or read-only mounts work. Training never fetches models or executes custom Hub model code. Each rank fingerprints the snapshot and dataset at startup. Use a dedicated snapshot directory to avoid hashing unrelated files.
5. Provide an empty or previously managed **shared** output directory. It must support cross-host advisory locks, atomic directory rename, file and directory fsync, and either no-replace rename or exclusive symbolic-link creation. Use the same training UID or equivalent permissions. Keep the output root and its marker writable only by that owner. Use mode `0700` for an existing output directory. The owner marker and artifacts are private. A local path with the same name on several machines is insufficient. The workers test lock visibility, lease identity and publication primitives. Confirm actual power-loss durability with your storage provider.
6. Use [two-host.json](../examples/two-host.json) for a small DDP job with one GPU per host and repeated instructions up to 96 tokens including the response. Use [cluster.json](../examples/cluster.json) for sharded training with four GPUs per host and a spare machine. Update the paths, host inventory and training parameters in your copy. In the **controller shell**, export `HEMATRAIN_REMOTE_PYTHON` with the absolute interpreter path shared by all remote workers. In the same shell, set `HEMATRAIN_PYTHON` to the controller interpreter or activate its environment. The remote executable named `hematrain` on each worker's PATH provides native indexing. Keep job files free of secrets. The JSON is visible to local process inspection.

Substitute each SSH alias and the worker interpreter. Check that every host reports the same release. The import check catches a missing worker package even in an otherwise consistent Python environment.

```sh
for host in trainer@gpu-a trainer@gpu-b trainer@gpu-spare; do
  ssh -T -oBatchMode=yes -oStrictHostKeyChecking=yes -oForwardAgent=no "$host" \
    'set -e
     if command -v hematrain; then hematrain --version; else echo "Python indexer"; fi
     /opt/hematrain/bin/python -c "import hematrain.fleet, torch, peft; print(hematrain.__version__, torch.__version__, peft.__version__)"
     /opt/hematrain/bin/python -m pip check' || exit 1
done
```

### First run

```sh
export HEMATRAIN_REMOTE_PYTHON=/opt/hematrain/bin/python
bin/hematrain plan examples/cluster.json
bin/hematrain drill examples/cluster.json
bin/hematrain probe examples/cluster.json
bin/hematrain qualify examples/cluster.json
bin/hematrain run examples/cluster.json
```

`plan` parses the cluster offline. `drill` prints the initial placement and each feasible result of losing the first active host, up to the retry budget. These offline commands do not validate Python fields. `probe` verifies every returned element for two tensor sizes and reports the median and worst slowest-rank time over six warmed trials. A normal probe may fail over, so check the reported world size.

`qualify` follows that exact drill sequence and stops on the first failure. It runs the probe, loads inputs and the latest durable state, and exercises one uncommitted round on each placement. For DiLoCo this is one full local window. It stages adapter and optimizer state but writes no checkpoint, metrics or export. It creates or renews the output lease and tests filesystem operations. It consumes compute and can be expensive for a large model. The drill does not enumerate every combination of possible losses.

**Size a GPU fleet using representative workloads.** Qualification consumes only the next batch or window. Also run a separate qualification with a fresh output and a dataset of long sequences, including representative rollout lengths. The largest worker's `peak_cuda_bytes` measures [PyTorch tensor allocations](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/cuda/memory.py). Allow extra headroom for allocator reservations, CUDA context and communication buffers. Track device-wide usage on each worker during the run, for example with [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html) using `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv -l 1`. A one-second sample can miss a brief peak.

`run` starts training, including automatic resume. Keep stdout for machine-readable events and stderr for placement and diagnostics. Never parse human stderr as an authoritative training ledger. Worker subprocesses or libraries may also print diagnostics. Select JSON lines with an `event` key.

## Job contract

The top-level JSON object has exactly `cluster` and `train`. Maximum size is 64 KiB. Use integers for counts. Unknown fields, duplicate keys and non-finite hyperparameters are rejected at launch.

| Cluster field | Meaning |
| --- | --- |
| `nodes` | Ordered distinct `host` and `address` pairs. First entries train, later entries are spares. `host: local` runs without SSH. `address` must resolve to exactly one private IPv4 address assigned to that host. Single-host loopback is supported |
| `workers` | Homogeneous process count per active host, 1–256 |
| `target_nodes`, `min_nodes` | Desired and minimum active hosts, at most 64 in inventory |
| `replica_workers` | Optional for HSDP and DiLoCo. Defaults to all workers per host. A smaller width must divide that count |
| `micro_batch`, `global_batch` | Examples per rank per forward and across the fleet per training step. GRPO counts prompts before expanding generations |
| `retries`, `port` | Up to 32 retries after the initial attempt. Reserve ports from `port` through `port + retries`. Each attempt uses the next port |

Blood requires `world × micro_batch × accumulate = global_batch`. It uses ordered spares first, then the largest surviving world that satisfies the equation. It refuses a nonintegral accumulation count or a placement below the minimum. The per-step global cursor follows the same example order during resize. The optimizer and stochastic path can still differ.

| Train fields | Details |
| --- | --- |
| `data`, `output`, `steps` | Required root paths and final step number. Use absolute paths throughout for SSH. Steps are a total, including already committed work |
| `shards`, `prefetch`, `max_length` | Ordered relative shard paths, default `["train.jsonl"]`. Default two prefetched microbatches and 128 tokens. [Data contract](data.md) |
| `model`, `adapter`, `allow_unverified_adapter` | Defaults to the synthetic `tiny` model. Production uses a local snapshot. Warm starts require a matching HemaTrain base ID. For ordinary PEFT exports independently verify the base, then set the opt-in flag. File, shape and LoRA compatibility checks remain enabled |
| `mode`, `strategy` | Defaults to `sft`, `ddp`. Also supports `grpo`, `fsdp`, `hsdp` and experimental `diloco` for both modes. FSDP2 block loading supports standard unquantized Llama, Mistral, Qwen2 and Qwen3 parameter layouts |
| `prefix_sharing` | Default false. Reuse repeated prompt histories for [SFT and GRPO](optimization.md) on supported SDPA models |
| `retain_rollout_weights` | Default false. Sharded GRPO only. Keep gathered parameters between tokens of a rollout microbatch |
| `rollout_weight_budget_mib` | With retention enabled, zero keeps all units. A positive integer limits the gathered weight estimate for retained units in MiB, including shard padding. Allow additional room for local shards, other gathers, KV cache and workspace |
| `gradient_compression` | Default `none`. DDP-only experiments include `fp16` and, for two target ranks, `int12` and `int8`. Applies to gradient exchange in SFT or GRPO |
| `benchmark_warmup` | Default 0. Set automatically by the [paired launcher](optimization.md#run-a-paired-measurement). Uses fresh, synchronous jobs with one final save |
| `device`, `dtype`, `activation_checkpointing` | CPU uses float32. CUDA supports float32 and bfloat16. Non-reentrant activation checkpointing is SFT-only. Every GPU must support the requested dtype |
| `lora_rank`, `lora_alpha`, `targets` | Defaults 8, 16 and `["q_proj","v_proj"]`. Supply linear module suffixes present in the chosen architecture. Adapter training uses zero LoRA dropout, no extra bias or saved modules |
| `seed`, `lr`, `clip` | Defaults 42, 0.001, 1.0. AdamW with a constant learning rate, zero weight decay and gradient norm clipping |
| `checkpoint_every`, `keep_last`, `async_checkpoint` | Defaults 10, 3, false. The final step always commits. [Recovery contract](checkpoints.md) |
| `generations`, `max_new_tokens`, `temperature` | GRPO defaults 4, 16, 1.0. Budget for prompt length plus new tokens and the expanded KV cache |
| `policy_updates`, `clip_epsilon`, `beta`, `kl_reference` | GRPO defaults 1, 0.2, 0, `initial`. See [objective and limitations](grpo.md) |
| `local_steps`, `outer_lr`, `outer_momentum` | [DiLoCo](diloco.md) only. Require a whole number of windows. Example values 8, 0.7, 0.9 |
| `timeout_seconds` | Default 300. Covers collective and worker progress deadlines. Allow for the largest model block, storage latency and skew between ranks |

### If the link limits DDP

Measure an ordinary DDP job and save its validation results. To test a smaller gradient transfer, set `"strategy": "ddp", "gradient_compression": "fp16"` in `train` and choose a new output directory. Keep the same global batch, model, data, steps and seed. Both jobs synchronize on each optimizer update. This option leaves the trainable weights and AdamW state in FP32. It has no effect on the dtype of the backbone. The `ready.gradient_compression` field reports the effective setting. A one-rank fallback sends no gradients and reports `none`. Restoring multiple ranks reactivates the requested hook.

[PyTorch’s FP16 hook](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py) casts each accumulated bucket **before** dividing by world size, reduces in half precision, and copies the result back. Small gradients can round to zero. A finite local value above the FP16 range can overflow even when its average would fit. HemaTrain rejects a nonfinite gradient norm before the optimizer step. For repeated overflow or poor validation, use ordinary DDP with a fresh output and a verified warm start. Fewer bytes can still leave latency as the bottleneck. [DiLoCo](diloco.md) also reduces how often replicas communicate but changes the optimization rule.

The two-rank integer hooks send a packed byte tensor per worker with a floating-point scale per block of up to 256 gradient elements. Each receiver reconstructs both tensors and averages in FP32. Blocks restart at parameter boundaries so a DDP bucket rebuild cannot silently change which elements share a scale after a restart. Small or fragmented tensors can spend more on scale metadata than they save. The hooks have no residual error state. Both are lossy, and both reduced aggregate exact matches in the public fine-tuning study. The default remains uncompressed DDP. See [the quality and traffic data](../benchmarks/README.md).

## Failure and recovery

- A signaled worker, busy rendezvous port or retryable collective failure triggers a group restart. A rank watchdog timeout restarts the group. A second consecutive timeout on the same remote host removes it if another legal placement exists. Timeouts are suspicions and can implicate a peer waiting on a collective. A failed SSH transport removes the corresponding active host. The controller retries with fresh ports and backoff of 1, 2, 4, then 8 seconds. A remote Python exit of 1 before any progress, or a missing interpreter, stops the job so a setup error cannot silently reduce the fleet. Exhausting retries or legal placements leaves the latest committed state on disk.
- If the controller stops, relaunch with the same output. Workers monitor the control pipe. A retry must acquire the exclusive lease. Investigate a live lock holder instead of deleting the marker. Workers never take over an active writer's output. Automatic retries allow a previous lock to expire for up to 80% of `timeout_seconds`, capped at 180 seconds. Allow for your network filesystem's lease time.
- Read `durable_step` in the metrics log. Steps can appear twice after replay. A `done` event includes the immutable adapter path. On an already completed job the launcher verifies that export and reports `resumed=true`. The export contains only the adapter. On some network mounts the exported path is a relative link. Copy the resolved directory contents when moving it. Keep the matching base and tokenizer.
- To change training settings, start a new output and supply the old exported adapter. A warm start uses a new optimizer and cursor. An in-place resume retains the previous optimizer and cursor. Operational settings such as the number of old checkpoints to keep, prefetch and the final step can change. Both rollout weight settings are part of the checkpoint identity.
- For a network issue, start with `probe`. Check SSH host trust, private address routing, per-rank environment, free ports and peer firewall policy. HemaTrain selects the IP interface. NCCL chooses its available transport. Verify the actual transport with NCCL logs on the hosts. An NCCL build or an RDMA interface alone does not prove RDMA use. See [NCCL configuration](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).
- A model that requires all hosts to fit cannot safely shrink. Set the minimum accordingly, or use equally sized spares. A full-world FSDP decode can move the frozen backbone on each token. Use DDP if memory permits, or HSDP when a host can hold the model across its local devices.

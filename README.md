# HemaTrain

**Share repeated prompts and keep the global batch when a rented node disappears.**

HemaTrain is a Blood-coordinated trainer for LoRA fine-tuning and grouped online RL. Give it an ordered list of hosts, the global batch, and the smallest fleet you can run. It can test the fallback layouts with real updates before training, replace a lost host with a spare, or resume on fewer workers with more gradient accumulation.

**0.1.0-rc.2** · [Tuning guide](docs/optimization.md) · [Runbook](docs/operations.md) · [Measured results](benchmarks/README.md) · [Offline report](docs/evidence.html) · [Research](docs/research.md) · [Security](SECURITY.md)

```text
$ bin/hematrain drill examples/cluster-grpo.json     # condensed
attempt   workers   accumulation   global batch   hosts
      0         8              2             16   gpu-a  gpu-b
      1         8              2             16   gpu-b  gpu-spare
      2         4              4             16   gpu-spare
```

The offline drill needs only the native binary. The corresponding `qualify` command actually starts those layouts, runs all-reduce and all-gather, verifies shared storage, loads the model, computes a training round, gathers checkpoint state and reports memory. It discards the update. A short batch cannot guarantee that the longest sequence will fit.

## RC2 measured on two CPU workers

| Fixed workload | Reference | Median paired throughput ratio | Faster pairs |
| --- | --- | ---: | ---: |
| [LoRA · batch four](benchmarks/results/rc2/sft-pytorch.json) | Plain PyTorch DDP | 1.28× | 6 / 6 |
| [LoRA · batch eight](benchmarks/results/rc2/sft-b8-pytorch.json) | Plain PyTorch DDP | 1.54× | 6 / 6 |
| [LoRA · batch four](benchmarks/results/rc2/sft-zero.json) | DeepSpeed ZeRO-2 | 1.30× | 6 / 6 |
| [LoRA · batch eight](benchmarks/results/rc2/sft-b8-zero.json) | DeepSpeed ZeRO-2 | 1.42× | 5 / 6 |
| [LoRA · batch four](benchmarks/results/rc2/sft-trl-ce.json) | TRL with matched cross entropy | 1.28× | 4 / 6 |
| [GRPO · four replies per prompt](benchmarks/results/rc2/grpo-rc1.json) | HemaTrain RC1 | 3.30× | 6 / 6 |
| [FSDP GRPO · keep weights during decoding](benchmarks/results/rc2/sharded.json) | RC2 · reshard each token | 1.71× | 4 / 4 |

These are warmed training windows on **one Apple M4**, SmolLM2-135M and four BANKING77 intents. The shared histories and ordinary DDP runs gave identical [per-query grades](benchmarks/results/rc2/banking.json) across three seeds, with 436 of 480 exact answers after SFT and 444 after GRPO. Answers are short. Startup and saving are excluded here. Stock TRL missed the [batch-four loss check](benchmarks/results/rc2/sft-trl-rejected.json). At batch eight, stock TRL passed, but timing was very sensitive to host load. See [all batch sizes, whole-job timing, and test limits](benchmarks/rc2.md). GPU and physical multi-host performance remain unmeasured.

## Share repeated prompts

**Where it helps matters.** With Qwen3-0.6B on the same four intents, putting the shared instruction first reduced the number of input positions by 52.5%. Putting the ticket first caused every measured batch to use the ordinary execution path. The on and off settings generated identical answers for all 160 held-out tickets within each format. See the [prompt-order control](benchmarks/rc2.md#does-prompt-order-matter-on-a-second-model).

When many examples begin with the same system instruction, set `"prefix_sharing": true` in `train`. The learner shares causal histories within a model pass. A reused position can still receive separate gradients for different actions. Replicated GRPO also supports long prompts with a differentiable cache. For sharded GRPO, `"retain_rollout_weights": true` trades additional device memory for fewer parameter gathers during decoding. In the FSDP trial above, both arms used shared histories. Retaining all weights raised median peak RSS per worker from 1.17 to 1.43 GB. Set `rollout_weight_budget_mib` to limit retention to whole blocks that fit. Allow extra space for other gathers, shards and the KV cache.

Both settings are opt-in. Check [supported architectures and memory limits](docs/optimization.md). [RC2 measurements](benchmarks/rc2.md) cover supervised training, GRPO, reference trainers, traffic and held-out accuracy. **Upgrading from RC1** requires a fresh output directory and a verified adapter export. Keep the RC1 worker for any [in-place recovery](docs/checkpoints.md).

## Earlier reliability and quality tests · RC1

- **Power loss.** We [powered off the Linux VM writing checkpoints](docs/vm-lab.md) during GRPO at step 6. The other VM restored step 4, doubled accumulation and finished 1,024 committed completions. Restart took 93 seconds on a mount with a 90-second NFS lease.
- **Slow links.** On a constrained 5 Mbit/s link, [DiLoCo sent 69% fewer bytes](benchmarks/README.md#3-cross-host-traffic-and-wall-time) and finished 17% sooner at the median. DDP answered 11 of 24 held-out cases correctly to DiLoCo's 5. On the unshaped link DDP finished sooner in every pair. Start with DDP.
- **Learning.** On a [135M pretrained model](benchmarks/README.md#2-lora-quality-and-grpo), eight DDP GRPO batches improved held-out exact matches for all three seeds after 144 supervised updates. With only 48 supervised updates one seed regressed.
- **Rollout speed.** Sharing the first prompt evaluation across four completions raised median generation throughput from 65.8 to 80.3 valid tokens/s on one CPU thread. [The comparison](benchmarks/README.md#5-rollout-generation) checks the sampled tokens and their probabilities.

All measurements used CPUs on one physical Mac, including the Linux guests. The [offline report](docs/evidence.html) lets you switch trials, seeds and link conditions. [Paired comparisons](benchmarks/README.md#4-same-host-training-comparisons) cover PyTorch DDP, DeepSpeed ZeRO-2 and TRL. The longer TRL comparison missed its numerical tolerance and has no speed claim.

## Try it on one machine

Use Linux or Apple Silicon macOS, Python 3.12, [uv](https://docs.astral.sh/uv/) and a C toolchain with Clang. From the source root run

```sh
uv sync --locked --extra dev --extra bench
. .venv/bin/activate
make toolchain
make build
bin/hematrain plan examples/local.json
bin/hematrain qualify examples/local.json
bin/hematrain run examples/local.json
bin/hematrain run examples/grpo.json
```

The bootstrap installs [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) under `.tools/` after verifying the archive digest. The release bundles also include a prebuilt native launcher and worker wheel. See [installation options](docs/operations.md#install).

These examples train a small randomly initialized Llama on two CPU workers with a local tokenizer and synthetic copy tasks. They require no account, model download or external service after installation. The first job writes a PEFT adapter at `runs/copy/adapter-000000000024`. The second starts from that adapter, samples eight completions per prompt, and takes two clipped policy updates per group of rollouts. Look for `ready`, `step`, and `done` JSON events. Run the same command to resume or verify a completed export. To continue training, raise `steps`. Choose a fresh output for an incompatible job.

For a pretrained example, [stage the pinned SmolLM2 snapshot](benchmarks/README.md#reproduction) and run the command below from the project root. It creates the three dataset splits and runnable job JSONs in a new directory, trains both SFT strategies and both GRPO policies, then scores the exported adapters with stock PEFT.

```sh
python -m benchmarks.pretrained --model models/SmolLM2-135M-Instruct \
  --out runs/tickets --steps 144 --seed 42
```

## Choose a layout

| Strategy | Best fit | What crosses hosts during training |
| --- | --- | --- |
| `ddp` | Each worker can hold the model. Start here. | Trainable gradients and small reductions. Ranks compare loaded model digests before the first update |
| `hsdp` | The model fits across one host's GPUs. Useful for repeated GRPO decoding. | Gradient synchronization across replicas. Parameter gathers stay within each replica |
| `fsdp` | The frozen model must span hosts on a fast fabric | FSDP2 parameter gathers and gradient reductions across the world |
| `diloco` | Experimental SFT or GRPO on slow links where each worker fits the model | Replica leaders exchange FP32 LoRA deltas and metrics once per window. The optimizer changes |

Every strategy also spends traffic on startup, supervision and checkpointing. [DiLoCo](docs/diloco.md) has persistent per-replica AdamW state and an outer Nesterov update. Measure validation quality as well as bytes. Try `bin/hematrain run examples/diloco.json` locally. After running the copy example, use [local-update GRPO](examples/grpo-diloco.json) to sample from each replica’s current policy and synchronize after two prompt batches.

To reduce DDP traffic while keeping the update schedule, test [FP16 gradient exchange](docs/operations.md#if-the-link-limits-ddp). In a [separate 5 Mbit/s test](benchmarks/README.md#compressed-gradients-on-the-5-mbits-link), it cut median traffic by 50% and job time by 38% with the same number of correct answers. It is opt-in and can lose small gradients.

## Bring your fleet

Provision the hosts, a trusted private network, matching workers, and a shared POSIX output mount. Use an independent controller. Edit [SFT](examples/cluster.json), [GRPO](examples/cluster-grpo.json) or [DiLoCo](examples/cluster-diloco.json) with your SSH aliases, private IPv4 addresses, GPU count and local paths. Check the [deployment requirements](docs/operations.md#prepare-the-hosts) first.

```sh
export HEMATRAIN_REMOTE_PYTHON=/opt/hematrain/bin/python
bin/hematrain drill examples/cluster.json
bin/hematrain qualify examples/cluster.json
bin/hematrain run examples/cluster.json
```

To find out whether an extra host saves time, use the [fleet comparison](docs/optimization.md#does-another-host-save-time) with an uncompressed DDP fine-tuning job. It runs the minimum and target placements with the same global batch and reports both steady-state and full-launch speedups. Timing trials use fresh output paths and do real training.

The launcher does not rent machines. SSH authenticates process startup. The PyTorch data plane requires an isolated network. A lost worker restarts the group. A lost SSH connection can remove that host from placement. If the controller dies, relaunch with the same job and shared output.

## Where Blood runs

[Blood](conductor/placement.blood) validates topology, chooses legal replica groups, preserves the global batch, and [owns the retry and eviction decisions](conductor/main.blood). The [streaming indexer](conductor/index.blood) receives bytes through standard I/O with no filesystem or network effects. Python handles trusted SSH supervision, PyTorch Gloo or NCCL collectives, Transformers, PEFT, and checkpoint serialization. Blood's effect checks do not sandbox Python.

- [Data and record formats](docs/data.md) cover deterministic sharding, masking, resumable cursors and bounded tokenization.
- [Checkpoints](docs/checkpoints.md) cover durability, background saves and damaged copies.
- [GRPO](docs/grpo.md) covers shared prompt prefill, rewards, frozen references and the objective.
- [Validation and release](docs/release.md) explains how to reproduce the tests, failure drills, and packages.

## Evidence boundary

The release tests cover CPU training on macOS and Linux, including isolated Linux SSH hosts on one physical machine. The CUDA, NCCL and RDMA paths still need hardware qualification. See the [benchmark record](benchmarks/rc2.md) for exact workloads, raw measurements and limitations. This release implements GRPO with colocated generation. It does not implement a PPO critic, an external rollout service, or live admission of new machines mid-step.

## License

HemaTrain uses the [MIT License](LICENSE). Third-party components retain their own licenses.
See the [Blood runtime notices](third_party/blood/) for the compiled launcher.

# DiLoCo for LoRA fine-tuning

Use this experimental mode when the base fits on each device and slow links make ordinary DDP expensive. Try [the local two-replica example](../examples/diloco.json) before [the two-host example](../examples/cluster-diloco.json).

```sh
bin/hematrain plan examples/diloco.json
bin/hematrain qualify examples/diloco.json
bin/hematrain run examples/diloco.json
python -m tools.diloco_parity
python -m tools.recovery --strategy diloco
```

## What crosses the network

Blood assigns contiguous ranks to each host. A replica normally spans that host's GPUs. Set `cluster.replica_workers` to a smaller positive divisor of `workers` to run multiple replicas on one host. Local DDP averages gradients within a replica. Each inner step consumes `global_batch` examples across all replicas, partitioned by global position. For SFT each replica normalizes its cross-entropy by its own valid token count. Every replica gets the same number of examples.

One outer round consumes `train.local_steps` inner batches, with one AdamW update per SFT batch. The model remains local throughout that window. Only the first rank of each replica participates in the outer reduction. The leaders reduce a single FP32 vector of LoRA deltas and one small FP64 vector of training statistics. Each leader then broadcasts the result to its local peers. There is no cross-replica loss or token reduction on the intervening inner steps. The controller still receives progress signals.

With `P` trainable scalars the delta contains `4P` bytes per participating leader. The emitted `delta_bytes_per_leader` is the input size. Network traffic also includes collective protocol overhead, topology, progress, startup, checkpoints and retransmissions. A checkpoint gathers two Adam moments plus step scalars from each leader. Keep the interval long enough that the extra traffic is worthwhile and short enough that replay is affordable.

## Update rule

For round-start adapter vector `a`, replica endpoints `x_i` and persistent momentum `v` initialized at zero, the implementation computes

```text
d       = mean_i(a - x_i)
v       = outer_momentum * v + d
a_next  = a - outer_lr * (d + outer_momentum * v)
```

Every replica starts the following round from `a_next` and retains its own inner AdamW state. The outer operation acts on shared LoRA factor coordinates. HemaTrain verifies identical initial adapters and base identity. Averaging the two factors separately generally differs from averaging their dense products. For example, scalar factors (1, 1) and (3, 3) give a product of means of 4 and a mean product of 5. The distinction matters for tuning the local interval. See the [FLoRA analysis](https://papers.neurips.cc/paper_files/paper/2024/file/28312c9491d60ed0c77f7fff4ad86dd1-Paper-Conference.pdf).

`outer_lr` defaults to 0.7 and `outer_momentum` to 0.9. Both `steps` and `checkpoint_every` must divide into whole windows. `local_steps` is required and at least two. Start with short windows, compare validation quality against DDP over equal examples and seeds, then vary the interval and outer rate together. In our [synthetic sensitivity test](../benchmarks/README.md#interval-and-outer-learning-rate) a four-step interval with a 0.2 outer rate scored 10 of 24 at the median, compared with 6 at 0.7 and 15 for DDP. These are workload-specific measurements. The metric at step 8 with a window of 4 summarizes steps 5 through 8. SFT loss is token-weighted over all replicas, gradient norm is the mean before clipping, and the optimizer gives equal weight to each replica's delta. The metrics and optimizer use different weighting intentionally. Qualification executes a full discarded window.

## Grouped reinforcement learning

Start from a supervised adapter. The [local policy example](../examples/grpo-diloco.json)
expects the output of `examples/local.json`. The [cluster example](../examples/cluster-grpo-diloco.json)
uses the same base, targets and rank as `examples/cluster.json`.

```sh
bin/hematrain run examples/local.json
bin/hematrain qualify examples/grpo-diloco.json
bin/hematrain run examples/grpo-diloco.json
python -m tools.diloco_parity --grpo
python -m tools.recovery --strategy diloco --job examples/grpo.json --async-checkpoint
```

Each replica samples complete groups from its current policy at each inner
step. Its learner applies `policy_updates` clipped updates to those groups,
then discards them. No rollout crosses an outer boundary. The frozen reference
remains the original policy or base across the whole run. Only the resulting
LoRA deltas are averaged. With `local_steps=2` and `policy_updates=2`, a
replica takes four AdamW updates per outer round. A single remaining replica
still applies Nesterov to its own delta.

Each window reports summed valid tokens and sequence counts. Loss, ratio,
KL and clip fraction are means over equal-sized sequence batches. Reward and
group metrics cover the entire window. Gradient norm and policy statistics
use the last update of each rollout batch. Rollout duration sums each replica
leader’s collection times, then averages across leaders. These figures cover
the local trajectories. Evaluate the exported shared policy independently.
See the [group objective](grpo.md) and [measured quality](../benchmarks/README.md).

## Recovery semantics

All writes occur after a synchronized round. At a checkpoint rank zero saves the common adapter, outer velocity, CPU and device RNG streams, global cursor, parameter order and one packed AdamW record per logical replica. A crash replays work since the last committed round. Each process reads the full portable checkpoint on restart. Rank zero uses extra CPU memory proportional to the replica count times adapter size. Accelerators stage the gathered optimizer slices in chunks with a 32 MiB receive-buffer budget, in addition to the packed local state.

A replacement host takes the vacant logical layout's saved state by rank order. If the number or width of replicas changes, the trainer emits `replica_layout_changed`, keeps the outer velocity and adapter, and starts all inner AdamW states fresh. Global cursor and batch size remain fixed. The optimization path changes. There is no claim of bitwise equivalence after resizing. The job still needs a reachable controller, shared POSIX storage and a functioning process group at every synchronization. This version has no peer discovery, Byzantine tolerance or asynchronous quorum.

## Design evidence

Primary sources checked 27 December 2026.

| Approach | Evidence and decision |
| --- | --- |
| [DiLoCo](https://arxiv.org/html/2311.08105) and [OpenDiLoCo](https://arxiv.org/html/2407.07852) | Local AdamW, outer Nesterov, independent inner state and equal averaging for equally sampled workers. Published pretraining results on C4 cannot predict LoRA quality. The [OpenDiLoCo repository](https://github.com/PrimeIntellect-ai/OpenDiLoCo) points to its successor. |
| [INTELLECT-1](https://arxiv.org/html/2412.01152) and [Prime](https://github.com/PrimeIntellect-ai/prime-diloco) | Low-precision reduction and elastic groups address much larger full-model deltas. A compact adapter makes a single FP32 reduction a reasonable baseline. Retain full precision here. |
| [Scaling Laws for DiLoCo, Fig. 6](https://papers.nips.cc/paper_files/paper/2025/file/99acb4c087266e80b547aed79247266b-Paper-Conference.pdf) | In their pretraining sweeps the best outer rate rose with the number of replicas and the interval. The [local sensitivity test](../benchmarks/README.md#interval-and-outer-learning-rate) pairs the 0.7 baseline with smaller rates for short intervals. The exact pairs are our hypotheses for LoRA. |
| [ADF-LoRA](https://arxiv.org/abs/2511.18291) and [RW-LoRA](https://arxiv.org/abs/2609.00078) | Alternating updates need peers to agree on which factor to update. A random walk moves an adapter along a peer path. Both alter optimization and the state required on recovery. Here every replica updates both factors and commits together. |
| [Streaming DiLoCo](https://arxiv.org/html/2501.18512) | Staggering parameter fragments reduces peak communication demand. Overlap creates multiple anchor versions and requires a more complex recovery contract. First measure whether the compact adapter reduction dominates. |
| [Decoupled DiLoCo](https://arxiv.org/html/2604.21428) | A separate synchronizer can absorb stragglers and partial participation. A quorum changes contribution weights and accepted versions. This release requires every active replica to complete the round. |
| [DES-LOC](https://proceedings.iclr.cc/paper_files/paper/2026/hash/46a64917ae77556266a5fb4cbc99a201-Abstract-Conference.html) | Updates and optimizer moments can use distinct synchronization periods. This release keeps moments local and records them for exact same-layout recovery. |
| [PULSE and PULSELoCo](https://arxiv.org/html/2602.03839) | Sparse communication and local GRPO updates have experimental precedent. Changing a learner while its rollout policy lags creates additional evaluation and versioning requirements. HemaTrain generates on the local learner, so a separate inference server is unnecessary. Its compact LoRA deltas are dense FP32. It does not implement PULSE sparsification. |

The independent [numerical reference](../tools/diloco_parity.py) uses a separate PyTorch SGD optimizer on the shared anchor. It compares every saved adapter tensor at every synchronization and verifies that the independent inner models actually diverged. [Replay verification](../tools/recovery.py) separately checks exact recovery including the optimizer state.

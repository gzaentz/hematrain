# Changelog

## 0.1.0-rc.2 · 28 December 2026

Private performance candidate. The new training options default to off.

- Share repeated histories in supervised training and grouped policy scoring. Preserve every supervised label, action and reward. Replicated learners can branch long prompts with a fresh differentiable cache.
- Retain all or part of the gathered FSDP2 and hybrid-sharded weights during GRPO decoding. An optional budget in MiB selects whole units and accounts for padding on uneven shards. Reshard before changing policy or taking gradients.
- Reduce peak Linux CPU memory for ordinary GRPO. A contiguous slice of the hidden states avoids expanding the vocabulary projection for each reply. The batched evaluator uses the same layout on Linux.
- Overlap SFT reductions with independent computation. Reduce redundant gradient copies and rank-local DDP checkpoint work.
- Add experimental 8-bit and 12-bit gradient exchange for two target ranks. Quantization blocks respect parameter boundaries across restarts. Evaluate accuracy before adopting either codec.
- Compare sharing or weight retention on a provisioned fleet with synchronized timers and GRPO action checks. Measure scaling from minimum to target hosts with fixed global batch and full-launch timers. Include direct PyTorch, DeepSpeed, TRL and prior release comparisons, alternating-step controls and long-prompt gradient checks. The [two-host PyTorch comparison](docs/optimization.md#from-one-controller) uses Blood placement, checks both Linux kernels and verifies the two worker results before saving a report. CUDA remains experimental.
- Run complete online GRPO jobs against TRL on two Linux guests. Compare launch time, generated tokens and exact answers. Check the learning gains from two starting points on [347 reserved examples](benchmarks/rc2.md#results-on-reserved-questions). Compare [one and four passes](benchmarks/rc2.md#results-at-one-and-four-passes) from the weaker policy across eight more seeds.
- Compare the complete LoRA and GRPO workflow over a constrained link. Report the FP16 speed ratio only if every final adapter meets the preset accuracy threshold.
- Stop on a missing remote Python package during startup. A lost control channel after startup still triggers recovery.
- Recheck file identity and content when metadata changes on an open shard. Reject replacements and edits.

The worker fingerprint changed. For an existing run use RC1 to recover and export, then point a new RC2 job at the verified adapter. [Upgrade notes](docs/checkpoints.md) cover the optimizer and cursor reset.

## 0.1.0-rc.1 · 27 December 2026

Initial private release candidate.

- Native Blood CLI with offline placement plans, deterministic failure drills, a real collective probe and discarded-update qualification. A capability-limited stream indexer builds byte offsets for JSONL data.
- SSH and local launch with per-worker progress tracking, coordinated cancellation, bounded retries, spare substitution and global-batch-preserving shrink.
- Local Hugging Face safetensors, standard PEFT LoRA, DDP, blockwise FSDP2, hybrid sharding and experimental low-communication DiLoCo for SFT and GRPO. DDP compares the loaded weights and buffers on every rank before skipping the initial full-model broadcast.
- Grouped on-policy GRPO with shared prompt prefill, cached decoding, clipped updates and a frozen initial adapter for optional KL.
- Experimental FP16 transport for DDP gradients with full-precision optimizer state and a finite-gradient check before updates.
- Deterministic global sample cursors, overlapping tokenization, verified atomic checkpoints with optional background publication, same-layout optimizer recovery and immutable PEFT exports.
- A self-contained report with the raw results, including a four-intent BANKING77 evaluation, three-seed DiLoCo sensitivity tests and comparison harnesses for plain PyTorch, DeepSpeed and TRL.
- Numerical reference tests, real process and SSH failure injection, an abrupt Linux VM power loss, paired CPU comparisons, network traffic and slow-link experiments.

The verified release boundary is CPU training on Apple Silicon and Linux ARM64. On Linux x86-64 the two-worker SFT, GRPO and export tests ran under emulation. CUDA, NCCL, physical multi-host storage, RDMA and production model quality have separate qualification requirements. See [validation](docs/release.md).

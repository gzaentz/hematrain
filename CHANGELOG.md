# Changelog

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

# Validation and packaging

HemaTrain 0.1.0-rc.2 is a private CPU-tested release candidate. The native controller runs independently of the worker wheel. The [operations guide](operations.md) covers installing a bundle. The [measurement record](../benchmarks/README.md) separates correctness, throughput, training quality, and failure tests.

## Local release gate

Run in a clean Git checkout from the project root with Python 3.12 and a Clang toolchain. Install the development and comparison extras together so the TRL tests run.

```sh
uv sync --locked --extra dev --extra bench
. .venv/bin/activate
make toolchain
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
make verify
python -m benchmarks.report --check
```

Use a fresh directory for measurements. Existing complete example exports will be validated and reused. The numerical and failure tests create their own temporary jobs. Allow loopback sockets and four CPU workers. Run these tests serially to keep the ports available. The gate includes the following checks.

1. Compile, lint, type-check and test the [Blood controller](../conductor/main.blood) and [placement arithmetic](../conductor/placement.blood). An [independent ascending search](../conductor/placement_test.blood) covers 138,240 combinations of failed hosts, target and minimum host counts, workers, microbatch sizes and global batches. Check the Python code with Ruff and pytest. [Four negative compilation tests](../tests/test_effects.py) insert forbidden calls into temporary copies of the native indexer. Each must fail for the specific missing service.
2. Run local two-rank Gloo all-reduce and all-gather, train the offline SFT fixture, then use its adapter for the policy job. The offline examples use real model operations on synthetic data.
3. [Numerical parity](../tools/parity.py) compares a single worker with two-rank DDP and FSDP2 and four-rank HSDP (two replicas, two shards each). It checks every loss and adapter checkpoint from an uneven-length, multi-shard local Llama fixture. The HSDP and FSDP workers stage checkpoints asynchronously. A second pass with `--resize` stops at steps two and four, halves the rank count for the middle segment, then restores the original layout.
4. [DiLoCo parity](../tools/diloco_parity.py) compares independent local optimizers and an outer PyTorch Nesterov optimizer at each boundary. The policy fixture generates and scores actions independently with a full-prefix reference. It checks useful reward variance and verifies the output projection against full logits.
5. [Recovery](../tools/recovery.py) terminates a real training process with SIGKILL after a checkpoint. It compares the resumed job against an uninterrupted job, including optimizer state, RNG, cursor, loss trace, final trainable tensors and exported adapter. It covers four SFT strategies and three policy strategies. Separate runs exercise shared histories, integer gradients and FSDP2 weight retention during multi-token generation. DDP has separate FP16 gradient exchange tests in both modes. A two-rank unit test checks the reduced gradient against an independent half-precision sum and verifies that overflow stops the optimizer. The exact match criterion applies to the tested CPU workload on the same layout.

The manual measurement scripts accept `--report PATH`. For example, `python -m tools.recovery --strategy hsdp --async-checkpoint --report runs/replay-hsdp.json`. Review the full receipts before replacing any checked-in evidence. Regenerate the [offline report](evidence.html) with `python -m benchmarks.report` after updating results.

## Isolated Linux network lab

Use a dedicated Docker context on a Linux kernel and a fresh path for each report. The controller and training peers run in separate Linux containers on an internal network. No ports are published, no existing SSH keys are used, and no host directory is mounted. Each run creates and removes its own network, volume and hosts. The trainer user runs unprivileged. A temporary helper for the shaped link needs network administration capability inside each disposable training peer's network namespace. It verifies the configured egress discipline before measuring.

For the 135M comparisons, check the memory available after the containers start. In both 4 GiB and 6 GiB Linux VMs an earlier build fit two supervised workers but ran out of memory during GRPO. The [projection fix](../benchmarks/rc2.md#why-the-policy-ran-out-of-memory) reduced the measured one-worker peak by nearly half. The complete direct comparison used 6 GiB and three virtual CPUs. Qualify with realistic sequence lengths and group sizes. The pretrained lab uses a 300-second progress timeout. Timeouts and out-of-memory exits invalidate the series. Redirect the lab output to a log to retain measurements completed before an interruption.

Build a Linux launcher for the Docker host architecture and a matching worker wheel. From the source root run the following with `LAB` naming the dedicated context and `BINARY` the Linux launcher path.

```sh
: "${LAB:?set a dedicated Docker context}" "${BINARY:?set a Linux binary path}"
uv build --wheel
docker --context "$LAB" build -t hematrain-lab:local -f tests/Dockerfile tests
docker --context "$LAB" build -t hematrain-limited:local -f tests/Limited.Dockerfile tests
mkdir -p runs
network_trial() {
  python -m tools.network_lab --context "$LAB" --binary "$BINARY" \
    --wheel dist/hematrain-0.1.0rc2-py3-none-any.whl "$@"
}
network_trial --kill-controller --qualify --grpo --async-checkpoint --prefix-sharing \
  --report runs/linux-controller.json
network_trial --strategy fsdp --grpo --async-checkpoint --report runs/linux-wheel.json
network_trial --strategy fsdp --grpo --async-checkpoint --loss-phase grpo \
  --prefix-sharing --retain-rollout-weights --report runs/linux-retention.json
network_trial --workers 2 --strategy hsdp --spare --qualify --grpo --async-checkpoint \
  --loss-phase grpo --prefix-sharing --retain-rollout-weights --report runs/linux-hybrid.json
network_trial --workers 2 --strategy diloco --spare --qualify --grpo \
  --loss-phase grpo --async-checkpoint --report runs/linux-diloco.json
network_trial --compare 3 --compare-only --report runs/linux-direct.json
network_trial --compare 3 --compare-only --limited-image hematrain-limited:local \
  --report runs/linux-limited.json
```

The worker fault drills kill the first peer after a published checkpoint and check that the survivor restores at least that step. With a spare they also verify the replacement placement. `--kill-controller` stops the controller container during SFT, verifies worker shutdown and lock release on both peers, then starts the controller and explicitly relaunches the job. `--qualify` executes the alternative placements before injection. The policy phase checks prompt and completion counts and nonzero gradients. For separate kernels and a shared lock server see the [two-VM exercise](vm-lab.md). The container experiments share a kernel and a local volume.

The [RC2 comparison commands](../benchmarks/rc2.md#compare-over-the-network) use the same lab to isolate prefix sharing, compare FP16 training through independent grading and measure both integer codecs on the shaped link. Run comparisons serially on an otherwise idle machine.

## Native binaries

Build on the target OS and architecture with `make build` and use `bin/hematrain`. The compiler bootstrap [checks archive hashes](../tools/blood_toolchain.py). A preinstalled compiler must report Blood 0.0.25. The target CPU defaults to generic. The release Linux ARM64 build used Clang 16 on Debian Bookworm. The Linux x64 executable was cross-built on Linux ARM64 with the same compiler, a Debian x86-64 sysroot and the [Clang driver](../tests/x86_64-linux-gnu-clang). The [compiler](../tests/Compiler.Dockerfile) and [cross](../tests/Cross.Dockerfile) Dockerfiles provide the C toolchains. Install the verified Blood toolchain at `/opt/blood`, copy the controller package into `/src`, and run from there.

```sh
blood check && blood test
blood build --release -o /tmp/hematrain-linux-arm64
# On the cross-build image with the driver in PATH
BLOOD_CC=x86_64-linux-gnu-clang blood build --release --target linux-x64 -o /tmp/hematrain-linux-x64
```

Launchers are unsigned. Check hashes from a trusted channel. The tests compile and run the macOS ARM64 and Linux ARM64 launchers. The [emulated Linux x86-64 test](../benchmarks/results/rc2/linux-x64.json) installed the wheel offline, exercised both Gloo collectives, trained 24 SFT updates and 12 GRPO updates across two workers, and reopened the completed export. It verifies compatibility in that environment. Each Linux container checks digests on receipt of the launcher and worker. The report cross-checks the ARM64 launcher hash across Linux runs and the worker hash across architectures. It supplies no native x86-64 performance measurements.

## Package

Use a clean reviewed checkout. For the measured release, require the wheel and both Linux binaries to match the recorded test hashes before writing any launcher archive.

```sh
make package LAUNCHERS="--match-linux macos-arm64=bin/hematrain linux-arm64=bin/hematrain-linux-arm64 linux-x64=bin/hematrain-linux-x64"
(cd dist && shasum -a 256 -c SHA256SUMS)
```

For local rebuilds with different toolchains or new worker sources, omit `--match-linux`. Only claim measured results for matching artifacts. A host-only build uses `make package` after `make build`. The [packager](../tools/release.py) verifies architecture and version markers, source contents, wheel CRC and Python files, notices and extracted launcher and wheel digests. The archives include the wheel, native binary, job examples, supporting source, benchmark receipts and documentation. Use the Git checkout to rebuild packages. The Python sdist includes source and the dependency lock. It contains no pretrained model, private input, or compiler. Repeat the [installation smoke test](operations.md#install) in an empty directory outside the checkout with no project `PYTHONPATH`. Verify the job reopens its own exported adapter.

## Before relying on a GPU fleet

Use private isolated hosts with a compatible PyTorch CUDA wheel on each worker. Record driver, runtime, NCCL and network versions, topology and memory. Confirm the selected transport from NCCL logs on each rank. Check both network directions and compare payload sizes against [nccl-tests](https://github.com/NVIDIA/nccl-tests). Then exercise the actual launch path.

- Run `drill`, `probe` and `qualify` with the intended job, largest inputs, longest decode, intended precision, real model and every necessary placement. Confirm all expected ranks participate. Repeat for each strategy being considered.
- Measure warm steady-state target and generated tokens, slowest-rank step time, PyTorch allocated and reserved memory, device-wide memory, network bytes, durable checkpoint delay and held-out quality. See [memory sizing](operations.md#first-run) for the limits of the emitted tensor metric. Match hardware, batches, token masks, optimizer settings, rollout budget and evaluation across runs. Report any drift.
- Inject loss only on a disposable worker. Verify spare placement or shrink, committed cursor, exports and replay. Separately interrupt the controller and relaunch. Confirm the network filesystem's lock and durability guarantees under the same faults.
- Set the minimum fleet to the smallest placement that fits and retains the batch. Monitor retried failures and the distance between progress and the durable cursor. Stay on DDP until memory limits or measured cross-host traffic justify another strategy.

CUDA, NCCL, RDMA, multi-machine performance and production model quality have no verification claim from this release. Publishing externally also needs a distribution decision. The current package reserves rights to HemaTrain and includes the upstream [Blood notices](../third_party/blood/THIRD-PARTY-NOTICES.md).

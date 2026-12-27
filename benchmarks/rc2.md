# HemaTrain RC2 measurements

The original macOS 135M comparisons and grading runs use the worker from Git revision `e4238cedcde8c7f1ee547d7e4b8e0bb28cd4f44e`. The source for those runs can be rebuilt from that revision. The 256 MiB trial uses revision `1dd5091c52613a5ee6dc5e953a245228730d4b75`. The packaged worker also accounts for padding when shapes split unevenly. All 272 base tensors and all 120 starting adapter tensors in that trial had an even first dimension on two ranks. The Linux receipts identify the packaged worker by SHA-256. All comparisons below were run on CPU.

## How to read the speed tests

The reference and candidate alternate first position. The primary comparisons report the median of six ratios. Each ratio divides RC2 tokens per second by the reference rate in the same pair. Other experiments specify their own trial counts. The rates in the table are the two separate medians. Dividing those medians answers a different question. The machine was shared and conditions changed during the study. Compare inside each row. Six trials do not establish a hardware-independent ranking.

- **SFT.** Each side processes the full 192-example split in the same order. We warm up on 32 examples, then time 160 examples. At global batch four this is eight warmup and 40 timed updates. At eight it is four and 20. Only 320 target tokens count, including EOS. The ordinary PyTorch path already projects just the supervised positions. The [two-host CUDA procedure](../docs/optimization.md#compare-cuda-workers-against-pytorch-ddp) can repeat the alternating-step comparison on a private fabric. All comparisons use the same adapter, AdamW settings and FP32.
- **GRPO.** Both arms load the same seed-42 DDP SFT export. Two batches warm up the workers. The timer covers six more batches, including decoding, reward and reference evaluation, backward passes and 12 optimizer updates. Four prompts per batch and four generations per prompt give 96 measured completions. These are unusually short answers with a four-token cap. Reported rates count valid sampled actions once, including EOS.
- **Timing.** [RC2](../hematrain/measurement.py) brackets the measured window with barriers, records the longest elapsed time across ranks, and includes metrics and the input pipeline. Each native run uses one extra step for a final checkpoint outside the timer. Both ordinary PyTorch and ZeRO-2 use barrier-bounded windows. RC1 exposes only rank-zero time after a synchronous post-optimizer metric reduction. Cross-release comparisons include every change to the worker. An earlier exploratory RC2 SFT timer could miss the slow worker’s last optimizer step. We discarded those timings and reran the comparisons.
- **Memory.** Peak RSS is the largest high-water mark of any worker process, including setup. In particular, standard DDP synchronizes the initial weights, whereas HemaTrain checks materialized replica digests. RSS does not measure just activations or total machine memory.
- **Rejection.** The [harness](compare.py) requires matched sample, token and update counts. Every loss, including warmup, must be close with relative tolerance 0.0001 and absolute tolerance 0.00001. Standard TRL missed the gate on 11 of 48 steps in the first pair, starting at step 35. Its largest absolute gap was 0.0006014. The [rejected trace](results/rc2/sft-trl-rejected.json) contains no timings. [TRL with shared loss](trl_baseline.py) uses the TRL loop with the ordinary selected-target cross entropy. Its timing does not establish a speed advantage over stock TRL.

## What got faster on one Mac

These measurements use one Apple M4, macOS 26.6.2, Python 3.12.14, PyTorch 2.16.0, Transformers 5.27.1 and PEFT 0.22.0. Both CPU ranks run with one compute thread and communicate over Gloo. Each row compares RC2 with shared histories against one reference on SmolLM2-135M-Instruct. The fixed snapshot and split hashes are in the linked files.

| Workload and global batch | Reference | RC2 tokens/s | Reference tokens/s | Paired ratio | Range | RC2 wins | Peak MiB, RC2 / reference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SFT · 4](results/rc2/sft-pytorch.json) | PyTorch DDP | 46.29 | 38.44 | 1.28× | 1.09–1.49 | 6 / 6 | 1,153 / 1,581 |
| [SFT · 4](results/rc2/sft-rc1.json) | HemaTrain RC1 | 30.04 | 24.83 | 1.24× | 0.83–1.45 | 5 / 6 | 1,153 / 1,152 |
| [SFT · 4](results/rc2/sft-zero.json) | DeepSpeed 0.20.4 ZeRO-2 | 36.99 | 28.69 | 1.30× | 1.13–1.56 | 6 / 6 | 1,153 / 1,155 |
| [SFT · 4](results/rc2/sft-trl-ce.json) | TRL 1.20.0 with matching loss | 42.98 | 35.47 | 1.28× | 0.87–1.54 | 4 / 6 | 1,153 / 1,806 |
| [SFT · 8](results/rc2/sft-b8-pytorch.json) | PyTorch DDP | 48.92 | 30.96 | 1.54× | 1.25–1.79 | 6 / 6 | 1,152 / 1,657 |
| [SFT · 8](results/rc2/sft-b8-rc1.json) | HemaTrain RC1 | 37.95 | 27.28 | 1.46× | 1.08–1.62 | 6 / 6 | 1,153 / 1,205 |
| [GRPO · 4](results/rc2/grpo-rc1.json) | HemaTrain RC1 | 37.64 | 12.26 | 3.30× | 2.73–3.77 | 6 / 6 | 1,152 / 1,593 |

PyTorch already skips unneeded vocabulary projections and uses DDP bucket views. DeepSpeed uses its CPU accelerator and ZeRO-2 with a single bucket sized to fit this adapter. The separate TRL control replaces its fused head and auxiliary metrics with the same selected-target cross entropy. These comparisons use ordinary padded rows as the reference. Other implementations can use prefix sharing as well. No accelerated GPU stack was measured.

In the GRPO comparison, each measured run processed 196 valid sampled actions. RC1 did not emit action hashes during the timed runs. A [separate replay](results/rc2/actions.json) added an observer around its sampler, reproduced its original token counts and loss trajectory exactly, and matched every RC2 action, mask and reward digest. This is weaker evidence than logging the full comparison directly on both arms.

### Does the result survive alternating individual steps?

[The crossover test](crossover.py) holds two independent learners in the same processes with identical DDP settings, initial weights and pretokenized batches. It changes which learner goes first at every step and reverses that order at every epoch. Each timer uses the slower rank. Six fresh optimizer runs per side all favored RC2 against PyTorch at both sizes. That comparison includes RC2’s overlap of loss and token-count reductions with other work.

| Global batch | Padded input positions | Shared positions | Fewer positions | vs PyTorch DDP | vs RC2 with sharing off |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [4](results/rc2/crossover-4.json) | 7,114 | 4,805 | 32.5% | 1.28× | [1.27×](results/rc2/sharing-4.json) |
| [8](results/rc2/crossover-8.json) | 7,528 | 3,941 | 47.6% | 1.44× | [1.51×](results/rc2/sharing-8.json) |

In the last column both arms run the same RC2 update function with identical communication. Only `prefix_sharing` changes. The shared version won all six pairs at each size. Ratios ranged from 1.20× to 1.29× at batch four and 1.42× to 1.58× at batch eight.

The counts cover both workers and the timed part of one epoch. They include savings from dropping padding and unused trailing positions. The number of supervised targets stays at 320. Repetition was high enough to use the packed path on every measured microbatch. The same speedups should not be assumed for diverse or single-row inputs.

### Does the whole workflow finish sooner?

A [separate six-pair study](results/rc2/pipeline.json) starts two new workers for each stage. It trains 144 SFT steps with an asynchronous save every 16 steps, then eight GRPO batches saving every four. Each policy uses its own supervised export. Each arm must reproduce the archived weights and all 320 per-query grades for its seed. Both exports are evaluated with stock Transformers and PEFT. This series grades each query individually. It starts with locally staged data, packages, model and a warmed evaluator.

| Interval | RC2 seconds | RC1 seconds | Paired ratio | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| SFT launch through exit | 34.89 | 31.04 | 1.13× | 4 / 6 |
| GRPO launch through exit | 13.36 | 22.07 | 1.96× | 6 / 6 |
| Both launches | 48.93 | 54.27 | 1.31× | 6 / 6 |
| Including independent evaluation | 90.54 | 91.33 | 1.11× | 3 / 6 |

The launches include worker initialization, data loading, checkpoints, export and shutdown. Totals add job preparation and both evaluations. Each seed was repeated with the release order reversed. Arm medians come from different runs, so they need not add up and can even rank the two methods differently from the median ratio. The combined launches consistently favored RC2. **The complete workflow with one-at-a-time grading had no consistent winner.** The ratio ranged from 0.96× to 1.51×.

We then repeated all six pairs with [batched evaluation](results/rc2/batched.json) on both releases. The evaluator grades up to 16 queries at a time. Both arms passed the original per-query checks on all 3,840 individual grades (repeated evaluations of the same 160 questions). All 24 adapter weight hashes matched their corresponding original exports. The largest absolute difference from the scalar mean target NLL was 0.00000045.

| Interval with batched evaluation | RC2 seconds | RC1 seconds | Paired ratio | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| SFT launch through exit | 33.97 | 33.96 | 1.23× | 4 / 6 |
| GRPO launch through exit | 11.60 | 23.79 | 2.17× | 6 / 6 |
| Both launches | 45.57 | 57.23 | 1.49× | 6 / 6 |
| Including independent evaluation | 64.11 | 73.55 | 1.33× | 5 / 6 |

The full run ratios ranged from 0.981× to 1.444×. One win was just 1.002×. The two grading series ran at different times on a shared machine. Differences between series cannot be attributed entirely to evaluator batching. The two training launches combined were faster for RC2 in all 12 pairs.

RC1 stopped at step 17 on its first attempt at pair five in the batched series. Its loader reported a shard change. Metadata had changed, and the file contents after the stop still matched the pinned hashes. There is no time for that incomplete run in the comparison. We verified the eight completed runs for pairs one through four, staged the same two inputs once before warmup, and started pairs five and six from scratch in a fresh directory. Both releases read the same files. The RC1 code remained unchanged. RC2 [rechecks the bytes](../hematrain/data.py) on a change to file status time alone.

### Longer GRPO prompts

The [full two-worker control](results/rc2/long.json) prepends eight demonstrations from the supervised training split to each of the 32 BANKING77 rollout queries. Each prompt has 383–407 tokens. After one warmup batch we time three full GRPO batches with four prompts each. Both arms use the same seed-42 SFT export, four generations per prompt, an eight-token cap, KL weight 0.02 and two optimizer updates per batch.

The shared learner won all four pairs at a median **3.20×** (range 3.10–3.70×). Arm medians were 4.00 and 1.19 valid action tokens/s. Median peak RSS per worker fell from 4.08 to 2.29 GB. The largest loss gap was 0.00000313. Every sampled token, mask and reward matched by digest. These were long prompts with very short replies. The 48 measured completions contained just 96 valid actions, including EOS. This is a timing test on a different prompt format, with no held-out quality claim.

A [separate one-thread experiment](results/rc2/branch.json) measures policy scoring, the objective and backward only. One prompt fans out to four samples with at most 32 new tokens. Each pair uses the exact same trajectory and compares a fresh differentiable cache to ordinary teacher forcing. There is one warmup pair followed by six alternating pairs. The length reward is a test fixture. This isolated policy-gradient control sets KL weight to zero. Timing excludes reference scoring, sampling, synchronization, optimizer steps and grading. The measured full GRPO jobs use a frozen reference with KL weight 0.02.

| Prompt tokens | Valid actions | Ordinary median | Shared median | Paired speedup | Relative gradient error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 87 | 2.582 s | 0.886 s | 3.04× | 0.0000131 |
| 512 | 80 | 7.995 s | 1.795 s | 4.42× | 0.0000176 |
| 1,024 | 63 | 13.453 s | 2.792 s | 4.79× | 0.0000320 |

The error is the L2 norm of the difference across 460,800 trainable gradients divided by the ordinary gradient norm. Maximum log-probability difference was below 0.000021 and loss difference below 0.000001. Each width uses one sampled trajectory. A full RL job also pays to generate and reward the samples.

### Longer generated replies

A [second full GRPO control](results/rc2/sums.json) fixes the prompt at 46 tokens and allows 48 generated tokens per completion. It asks the unadapted 135M model to explain a small addition problem. The reference is the frozen base. The numeric reward, group normalization, reference penalty and two updates per batch all run inside the timer. This is a synthetic throughput test. The reward accepts a correct final number even if the explanation is flawed.

Each timed arm produced the same 1,840 valid actions in 48 completions, or 38.33 actions per completion. The samples, masks and rewards matched by digest. Nine of 12 measured groups had reward variation and the largest loss gap was below 0.0000008. Sharing won all four pairs with a median **1.37×** ratio (1.07–1.57×). Arm medians were 94.33 and 74.60 action tokens/s. Peak worker RSS fell from 2.05 to 1.94 GB. The gain was smaller than on the long prompts with two-token replies. Neither experiment measures a production reasoning run.

### Memory versus sharded decoding speed

In a separate [four-pair comparison](results/rc2/sharded.json), two FSDP workers shared histories in both arms. We allowed up to eight new tokens instead of four. Only the retention of gathered parameters during decoding changed. The default had a median of 4.51 valid actions/s. Retention gave 7.96 actions/s, for a paired median of 1.71× and four wins. Every loss and sampled action digest matched. Peak RSS per worker rose from 1.17 to 1.43 GB. The largest and smallest paired ratios were 1.92× and 1.68×.

Full retention requires space for all gathered weights as well as shards, buffers and caches. Both arms used FSDP. DDP may be faster when the model fits on one device.

In a [second trial with a 256 MiB limit](results/rc2/budgeted.json), 11 of 31 units fit, retaining 244.22 MiB. The comparison used the same jobs and sampled actions as the full-retention experiment. Relative to gathering all weights again on each token, the limited setting won four of four pairs with a median throughput ratio of **1.89×** (1.56–2.74×). The median launch ratio was **1.48×** (1.04–1.58×), including startup, saving, export and shutdown. Each run measured 198 valid actions in 96 completions. Every loss and action digest matched the control. Median peak RSS per worker rose from 853 to 1,019 MiB.

The machine was heavily loaded during this second trial. Arm medians were 1.56 and 0.68 valid actions/s. The control was much slower than in the first trial. These data cannot rank partial against full retention. The budget applies only to the extra gathered weights held between tokens.

## Did it learn the same task?

We used the same four [BANKING77 intents and fixed split](README.md#four-intents-from-banking77) as RC1. There were 192 supervised examples, 32 prompts for RL and 160 held-out queries. Every arm received 144 supervised updates. Then it started from **its own** supervised export for eight GRPO batches with four generations per prompt, two policy updates and a frozen starting adapter for KL. All 24 training jobs used two DDP CPU workers with global batch four, microbatch two, a rank-eight q/v adapter and the pinned SmolLM2-135M-Instruct snapshot. Each seed evaluates the same 160 queries, for 480 evaluations in each sum below.

| Method | Exact after SFT, seeds 42 / 43 / 44 | Sum | Exact after GRPO, same seeds | Sum | Mean target NLL after GRPO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary DDP | 146 / 147 / 143 | 436 | 148 / 150 / 146 | 444 | 0.12128 |
| Shared histories | 146 / 147 / 143 | 436 | 148 / 150 / 146 | 444 | 0.12132 |
| 12-bit exchange | 144 / 148 / 143 | 435 | 145 / 150 / 145 | 440 | 0.12184 |
| 8-bit exchange | 137 / 147 / 142 | 426 | 147 / 144 / 143 | 434 | 0.13904 |

The [raw records](results/rc2/banking.json) include the adapter hashes, per-query grades and NLL. Independent Transformers generation checked all 160 graded answers for every model. A full match needs the correct code and EOS. The unadapted model scored zero on this constrained output format.

All six ordinary DDP exports matched the RC1 adapter weight files byte for byte. Shared histories changed the weights. Each of the 960 grading outcomes across the two stages and three seeds still agreed with ordinary DDP. The largest absolute difference in mean target NLL for any paired stage was 0.000203. Equal grades can hide different wrong answers. These data do not establish quality on general SFT or RL tasks.

**Recommendation.** Start with ordinary DDP. Try sharing when prompts repeat and inspect the matched runs on the actual devices. Both integer transports reduced the total number of correct answers here. Use them only after a link test and an independent validation run on the target workload.

## Reproduce RC2

Use the [source environment and compiler](../docs/release.md#local-release-gate). Stage the pinned snapshot, public BANKING77 files and dedicated ZeRO environment using the [download and environment commands](README.md#reproduction). Run one experiment at a time. All measurements below use one CPU thread per rank. Choose fresh filenames. Keep raw traces even when a timing comparison fails.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
model=models/SmolLM2-135M-Instruct
data=data/banking77
out=runs/rc2-study
mkdir "$out"
for seed in 42 43 44; do
  python -m benchmarks.pretrained --model "$model" --banking77 "$data" \
    --seed "$seed" --performance --out "$out/stages-$seed"
  python -m benchmarks.pretrained --model "$model" --banking77 "$data" \
    --seed "$seed" --codec int12 --out "$out/twelve-$seed"
done
adapter="$out/stages-42/ddp/adapter-000000000144"
```

The [quality record](results/rc2/banking.json) is an array of the three paired seed records. For each seed, check identical snapshot, revision, device, base evaluation, seed and split hashes, then merge only the two additional 12-bit stages into the performance run.

For the release comparison, build a separate checkout of the fixed RC1 source. Do this from a repository containing the initial commit. Use the RC2 Python environment for both arms. The harness verifies the previous import path and Blood version string before training.

```sh
previous=$(mktemp -d)
git archive cf627ed3042e6bbb0ff5f57825c5577907aa8b99 | tar -x -C "$previous"
make -C "$previous" build BLOOD="$PWD/.tools/blood-0.0.25/blood"
compare_pair() {
  name=$1
  ref=$2
  batch=$3
  warm=$4
  steps=$5
  shift 5
  runtime=.venv/bin/python
  if [ "$ref" = deepspeed ]; then runtime=runs/zero-env/bin/python; fi
  "$runtime" -m benchmarks.compare --baseline "$ref" --workers 2 --model "$model" \
    --banking77 "$data" --prefix-sharing --micro-batch "$batch" --warmup "$warm" \
    --steps "$steps" --repeats 6 --report "$out/$name.json" \
    --diagnostic "$out/$name-rejected.json" "$@"
}
compare_pair sft-pytorch torch 2 8 40
compare_pair sft-rc1 previous 2 8 40 --previous "$previous"
compare_pair sft-b8-pytorch torch 4 4 20
compare_pair sft-b8-rc1 previous 4 4 20 --previous "$previous"
compare_pair grpo-rc1 previous 2 2 6 --previous "$previous" --grpo-adapter "$adapter"
compare_pair sft-zero deepspeed 2 8 40
compare_pair sft-trl-ce trl-shared 2 8 40
# A loss mismatch should exit nonzero and leave only a diagnostic.
compare_pair sft-trl trl 2 8 40
```

Run the independent timing controls and the long-context gradient check from the same shell after inspecting the diagnostics.

```sh
python -m benchmarks.pipeline --model "$model" --banking77 "$data" \
  --previous "$previous" --out "$out/workflow" --report "$out/pipeline.json"
python -m benchmarks.pipeline --model "$model" --banking77 "$data" \
  --previous "$previous" --eval-batch-size 16 --out "$out/batched" --report "$out/batched.json"
python -m benchmarks.actions --previous "$previous" --job "$out/stages-42/grpo.json" \
  --paired "$out/grpo-rc1.json" --report "$out/actions.json"
for batch in 4 8; do
  python -m benchmarks.crossover --model "$model" --banking77 "$data" \
    --batch "$batch" --repeats 6 --report "$out/crossover-$batch.json"
  python -m benchmarks.crossover --model "$model" --banking77 "$data" \
    --reference standard --batch "$batch" --repeats 6 --report "$out/sharing-$batch.json"
done
python -m benchmarks.branch --model "$model" --adapter "$adapter" --report "$out/branch.json"
```

The full workflow benchmark validates against the archived [three-seed scores](results/rc2/banking.json). All runs start a fresh two-worker training group for each stage. Independent evaluation loads the base model and exported weights with stock PEFT and Transformers. Both releases use the same evaluator within each pair. A batch of 16 sorts by length, pads on the left, scores only the two relevant output positions, and restores the original order. Both evaluation modes also run stock greedy generation on every query without its answer. The optional batching changes the order of floating-point operations. Per-query grades and adapter weight hashes must still match the original records exactly. Mean target NLL must match exactly for the scalar check and within 0.00001 for batched evaluation.

### Repeat with longer prompts and sharded weights

Start with the seed-42 GRPO job. Keep both the original data directory and the adapter export. The first two jobs test full and partial FSDP weight retention with an eight-token generation cap. For the long-prompt job, prepend eight labeled demonstrations in a fixed round-robin order, two from each training category. No held-out query appears in the context.

```sh
base="$out/stages-42"
python - "$out" "$base" <<'PY'
import json
import sys
from pathlib import Path
from tokenizers import Tokenizer

out, base = map(Path, sys.argv[1:])
job = json.loads((base / "grpo.json").read_text())
cfg = job["train"]
cfg.update(strategy="fsdp", prefix_sharing=True, max_new_tokens=8,
           async_checkpoint=False, output=str(out / "shard-study"))
(out / "shard-study.json").write_text(json.dumps(job, indent=2) + "\n")
limited = dict(job, train=dict(cfg, retain_rollout_weights=True, rollout_weight_budget_mib=256,
                                output=str(out / "budget")))
(out / "budget.json").write_text(json.dumps(limited, indent=2) + "\n")

def examples(split):
    return [json.loads(line) for line in (base / split / "train.jsonl").read_text().splitlines()]

sft = examples("sft-data")
prefix = "".join(
    row["prompt"] + row["response"] + "<|im_end|>\n<|im_start|>"
    for i in range(2) for row in sft[i::48]
)
data = out / "long-data"
data.mkdir()
lengths = []
tok = Tokenizer.from_file(str(Path(cfg["model"]) / "tokenizer.json"))
with (data / "train.jsonl").open("x") as f:
    for row in examples("policy-data"):
        row["prompt"] = prefix + row["prompt"]
        lengths.append(1 + len(tok.encode(row["prompt"], add_special_tokens=False).ids))
        print(json.dumps(row), file=f)
print(len(lengths), min(lengths), max(lengths))
assert len(lengths) == 32 and min(lengths) >= 256 and max(lengths) <= 512
cfg.update(strategy="ddp", data=str(data), max_length=512, output=str(out / "long-job"))
(out / "long-job.json").write_text(json.dumps(job, indent=2) + "\n")
PY
python -m benchmarks.fleet "$out/shard-study.json" --switch retain_rollout_weights \
  --warmup 2 --steps 6 --repeats 4 --report "$out/sharded.json"
python -m benchmarks.fleet "$out/budget.json" --switch retain_rollout_weights \
  --warmup 2 --steps 6 --repeats 4 --report "$out/budgeted.json"
python -m benchmarks.fleet "$out/long-job.json" --switch prefix_sharing \
  --warmup 1 --steps 3 --repeats 4 --report "$out/long.json"
```

For the longer replies experiment, create 32 deterministic math prompts. Use the same seed and optimizer settings with the unadapted base model as reference.

```sh
python - "$out" "$base" <<'PY'
from pathlib import Path
import json
import sys

out, base = map(Path, sys.argv[1:])
math = out / "sums"
math.mkdir()
with (math / "train.jsonl").open("x") as items:
    for a in range(2, 6):
        for b in range(1, 9):
            prompt = (
                f"user\nA shelf had {a} books. I added {b} books. "
                "How many books are on the shelf now? Explain the calculation "
                "in one sentence and end with the total as a number."
                "<|im_end|>\n<|im_start|>assistant\n"
            )
            print(json.dumps(dict(prompt=prompt, answer=str(a + b))), file=items)
job = json.loads((base / "grpo.json").read_text())
config = job["train"]
config.pop("adapter")
config.update(data=str(math), output=str(out / "sums-policy"), kl_reference="base",
              temperature=1.0, max_new_tokens=48, async_checkpoint=False)
(out / "sums-job.json").write_text(json.dumps(job, indent=2) + "\n")
PY
python -m benchmarks.fleet "$out/sums-job.json" --switch prefix_sharing \
  --warmup 1 --steps 3 --repeats 4 --report "$out/sums.json"
```

### Check a second model and prompt order

The [format control](format_shift.py) uses [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) with the same public data. The code verifies all seven model files and each prepared split by SHA-256. Run the two formats separately on an idle host with enough RAM for two FP32 replicas. The command leaves eight exports plus checkpoints for inspection per format. Keep the model files and public datasets outside the release.

```sh
qwen=models/Qwen3-0.6B
HF_HUB_OFFLINE=0 python - "$qwen" <<'PY'
from pathlib import Path
import sys
from benchmarks.format_shift import DIGESTS, MODEL, REVISION, digest
from huggingface_hub import snapshot_download

out = Path(sys.argv[1])
out.mkdir()
snapshot_download(MODEL, revision=REVISION, local_dir=out, allow_patterns=list(DIGESTS))
assert all(digest(out / k) == v for k, v in DIGESTS.items())
PY
for first in instruction query; do
  python -m benchmarks.format_shift --layout "$first" --model "$qwen" \
    --banking77 "$data" --out "$out/qwen-$first" || exit 1
done
```

The download needs network access. Training and grading use local files. A split mismatch, truncation, incompatible loss trace, incomplete adapter, inconsistent export hash within an arm or relative L2 error above 0.001 invalidates the result.

### Compare over the network

For the Linux tests, set up [the disposable SSH lab](../docs/release.md#isolated-linux-network-lab) and its `network_trial` shell function. Both peers need enough memory for the pretrained model. The datasets, model files, credentials and training outputs remain inside the lab for each invocation. The controller copies only the required public inputs into the test volume. Only the result JSON and terminal logs leave the lab.

```sh
network_trial --compare-only --compare 6 --compare-with prefix --model "$model" \
  --banking77 "$data" --report "$out/linux-prefix.json"
for codec in int12 int8; do
  network_trial --compare-only --compare 3 --compare-with "$codec" --model "$model" \
    --limited-image hematrain-limited:local --report "$out/linux-$codec.json"
done
```

Use the [paired launcher](../docs/optimization.md#run-a-paired-measurement) to measure the actual workload on provisioned hosts. Keep a held-out quality check separate from the timing run. RC2 timing jobs have unique output paths, no retries, two synchronization points around the timed steps and one extra step to keep the final save outside the measurement. The runner fails closed if the measured build, counts, data or loss checks disagree.

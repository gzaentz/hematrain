# HemaTrain RC2 measurements

All runs used CPUs. The Mac experiment log records the source revisions below. The early timing records alone cannot attest the checkout or the physical host.

| Experiment | Source revision |
| --- | --- |
| Initial 135M comparisons and grades | `e4238cedcde8c7f1ee547d7e4b8e0bb28cd4f44e` |
| 256 MiB retention against resharding every token | `1dd5091c52613a5ee6dc5e953a245228730d4b75` |
| Batch-eight TRL and ZeRO-2, full versus limited retention, Qwen3 | `43223767afdfbbab0fb19a579010c622ad53e01e` |
| TRL policy comparison | `666ef80c8468f216c90492edf3ad051c7e4455d9` |
| Paired two-host controller and worker source checks | `950ade16ba174e66ad9f2489957fec2f90ff6dba` |
| Worker used to diagnose the Linux memory failure | `a73ccd2d88988b60c3567d694d7998f3819e2ecb` |
| Linux sharing comparison with per-pair logging | `6060fe207c29e209984f7def5afbdd7056d5549e` |
| Version checks and separate-kernel measurement harness | `f4b25e64c243cabb9312f2e3ad7904bae74d8e0e` |
| Linux CPU projection fix and worker used in the final Linux runs | `6c67dd39b0d06f07029fd8859e3dd6cf61c64d48` |
| Shaped-link experiments with independent grading | `2bcf39efa3c1574f0a225b9f298597b72d0c3466` |
| Two-guest controls for complete training loops | `b1411b04ea3c1505f53d572b3dd2dbb9163d11fd` |
| One-epoch starting adapter option, same updates and sampler | `b7a738448bd627e15806536c0c92c28e56afbbb6` |
| Independent grading on reserved questions | `a04095d06f9e05d97aa948ccf87bc2bcdb1c113d` |
| Score probe and decision rule for comparing two training budgets | `2ea26876be164576009d21d89e46683bec7f7b1e` |
| Four-arm comparison from the early policy on the Mac | `c678349b380cd24820f852d97d967e1c4e2eb808` |

The final worker accounts for shard padding. All 272 base tensors and 120 initial adapter tensors in the early budget trial had an even first dimension on two ranks. The final SSH startup fix leaves the training code unchanged. Alternating Qwen3 trials check graded adapters and input hashes. Subsequent benchmark edits added an untimed diagnostic and preserved nonfinite values in rejected traces.

The memory fix changes Linux CPU scoring and batched grading. The earlier Mac measurements keep their original source and worker identifiers. The completed Linux release tests use the packaged worker with SHA-256 `41eb1b8a8633921045a46e30e584f92660c5a33c1b7722f46d272061d1072760`. The [emulated x86-64 run](results/rc2/linux-x64.json) checks installation, all-reduce, all-gather, 24 LoRA updates, 12 GRPO batches with 384 completions and reopening the final export. It contributes no timings.

## How to read the speed tests

The reference and candidate alternate first position. The primary comparisons report the median of six ratios. Each ratio divides RC2 tokens per second by the reference rate in the same pair. Other experiments specify their own trial counts. The rates in the table are the two separate medians. Dividing those medians answers a different question. The machine was shared and conditions changed during the study. Compare inside each row. Six trials do not establish a hardware-independent ranking.

- **SFT.** Each side processes the full 192-example split in the same order. We warm up on 32 examples, then time 160 examples. At global batch four this is eight warmup and 40 timed updates. At eight it is four and 20. Only 320 target tokens count, including EOS. The ordinary PyTorch path already projects just the supervised positions. The [two-host CUDA procedure](../docs/optimization.md#compare-cuda-workers-against-pytorch-ddp) can repeat the alternating-step comparison on a private fabric. All comparisons use the same adapter, AdamW settings and FP32.
- **GRPO.** Both arms load the same seed-42 DDP SFT export. Two batches warm up the workers. The timer covers six more batches, including decoding, reward and reference evaluation, backward passes and 12 optimizer updates. Four prompts per batch and four generations per prompt give 96 measured completions. These are unusually short answers with a four-token cap. Reported rates count valid sampled actions once, including EOS.
- **Timing.** [RC2](../hematrain/measurement.py) brackets the measured window with barriers, records the longest elapsed time across ranks, and includes metrics and the input pipeline. Each native run uses one extra step for a final checkpoint outside the timer. Both ordinary PyTorch and ZeRO-2 use barrier-bounded windows. RC1 exposes only rank-zero time after a synchronous post-optimizer metric reduction. Cross-release comparisons include every change to the worker. An earlier exploratory RC2 SFT timer could miss the slow worker’s last optimizer step. We discarded those timings and reran the comparisons.
- **Memory.** Peak RSS is the largest high-water mark of any worker process, including setup. In particular, standard DDP synchronizes the initial weights, whereas HemaTrain checks materialized replica digests. RSS does not measure just activations or total machine memory.
- **Rejection.** The [harness](compare.py) requires matched sample, token and update counts. Every loss, including warmup, must be close with relative tolerance 0.0001 and absolute tolerance 0.00001. At batch four, standard TRL missed the gate on 11 of 48 steps in the first pair, starting at step 35. Its largest absolute gap was 0.0006014. The [rejected trace](results/rc2/sft-trl-rejected.json) contains no timings. [TRL with shared loss](trl_baseline.py) uses the TRL loop with the ordinary selected-target cross entropy. Its timing does not establish a speed advantage over stock TRL.

## What got faster on one Mac

These measurements use one Apple M4, macOS 26.6.2, Python 3.12.14, PyTorch 2.16.0, Transformers 5.27.1 and PEFT 0.22.0. Both CPU ranks run with one compute thread and communicate over Gloo. Each row compares RC2 with shared histories against one reference on SmolLM2-135M-Instruct. The fixed snapshot and split hashes are in the linked files.

| Workload and global batch | Reference | RC2 tokens/s | Reference tokens/s | Paired ratio | Range | RC2 wins | Peak MiB, RC2 / reference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SFT · 4](results/rc2/sft-pytorch.json) | PyTorch DDP | 46.29 | 38.44 | 1.28× | 1.09–1.49 | 6 / 6 | 1,153 / 1,581 |
| [SFT · 4](results/rc2/sft-rc1.json) | HemaTrain RC1 | 30.04 | 24.83 | 1.24× | 0.83–1.45 | 5 / 6 | 1,153 / 1,152 |
| [SFT · 4](results/rc2/sft-zero.json) | DeepSpeed 0.20.4 ZeRO-2 | 36.99 | 28.69 | 1.30× | 1.13–1.56 | 6 / 6 | 1,153 / 1,155 |
| [SFT · 4](results/rc2/sft-trl-ce.json) | TRL 1.20.0 with matching loss | 42.98 | 35.47 | 1.28× | 0.87–1.54 | 4 / 6 | 1,153 / 1,806 |
| [SFT · 8](results/rc2/sft-b8-pytorch.json) | PyTorch DDP | 48.92 | 30.96 | 1.54× | 1.25–1.79 | 6 / 6 | 1,152 / 1,657 |
| [SFT · 8](results/rc2/sft-b8-zero.json) | DeepSpeed 0.20.4 ZeRO-2 | 24.47 | 20.29 | 1.42× | 0.89–2.11 | 5 / 6 | 1,171 / 1,285 |
| [SFT · 8](results/rc2/sft-b8-rc1.json) | HemaTrain RC1 | 37.95 | 27.28 | 1.46× | 1.08–1.62 | 6 / 6 | 1,153 / 1,205 |
| [GRPO · 4](results/rc2/grpo-rc1.json) | HemaTrain RC1 | 37.64 | 12.26 | 3.30× | 2.73–3.77 | 6 / 6 | 1,152 / 1,593 |

PyTorch already skips unneeded vocabulary projections and uses DDP bucket views. DeepSpeed uses its CPU accelerator and ZeRO-2 with a single bucket sized to fit this adapter. The separate TRL control replaces its fused head and auxiliary metrics with the same selected-target cross entropy. These comparisons use ordinary padded rows as the reference. Other implementations can use prefix sharing as well. No accelerated GPU stack was measured.

**Stock TRL at batch eight.** The [first six pairs](results/rc2/sft-b8-trl.json) met the original loss tolerance across all 24 updates, with a largest absolute gap of 0.00006342. They are listed separately because of extreme timing variation. RC2 won five of six pairs with a median paired ratio of 1.99× (0.69–30.58×). Both runs did the same work, but the fourth pair measured 282.4 seconds for TRL and 9.2 for RC2. The RC2 windows in the first three pairs all took at least 189 seconds. In the last three, none exceeded 11 seconds.

A [second series of six pairs](results/rc2/sft-b8-trl-repeat.json) passed the same loss check. RC2 finished the measured updates sooner in all six pairs. The median ratio was 2.83× (1.69–44.21×), including one pair that took 350.9 seconds for TRL and 7.9 for RC2. The magnitude of the difference remains unreliable. We report both series and exclude stock TRL from the speed summary.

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

### GRPO with the TRL learner

The [policy comparison](policy_steps.py) starts each pair with separate copies of the seed-42 DDP adapter, independent AdamW states and a shared frozen SmolLM2 backbone. Each step uses four prompts and samples four answers per prompt. The order alternates between steps and reverses on the next trial. We reset each rank's sampling seed to the same value in both arms for the step. Each learner generates its own tokens on its own current policy. Both use HemaTrain’s cached sampler and population-standardized advantages.

TRL 1.20.0 initializes a real `GRPOTrainer`, including its frozen reference adapter and fused head. The comparison uses its reference scorer and unmodified `compute_loss` on DDP. We select sequence-normalized GRPO, token ratios, clipping at 0.2 and a KL penalty of 0.02 with bias correction disabled. Both arms take two updates on the same sampled batch. TRL computes its own entropy and clipping metrics. HemaTrain uses history sharing and its ordinary metrics. This compares two online learning steps with a common sampler. It excludes the TRL data and generation loop, tokenization, startup, checkpointing and evaluation.

Each of six planned pairs has two warmup and six measured batches. The checks cover both ranks and every update, including warmup. We require matching input, action, mask, reward and advantage hashes, the same loss tolerances as SFT, maximum log-probability gap at most 0.0002 and relative adapter L2 error at most 0.001. The first mismatch ends the study and withholds all timing.

All [six pairs](results/rc2/policy.json) passed. The median ratio was **4.11×** (3.53–4.64×) in wall time and **3.94×** (3.80–4.22×) in worker CPU time. We sum the slower rank's elapsed time for each step in a window. On the second clock, we sum both ranks' process CPU seconds. Both clocks favored HemaTrain on all 36 timed batches. Across those windows each arm produced 1,165 valid action tokens in 576 completions. Rewards varied within 45 of 144 groups. The six trials resampled the same 32 prompts with different seeds.

The largest of 192 rank-local loss gaps was 0.00000999868, just within the absolute tolerance of 0.00001. The maximum relative L2 difference in the 460,800 trainable weights was 0.00002039. Saturated CPU scheduling and very short replies limit generalization. This test does not compare generation engines, measure time to a held-out quality target or establish an end-to-end TRL speed ratio.

Git revision `666ef80c8468f216c90492edf3ad051c7e4455d9` contains the measured source. The raw record pins both benchmark and worker hashes. This Mac run predates the Linux-only CPU projection change. The [additional comparison from a weaker starting point](#do-the-losses-agree-on-the-same-samples) failed the same loss check.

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

The machine was heavily loaded during this second trial. Arm medians were 1.56 and 0.68 valid actions/s. The control was much slower than in the first trial. These two separate trials cannot rank partial against full retention. The budget applies only to the extra gathered weights held between tokens.

We therefore ran [six direct pairs](results/rc2/full-vs-budget.json) on the same worker build. Retaining all 31 units (516.65 MiB) versus the 11 that fit the 256 MiB limit yielded a median training ratio of **1.43×** (0.90–3.60×) and a whole-launch ratio of **1.29×** (0.95–2.94×). Full retention won five pairs on each clock. Median peak RSS per worker rose from 1,093 to 1,414 MiB. All 12 runs reproduced the same action digest and losses. On this model the lower limit traded speed for memory. The speed difference varied substantially across pairs.

### Does prompt order matter on a second model?

We repeated the paired sharing test on the [Qwen3-0.6B snapshot](format_shift.py). This time the model writes a complete JSON object naming the intent. Targets include EOS and range from seven to ten tokens. Both conditions use the same tickets and labels. Moving the instruction changes the context and can change the task itself. Each row compares sharing on and off **within one prompt format**.

Each arm trains for nine batch-eight steps with two CPU workers. The six timed steps after warmup cover 48 examples and 394 target tokens. A ninth update, checkpoint and export are included only in the launch measurement. Each format has four pairs. The number of shared microbatches counts both ranks over the six timed steps.

| First in prompt | Packed microbatches | Input positions, ordinary → shared | Training ratio | Launch ratio | Exact answers, on / off |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Instruction](results/rc2/qwen-instruction.json) | 12 / 12 | 4,084 → 1,940 | 1.90× | 1.62× | 105 / 105 |
| [Ticket](results/rc2/qwen-query.json) | 0 / 12 | 4,040 → 4,040 | 0.61× | 0.68× | 126 / 126 |

The instruction-first comparison favored sharing in all four timed windows (1.73–3.30×) and all four launches (1.36–3.35×). The final adapters differed by 0.00000346 in relative L2 norm. Both models generated identical greedy answers for all 160 held-out queries by digest. The timing ranges reflect substantial changes in machine load. Timing excludes independent grading.

The ticket-first batches used the ordinary forward pass in both arms. All four pairs favored disabling the sharing check. Training ratios ranged from 0.028× to 0.96×. The first measured windows took **919 versus 26 seconds** for identical model inputs. The final adapter hashes, all losses and all held-out generations matched exactly. The machine was shared and heavily loaded. We cannot attribute that difference to the cost of checking for common histories. Keep timing and model quality separate. Both formats train briefly and evaluate on the same 160 tickets, and neither accuracy is a production estimate.

### Alternating Qwen updates on the same workers

We repeated both formats with [one frozen Qwen3 backbone per worker](format_steps.py). Each learner has independent LoRA tensors and AdamW moments. We restore the appropriate LoRA weights before timing every update on the same pretokenized inputs. The order flips every step and reverses again on the next trial. The timer uses the longer of the two worker times for each step. Each of six paired windows covers six measured updates after two warmup updates. A ninth untimed update must reproduce every tensor in the corresponding independently graded adapter, on both ranks.

| First in prompt | Paired window ratio | Range | Faster windows | Faster steps | Median process CPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Instruction](results/rc2/qwen-steps-instruction.json) | 2.05× | 1.66–2.83 | 6 / 6 | 36 / 36 | 1.92× |
| [Ticket](results/rc2/qwen-steps-query.json) | 0.98× | 0.79–1.75 | 3 / 6 | 20 / 36 | 1.02× |

For the last column, we sum CPU seconds over both worker processes for each window, including background threads, then divide the ordinary total by the shared total within each pair. This helps distinguish computation from time spent waiting to be scheduled. All 24 adapter checks matched the corresponding original export on each rank. With the instruction first, both clocks favor sharing. With the ticket first, the alternating windows had no consistent winner. These timings exclude loading, tokenization, switching LoRA weights, checkpointing and grading. The same 48 timed records appear in each repeat.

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

## Failure and resize checks

### Killed training processes

The [local release test](../docs/release.md#local-release-gate) used two or four CPU ranks on the Mac. We interrupted one worker with SIGKILL after step five, or step six for two-step DiLoCo windows. All 11 jobs restored step four and finished step 12. Their final trainable tensors, optimizer state, RNG state, data cursor, complete loss histories and exported weights matched the corresponding uninterrupted reference. From requesting the kill to the new group's `ready` event, the median was 13.19 seconds (10.35–16.77). These are individual fault injections into small synthetic jobs. They measure recovery with the same world size and a local filesystem.

| Mode | Full precision and local updates | Reduced precision |
| --- | --- | --- |
| SFT | [DDP](results/rc2/replay-ddp.json), [FSDP](results/rc2/replay-fsdp.json), [HSDP](results/rc2/replay-hsdp.json), [DiLoCo](results/rc2/replay-diloco.json) | [FP16](results/rc2/replay-fp16.json), [12-bit with sharing](results/rc2/replay-int12.json) |
| GRPO | [DDP](results/rc2/replay-grpo.json), [FSDP with sharing and retention](results/rc2/replay-fsdp-grpo.json), [DiLoCo](results/rc2/replay-diloco-grpo.json) | [FP16](results/rc2/replay-fp16-grpo.json), [8-bit with sharing](results/rc2/replay-int8-grpo.json) |

We separately [halved and then restored the worker count](results/rc2/resize.json) during synchronous SFT. DDP and FSDP used two, one and two workers. HSDP used four, two and four. The global batch stayed at four. Across all checkpoints and strategies the largest absolute adapter error against the single-worker reference was below 0.00000038. The [fixed-size comparison](results/rc2/parity.json) uses the same uneven-length, multi-shard data. DiLoCo has different synchronization semantics, so its [SFT](results/rc2/diloco-parity.json) and [GRPO](results/rc2/grpo-diloco-parity.json) controls use independent inner optimizers and an outer Nesterov reference.

In a [separate Linux ARM64 replay](results/rc2/linux-replay.json), two ranks trained SmolLM2-135M from the same public step-144 adapter as the memory diagnostic. We killed one process after batch five with batch four durable. The launcher restarted the same layout in 4.34 seconds. All 12 GRPO losses, 120 trainable tensors, optimizer state, RNG, data cursor and final export exactly matched a clean run.

### Forced container loss with the packaged worker

We used separate SSH containers in one ARM64 Linux VM, a shared volume, asynchronous checkpoints and a small model. Every run finished all 24 supervised steps and 12 policy batches. The first two drills retained gathered weights during generation. Each interval starts immediately before requesting the container kill and ends at the next worker `ready` event. These are individual observations and exclude the time to repeat lost work.

| Interrupted component | Phase | Ranks before → after | Last observed step / durable | Restored | Ready in |
| --- | --- | ---: | ---: | ---: | ---: |
| [FSDP writer](results/rc2/linux-retention.json) | GRPO | 2 → 1 | 5 / 4 | 4 | 3.61 s |
| [Hybrid-sharding writer, spare available](results/rc2/linux-hybrid.json) | GRPO | 4 → 4 | 5 / 4 | 4 | 4.85 s |
| [DDP controller](results/rc2/linux-controller.json) | SFT | 2 → 2 | 7 / 4 | 8 | 2.85 s |

Blood automatically replaced the lost worker host or shrank the group. With one remaining rank, accumulation doubled and the global batch stayed at four. Controller loss required **explicit relaunch**. The lab verified both peer processes had stopped and the writer lock was free by 0.28 seconds, then restarted the controller. The last progress event observed when the kill was requested is a lower bound. The controller run had already committed a later checkpoint by the time the workers stopped. The [fault procedure](../docs/release.md#isolated-linux-network-lab) includes the checks for abandoned writers and every replayed batch.

### Linux timing protocol

We excluded [three incomplete series](results/rc2/linux-interrupted.json) from the comparisons. The Mac was heavily shared. We kept every observed SFT window in launch order, including one that never cleared validation.

- With five virtual CPUs, 8 GiB and the small-model lab's 90-second watchdog, the fourth SFT run printed a final result and then timed out. Only the first pair cleared validation (0.68×). Across the four launches, 49 active steps took between 249 and 1,275 seconds.
- With three virtual CPUs, 4 GiB and the ordinary 300-second pretrained timeout, all six SFT pairs cleared validation. Sharing won two of six, with a median ratio of 0.96× and a range of 0.63–2.30×. The kernel killed a worker for lack of memory during the second GRPO launch.
- With the same three virtual CPUs and a 6 GiB VM, all six SFT pairs cleared validation again. Sharing won five of six (median 1.25×, range 0.68–3.96×). The first shared policy run finished and the ordinary policy ran out of memory. We kept every verified pair, including both timing windows and the full loss traces, in the interruption record.

### Why the policy ran out of memory

A [one-worker diagnostic](results/rc2/linux-projection.json) used the seed-42 DDP export from the Mac, ordinary GRPO with sharing off, a batch of two prompts and four generations per prompt. We checked nine updates in a fresh Linux process for each setting. We read the resident size and its high-water mark from `/proc` after each update. These are single observations, with no speed claim.

| Linux ARM64 CPU | Peak RSS | Largest RSS observed between steps |
| --- | ---: | ---: |
| Original RC2 development build | 3,269 MiB | 984 MiB |
| Original with fixed 128 KiB mmap threshold | 3,277 MiB | 982 MiB |
| Packaged RC2 | 1,652 MiB | 1,019 MiB |

The biggest allocation happened inside an update. Passing just a count to the model left a strided view of the last five positions. Tracing the first update showed a batched matrix multiplication with shapes `[8,5,576]` and `[8,576,49152]`. Gathering those positions by index produced one multiplication of `[40,576]` by `[576,49152]`. This cut the measured peak by 49.5%. The [allocator setting](https://sourceware.org/glibc/manual/latest/html_node/Memory-Allocation-Tunables.html) alone did not help. The sampled action digests agreed for the six timed steps, and the largest loss difference over all nine updates was below 0.0000052.

To repeat the diagnostic, use the same pinned CPU image and a fresh local GRPO job with `workers=1`, `global_batch=micro_batch=2`, `steps=checkpoint_every=9`, `benchmark_warmup=2` and synchronous checkpoints. Use the same adapter and dataset files in both builds. Compare the `done` event's `peak_rss_bytes`, not the resident size between updates. The diagnostic preserves the Linux kernel's KiB high-water mark rounded down to MiB.

A [second run from the documented setup](results/rc2/linux-repeat.json) rebuilt both wheels byte for byte. With a 4,800 MiB limit and the worker's final peak counter, the measurement went from 3,318 to 1,688 MiB, a 49.1% reduction. Both builds reproduced their original nine losses and action digest. Repeating the two-rank failure test restored batch four again, in 3.96 seconds.

### Comparing the completed Linux runs

We reran [both phases from the beginning](results/rc2/linux-prefix.json) on the same three-vCPU, 6 GiB Linux ARM64 VM that had exhausted memory. Both peers used the new wheel, so the ordinary arm also benefited from contiguous vocabulary projection. The two workers connected over an unshaped virtual network. Each phase alternated launch order over six pairs. The harness recorded each pair after validating it and admitted the series only after all 12 pairs passed.

| Shared versus ordinary RC2 | Tokens/s on / off | Paired ratio | Range | Launch ratio | Peak MiB per worker on / off |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT · batch four | 10.38 / 9.53 | 1.15× | 1.08–1.49× | 1.16× | 1,237 / 1,251 |
| GRPO · four replies per prompt | 12.16 / 3.33 | 3.86× | 3.47–4.48× | 3.17× | 1,209 / 1,667 |

Sharing won all six pairs on each clock in each phase. The launch clock covers SSH startup, loading, warmup, the timed updates, a final update with checkpoint and export, and shutdown. Both arms began SFT with fresh adapters. All policy launches used the same separately trained, 144-step SFT adapter. Every GRPO window had the same action digest, 96 completions and 194 valid actions. The maximum absolute loss gap was 0.00000883 in SFT and 0.00000227 in GRPO. The poorer SFT results in the interrupted runs show why these six wins alone cannot predict a speedup on another host.

## Training and grading on a slow link

We chose a final quality threshold of **144 exact answers out of 160 on each seed** before running this comparison. The same four-intent BANKING77 questions recur under seeds 42, 43 and 44. This is a fixed training budget with a final quality check. It cannot reveal the earliest step when a model first crosses the threshold.

Each run starts two Linux CPU workers over SSH and Gloo. Both share one VM. A Linux traffic shaper caps each worker’s egress at 5 Mbit/s and adds 20 ms of delay on egress. The workers use FP32 model weights and optimizer state. The only change is whether the gradients travel in FP32 or FP16. The ordinary run goes first on seeds 42 and 44. The compressed run goes first on 43.

Each arm trains a rank-eight LoRA adapter for 144 supervised updates, exports it, then starts eight GRPO batches with four completions per prompt and two optimizer updates per batch. Checkpoints are synchronous every 16 and four steps respectively. The policy starts from that arm’s own supervised adapter. Each exported adapter gets an independent evaluation with stock Transformers and PEFT, checking greedy generation against the teacher-forced outcome on every query. Answers must have the correct code and EOS. Different weights can generate different tokens, so this comparison uses equal prompt budgets and final grades.

The job timer includes launching, training, checkpoints, export and shutdown for both stages. We add the time for two fresh evaluations in batches of up to 16. Model staging, lab setup and reading interface counters sit outside those timers. TX sums the bytes sent by both workers during both training launches, including SSH and Gloo. Shared storage is a local volume outside the shaped link.

In the [paired gradient comparison](results/rc2/linux-precision.json), FP16 reduced median traffic from 618.0 MB to 309.7 MB. Every pair finished sooner. The median ratio of the two job times within each pair was **1.55×**. The compressed runs got one fewer answer right across 480 tests. The seed-44 supervised grades were below threshold in both arms. Both final grades cleared it.

| Seed | Ordinary job | FP16 job | Time ratio | Ordinary exact after SFT → GRPO | FP16 exact after SFT → GRPO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 762.32 s | 478.86 s | 1.59× | 149 → 151 | 149 → 150 |
| 43 | 731.92 s | 472.91 s | 1.55× | 150 → 150 | 150 → 150 |
| 44 | 743.98 s | 508.48 s | 1.46× | 143 → 146 | 143 → 146 |

### Sharing while using FP16

We repeated [three pairs](results/rc2/linux-fp16-prefix.json) on the same link with FP16 in both arms. Only prompt sharing changed. Launch order again alternated. Both arms sent about 310 MB per job. Their per-query grades matched across all six evaluations, including **446/480** final answers. The median paired ratio was **1.06×**. This measures the extra benefit on an already compressed link. The near tie for seed 43 matters when deciding whether to enable sharing.

| Seed | FP16 without sharing | FP16 with sharing | Time ratio | Exact after SFT → GRPO in both arms |
| --- | ---: | ---: | ---: | ---: |
| 42 | 474.67 s | 449.10 s | 1.06× | 149 → 150 |
| 43 | 469.08 s | 466.84 s | 1.00× | 150 → 150 |
| 44 | 460.32 s | 414.95 s | 1.11× | 143 → 146 |

### Integer gradient exchange

These **separate** jobs used a small generated ticket fixture, 48 supervised updates and a 24-ticket test. Each comparison repeated seed 42 three times in alternating order. Medians below include launch through shutdown. Grading ran after timing. The shorter test misses the accuracy loss seen with 12-bit exchange in the larger three-seed BANKING77 experiment.

| Transport | FP32 → compressed traffic | FP32 → compressed launch time | Exact out of 24 |
| --- | ---: | ---: | ---: |
| [12-bit](results/rc2/linux-int12.json) | 185.4 → 70.3 MB | 181.86 → 98.48 s | 11 → 11 |
| [8-bit](results/rc2/linux-int8.json) | 185.4 → 47.3 MB | 180.76 → 74.16 s | 11 → 10 |

## Two Linux guests

The [two-guest procedure](../docs/vm-lab.md) tests real SSH launch, Gloo and an NFS server across separate kernel boots. Each guest has two virtual CPUs and 4 GiB of memory. Both guests run on the same physical Mac. In the fault experiment, storage and the controller remain available when the writer disappears.

The controller checks distinct kernel boot digests on each timed launch. It cross-checks the number of launches against each guest’s log and reconstructs the expected workload identity from the six model files, the training shard, optimizer settings, seed and package versions. The scaling comparison uses the same identity with sharing on and off. For the interruption test, the policy fingerprint also covers the exported weights, configuration and manifest of the exact supervised adapter we graded.

### Loss of the checkpoint writer

In a [separate GRPO run](results/rc2/vm-loss.json) we **powered off the first guest** after batch six. Batch four was durable. The hypervisor confirmed that the writer stopped and the second guest stayed up. The NFS server ran on the surviving guest. The independent Blood controller started a one-worker group that restored step four and reported ready **91.13 seconds** after the power-off request. The NFS lease was 90 seconds.

The remaining worker doubled accumulation from one to two microbatches, keeping the global batch at four. It replayed batches five and six and finished at batch 16. Counting each committed batch once gives 64 prompts, 256 completions and 515 valid generated tokens. The successful attempt alone recorded 48 prompts and 385 tokens. The wall clock from job launch to the final event was 133.17 seconds. On reopening, the policy passed export validation and answered 151/160 official questions correctly, compared with 149/160 before the policy run.

This is one failure observation with the storage service and controller still running. Losing the storage server itself can stall a hard NFS mount. A resized job can sample a different trajectory. The [same-layout crash test](results/rc2/linux-replay.json) separately checks exact replay.

### One worker versus two

We fixed the global batch at four, with two examples per microbatch. One worker accumulated twice. On two workers each rank processed one microbatch per update. The first 32 examples warm up each process. We time the next 160 examples through the optimizer, counting 320 target tokens and using the slower worker's clock. Whole-launch timing also includes startup, warmup, an extra save step, checkpoint, export and shutdown.

| Same workload on both layouts | One guest tok/s | Two guests tok/s | Paired ratio | Range | Efficiency | Whole-launch ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Sharing enabled](results/rc2/scale-shared.json) | 10.61 | 18.15 | 1.71× | 1.65–1.75× | 85.6% | 1.56× |
| [Sharing disabled](results/rc2/scale-plain.json) | 7.75 | 13.04 | 1.69× | 1.57–1.74× | 84.7% | 1.58× |

Adding the second guest reduced both times in all 12 pairs. Efficiency here divides the paired throughput ratio by two. Every step met the loss tolerance, with a maximum absolute difference below 0.000015. We ran all six sharing pairs before all six ordinary pairs. The table measures scaling **within each row**. Use the paired sharing tests for a comparison between settings.

### Alternating PyTorch DDP updates

The [crossover experiment](crossover.py) runs both learners in each process on the same tokenized rows. It alternates which learner updates first at every step and reverses that starting order across six repetitions. Both use FP32 weights and ordinary DDP over Gloo. The reference computes cross entropy at the selected positions without sharing. We report the sum of the slower rank’s time at each step, and separately the sum of process CPU time on both ranks. Loading, tokenization, saving and the eight or four warmup updates are excluded. These timings isolate the update, including synchronization.

| Global batch | Input positions, plain → shared | Time ratio | Range | CPU time ratio | Faster updates | Largest relative adapter L2 error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [4](results/rc2/vm-crossover-4.json) | 7,114 → 4,805 | 1.32× | 1.31–1.37× | 1.32× | 236 / 240 | 0.00000658 |
| [8](results/rc2/vm-crossover-8.json) | 7,528 → 3,941 | 1.65× | 1.61–1.70× | 1.64× | 120 / 120 | 0.00000472 |

The input counts include padding and cover one measured window across both ranks. Each window still trains on 320 target tokens. The elapsed and CPU ratios favored sharing in every window. Across all updates including warmup, the largest absolute loss difference was below 0.000011. The individual update counts describe these same 12 windows. Adjacent updates within a window are correlated.

### Training loops on two guests

These trials include the data stream and optimizer. Each arm starts new processes. We alternate order in six pairs per comparison, count the first 32 examples as warmup and time 160 examples with 320 target tokens. Loading, checkpointing and export fall outside this interval. The two guests use the same packages, one CPU thread per rank, the same seeded examples and a common NFS export. Each column of rates gives its own median. The ratio uses matched runs.

| Reference | Batch | HemaTrain tok/s | Reference tok/s | Paired ratio | Range | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [PyTorch DDP](results/rc2/vm-ddp-4.json) | 4 | 15.27 | 11.40 | 1.36× | 1.23–1.45× | 6 / 6 |
| [PyTorch DDP](results/rc2/vm-ddp-8.json) | 8 | 19.06 | 11.03 | 1.72× | 1.50–1.88× | 6 / 6 |
| [DeepSpeed ZeRO-2](results/rc2/vm-deepspeed-4.json) | 4 | 17.09 | 12.65 | 1.35× | 1.28–1.37× | 6 / 6 |
| [DeepSpeed ZeRO-2](results/rc2/vm-deepspeed-8.json) | 8 | 23.06 | 13.19 | 1.74× | 1.66–1.86× | 6 / 6 |
| [TRL SFT loss](results/rc2/vm-trl-4-rejected.json) | 4 | — | — | Rejected | — | — |
| [TRL SFT loss](results/rc2/vm-trl-8.json) | 8 | 21.23 | 9.69 | 2.24× | 2.09–2.30× | 6 / 6 |
| [TRL loop with shared loss](results/rc2/vm-trl-shared-4.json) | 4 | 17.64 | 13.10 | 1.33× | 1.27–1.37× | 6 / 6 |
| [TRL loop with shared loss](results/rc2/vm-trl-shared-8.json) | 8 | 23.84 | 14.08 | 1.69× | 1.62–1.71× | 6 / 6 |

The [reference loops](torch_baseline.py) use ordinary unshared rows. The DDP settings match HemaTrain. DeepSpeed 0.20.4 partitions the gradients and optimizer with ZeRO-2. Only the LoRA tensors are trainable. [Both TRL variants](trl_baseline.py) adapt the input stream and count valid targets globally. The first calls TRL 1.20.0’s own SFT loss. The last two rows replace it with HemaTrain’s selected-target loss, bypassing TRL’s head and associated metrics. Those rows answer a narrower question about the loop.

At four examples per update the first pair with TRL’s loss missed tolerance at 11 of 48 steps, starting at step 35, just as on the Mac. The largest difference was 0.000622. The controller stopped and recorded the losses without timings. At batch eight the maximum difference was below 0.00007475 and every pair passed. The absolute rates vary between sessions even for HemaTrain, so compare within rows. The DeepSpeed CPU build did not use asynchronous disk I/O, which this warm window does not exercise.

### Complete online GRPO runs

Both trainers started from the same adapter after 144 supervised steps. The [six pairs](results/rc2/vm-online.json) alternate launch order across seeds. Each arm uses 32 prompts, draws 128 completions in eight batches and takes 16 optimizer steps. We matched each rank’s tokenized prompts, learning rate, clipping, reference initialization and reward function. HemaTrain uses prefix sharing. TRL 1.20.0 runs `GRPOTrainer.train()` with its own sampler, generation, loss and optimizer. Both arms checkpoint after updates 8 and 16. The wall clock covers both SSH launches, startup, training, checkpoints, adapter export and shutdown. Grading happens afterward.

| Seed | HemaTrain | TRL | Generated tokens HT / TRL | Exact HT / TRL out of 160 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 20.06 s | 81.55 s | 258 / 258 | 151 / 149 |
| 43 | 16.98 s | 83.90 s | 257 / 260 | 152 / 148 |
| 44 | 15.89 s | 77.85 s | 256 / 260 | 150 / 150 |
| 45 | 17.37 s | 78.39 s | 260 / 258 | 145 / 149 |
| 46 | 17.49 s | 80.76 s | 260 / 260 | 149 / 150 |
| 47 | 16.24 s | 78.96 s | 257 / 262 | 148 / 147 |

All twelve final adapters passed the preselected minimum of 144/160. Median job times were **17.18 s and 79.86 s**. The median within-pair time ratio was **4.74×** (4.07–4.94×). HemaTrain sampled 1,548 valid action tokens and TRL sampled 1,558. The 768 completions per arm were extremely short. These numbers say little about long reasoning traces, GPU generation, vLLM or a different serving backend.

This is a comparison at a fixed prompt and update budget. The [two implementations normalize rewards differently](../docs/research.md#comparing-grpo-learners) and their policies sample different actions. Their saved files also differ. The starting adapter scored 149/160. Reusing it six times would give 894 correct answers, compared with 895 after HemaTrain and 893 after TRL. That leaves little evidence of improvement on these questions. The [shared-sampler test](results/rc2/policy.json) isolates numerical agreement and excludes TRL’s generator and trainer loop.

### Additional test of policy learning

We committed this protocol and original results at `10748ea36ea64e8f77743cc331744eff10e82747`. The three-epoch SFT adapter already answered 149 of the 160 official test queries correctly. The comparison on that test set motivates this additional experiment. We fixed the protocol below on 28 December before grading any of the reserved examples or training the one-epoch policy. We keep the original runs and their threshold.

1. Train an additional starting adapter from the same base and seed 42. Stop after **one complete supervised epoch** (48 updates on 192 examples). Check its first 48 losses against the three-epoch run. No selection among intermediate checkpoints.
2. Run exactly the same two GRPO loops from the new adapter. Keep all seeds 42–47, order, prompt batches, rewards, learning rates, sampling settings, eight rollout batches and 16 updates. The original 144/160 final quality floor still gates timing comparisons on the official test. The additional experiment's purpose is to measure learning.
3. Reserve **all 347** remaining normalized BANKING77 training examples from these four classes. They are outside the 192 supervised examples, the 32 policy prompts and the 160 official test cases. In A–D order their counts are 97, 83, 56 and 111. Preserve source order within class. The JSONL digest after prompt formatting is `94132397ae7b1cd3b9e92c7762230cd4ff605afd9f7e9bcf9acc2ddcea2eb4eb`. This is a local holdout drawn from the upstream training partition. We cannot exclude exposure during pretraining.
4. After all policy runs, grade both starting adapters and all 24 final adapters on that holdout. Use the stock greedy code-and-EOS check and mean target negative log likelihood (NLL) for the two target tokens. Report fixes and regressions relative to the appropriate starting adapter. Count each question once per seed. Show class-balanced accuracy by averaging the exact-answer fractions across the four classes.
5. For each trainer and starting point, call the direction consistent only if **at least five of six seeds** improve class-balanced accuracy, the mean class-balanced accuracy increases, and mean NLL decreases. This is a descriptive check. The seeds share questions and a starting model, so the repeated scores do not enlarge the sample of distinct questions. Report failures and every seed. No changes to the training recipe after looking at these grades.

### Results on reserved questions

The one-epoch adapter reproduced the first 48 losses exactly. It scored 63/160 on the official test. The [additional policy runs](results/rc2/vm-online-48.json) finished with 432/960 correct for HemaTrain and 509/960 for TRL across the six seeds. Every final score fell below the original 144/160 floor. There is **no qualifying speed comparison** for this starting point.

On the [347 reserved examples](results/rc2/vm-holdout.json), both trainers met our consistency rule from the weaker start. TRL made a larger gain. The mean difference between trainers was 10.19 percentage points. From the three-epoch adapter both trainers gained on average, but only four seeds improved for each. Neither met the five-seed rule from that start.

| SFT updates | Policy | Class-balanced exact | Mean change | Seeds improved | Mean NLL | Consistent by our rule |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 48 | Starting adapter | 32.01% | — | — | 0.6283 | — |
| 48 | HemaTrain | 41.31% | +9.30 points | 5 / 6 | 0.5979 | Yes |
| 48 | TRL | 51.50% | +19.49 points | 6 / 6 | 0.5810 | Yes |
| 144 | Starting adapter | 93.50% | — | — | 0.1106 | — |
| 144 | HemaTrain | 94.30% | +0.80 points | 4 / 6 | 0.0857 | No |
| 144 | TRL | 93.98% | +0.47 points | 4 / 6 | 0.0824 | No |

The early and mature starting adapters got 106 and 322 of 347 answers right. The table below counts exact answers without weighting. The balanced scores average each class's percentage, giving a class of 56 cases as much influence as one of 111. Fixed and lost count changes in exact answers versus that starting adapter.

| SFT | Seed | HT exact | HT fixed / lost | HT balanced | HT NLL | TRL exact | TRL fixed / lost | TRL balanced | TRL NLL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 42 | 105 | 17 / 18 | 30.37% | 0.6077 | 173 | 126 / 59 | 51.13% | 0.5720 |
| 48 | 43 | 148 | 52 / 10 | 48.94% | 0.5886 | 219 | 162 / 49 | 62.37% | 0.5504 |
| 48 | 44 | 131 | 48 / 23 | 42.57% | 0.5930 | 170 | 106 / 42 | 53.19% | 0.5757 |
| 48 | 45 | 124 | 31 / 13 | 38.77% | 0.6010 | 181 | 85 / 10 | 55.00% | 0.5651 |
| 48 | 46 | 149 | 55 / 12 | 48.29% | 0.5988 | 142 | 53 / 17 | 47.93% | 0.6078 |
| 48 | 47 | 122 | 21 / 5 | 38.92% | 0.5985 | 137 | 73 / 42 | 39.37% | 0.6152 |
| 144 | 42 | 332 | 13 / 3 | 95.60% | 0.0717 | 330 | 17 / 9 | 94.79% | 0.0780 |
| 144 | 43 | 333 | 16 / 5 | 95.72% | 0.0701 | 326 | 10 / 6 | 94.16% | 0.0940 |
| 144 | 44 | 329 | 15 / 8 | 94.36% | 0.0764 | 330 | 14 / 6 | 94.37% | 0.0786 |
| 144 | 45 | 314 | 1 / 9 | 91.67% | 0.1306 | 324 | 6 / 4 | 93.45% | 0.0890 |
| 144 | 46 | 331 | 12 / 3 | 95.08% | 0.0753 | 325 | 11 / 8 | 93.79% | 0.0763 |
| 144 | 47 | 324 | 7 / 5 | 93.38% | 0.0901 | 328 | 17 / 11 | 93.32% | 0.0786 |

Both trainers achieved 1,963 exact answers over the six repetitions from the stronger starting point. They made different mistakes. For example, HemaTrain corrected one answer and lost nine at seed 45. TRL corrected six and lost four. The [evaluator](holdout.py) checked every export against the recorded weights and the expected PEFT configuration. For TRL, it also independently reproduced all twelve original 160-query grades before accepting the reserved results.

The experiment changes the starting point only. It cannot attribute the difference between trainers to one cause. Each trainer draws its own samples and uses its own reward normalization. The practical conclusion is to evaluate the starting policy before deciding whether these eight batches of GRPO are worthwhile. On this task, the extra two supervised epochs made a larger difference.

### Did sharing cause the early quality gap?

After observing the difference from the one-epoch start, we [replayed all six HemaTrain jobs without sharing](results/rc2/vm-ordinary.json). We kept the same starting tensors, prompt schedule, seed in each pair, hyperparameters, two worker identities and 16 updates. This diagnostic carries no timing claim. We scored only the 160 official questions per seed.

Switching off sharing changed **zero of 960** answer grades. All 48 batch reward means and generated token counts matched. The maximum absolute loss difference was 0.00000564. The two HemaTrain paths can differ numerically, but sharing did not account for the quality gap in these runs. Batch summaries alone cannot establish identical individual actions.

### Do the losses agree on the same samples?

We returned to the [Mac policy comparison](#grpo-with-the-trl-learner) with the one-epoch Linux adapter. Both arms now used the same sampling routine and reward normalization. We retained the original loss requirement, an absolute difference of at most 0.00001 or a relative difference of at most 0.0001. Both comparisons stopped on batch 16, rank 1. **No timing qualified.**

| Scoring method | Different rollout hashes / 32 | Failed losses / 64 | Largest loss gap |
| --- | ---: | ---: | ---: |
| [Shared histories](results/rc2/policy-early-rejected.json) | 0 | 2 | 0.00001296 |
| [Ordinary rows](results/rc2/policy-early-probe-rejected.json) | 0 | 2 | 0.00001597 |

Each hash covers token IDs, attention and completion masks, rewards and advantages. Both learners sampled the same actions on all 32 rank batches. The old and reference log probabilities stayed within 0.0002 and the relative adapter L2 error stayed below 0.001. The two losses that failed belong to the two optimizer updates on the last rank batch.

The [untimed probe](policy_steps.py) checks two possible sources of the difference. First it passes TRL’s actual current scores and rollout to HemaTrain’s objective. The losses and their gradients with respect to the current log probabilities matched exactly on all 64 rank updates. Next it holds TRL’s weights, reference scores, actions and advantages fixed and scores the same histories with a standard model forward and log-softmax. The largest current log-probability difference was 0.00009105. The largest resulting loss gap was 0.00000786. Changing the scoring path alone introduced measurable drift but did not cross the loss threshold on this control. The learners also update separate adapters. The probe cannot divide the remaining difference among all earlier updates, or prove equality of parameter gradients.

[Reproduction instructions](../docs/vm-lab.md#check-the-same-actions-and-loss-formula) include the adapter transfer and separate commands. The shared result used the harness at `a04095d06f9e05d97aa948ccf87bc2bcdb1c113d`. The ordinary run includes the probe. Both use the final worker.

### Can faster jobs offset the weaker policy’s accuracy gap?

We saw that TRL improved the one-epoch policy more with 16 updates. We fixed this separate test on 28 December before running either learner on the new seeds. It compares the results available at two fixed stopping points. It does not estimate the first instant either trainer reaches a target.

- Use the exact one-epoch parent from the Linux guests. Run two fresh CPU workers on one Mac with Gloo and one thread per rank. Use seeds **48 to 55**. Keep all 32 policy prompts, rewards, hyperparameters and 128 completions per epoch. Both trainers see the same seeded permutation in each epoch. Keep their own samplers and reward normalization.
- For each seed, run both trainers independently for **one and four policy epochs**. That gives 8 or 32 prompt batches, 16 or 64 updates and 2 or 8 optimizer checkpoints. Each job starts from the same parent. Include process startup, checkpointing, export and shutdown. Grade the reopened exports separately after timing. Record every arm and every seed. Do not substitute faster trials.
- Balance launch order. Label the arms A (HemaTrain, one epoch), B (TRL, one), C (HemaTrain, four) and D (TRL, four). Use ABDC, BCAD, CDBA and DACB in order, twice. Each arm takes every position twice, and every ordered pair of neighbors occurs twice.
- The primary question is whether C can match or exceed B on the 160 official exact grades **and** the four-class mean exact accuracy on the 347 reserved examples, while finishing sooner. Require all three conditions in at least six of the eight seeds and on the corresponding medians. Record A and D too so both trainers have comparisons at equal prompt budgets. Record target losses even if the test fails.
- This is exploratory. We have already examined both evaluation sets. Only the seeds and the four-epoch horizon are new. Repeating the same 32 prompts increases their exposure and can worsen performance elsewhere. We will report elapsed times and grades, with no speed ratio. The original 144/160 qualification rule and its failed comparison stand.

We fixed the four arms and decision rule in `2ea26876be164576009d21d89e46683bec7f7b1e`. The following implementation checks precede the new seeds.

- During a setup run on seed 42, the full-sequence and prompt-only grades disagreed on reserved question 174 after 32 HemaTrain batches. In FP32 the two leading class logits were about 36.5316. Teacher forcing favored token 50 by 0.00001526. Greedy decoding favored token 49 by 0.00001144. The disagreement also occurred one row at a time. With double-precision model weights, both picked 49, the wrong answer. The setup run contributes no measurement.
- Grade **every** export, including the starting checkpoint, with the same double-precision model weights. The adapter and base still load from the same trained FP32 weights. Transformers may cast its generation scores internally, and target cross entropy still uses FP32 logits. Require exact agreement on the grade between the two methods on every case. Any disagreement stops the study. The prior studies retain their original FP32 evaluator.
- Use the same CPU process count, thread limits, one local rendezvous address and fresh storage. Both systems retain all scheduled checkpoints. HemaTrain launches via Blood. The controller starts the two TRL rank processes directly with the same Python executable. Timings cover the complete jobs including validation work inside each process. Export validation and grading by the controller are outside the clock.
- Record the time each TRL worker spends comparing initial replicas, checking the reference and saved checkpoints and preparing its result. Also count successes after subtracting both intervals from B, even when they overlap. This deliberately favors B as a sensitivity check. The primary comparison keeps the unadjusted elapsed time.

### Results at one and four passes

**The comparison missed the preset rule.** Four HemaTrain passes beat one TRL pass on both accuracy measures in seven of eight seeds. They finished sooner in four. Only seeds 49, 52 and 53 met all three requirements. In seed 55 HemaTrain finished sooner but answered 86 of 160 official questions correctly against TRL’s 90. Subtracting both TRL verification intervals left **3/8** successes and moved TRL’s median time to 28.61 seconds.

| Job | Seconds | Exact / 160 | Exact / 347 | Balanced on 347 | Target NLL on 160 | Target NLL on 347 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting adapter | — | 63 | 106 | 32.01% | 0.62415 | 0.62830 |
| A · HemaTrain, one pass | 13.08 | 71.5 | 136.5 | 42.82% | 0.58170 | 0.58921 |
| B · TRL, one pass | 29.14 | 81 | 155 | 46.49% | 0.58385 | 0.58602 |
| C · HemaTrain, four passes | 30.04 | 87.5 | 210.5 | 60.51% | 0.48778 | 0.45892 |
| D · TRL, four passes | 108.43 | 94.5 | 213.5 | 62.70% | 0.48410 | 0.45514 |

Each result is the median of eight jobs for that column. With eight observations the two middle counts can average to half an answer. The balanced score is the mean of the four class accuracies. Target NLL is the negative log likelihood of the target tokens, where lower is better.

At the same number of passes HemaTrain finished sooner in all 16 pairs. TRL had the higher median on both accuracy measures at both stopping points. None of these 32 jobs reached the earlier floor of 144/160. Elapsed times varied widely on this shared CPU. Four passes with HemaTrain took 22.41 to 45.44 seconds against 22.29 to 38.83 for one TRL pass. These measurements cannot establish which system reaches a given quality level first.

The two grading methods agreed on all 16,731 cases, including 507 for the parent. The original and double-precision parent grades matched on every question, with a target loss difference below 0.000001 on both splits. The [32 job records](results/rc2/budget.json) include every launch order, grade and per-rank TRL trace. See [how to rerun the study](#compare-two-training-budgets-from-the-same-early-adapter).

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
compare_pair sft-b8-zero deepspeed 4 4 20
compare_pair sft-trl-ce trl-shared 2 8 40
compare_pair sft-b8-trl trl 4 4 20
compare_pair sft-b8-trl-repeat trl 4 4 20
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
python -m benchmarks.policy_steps --model "$model" --adapter "$adapter" \
  --data "$out/stages-42/policy-data" --report "$out/policy.json"
```

The full workflow benchmark validates against the archived [three-seed scores](results/rc2/banking.json). All runs start a fresh two-worker training group for each stage. Independent evaluation loads the base model and exported weights with stock PEFT and Transformers. Both releases use the same evaluator within each pair. A batch of 16 sorts by length, pads on the left, scores only the two relevant output positions, and restores the original order. Both evaluation modes also run stock greedy generation on every query without its answer. The optional batching changes the order of floating-point operations. Per-query grades and adapter weight hashes must still match the original records exactly. Mean target NLL must match exactly for the scalar check and within 0.00001 for batched evaluation.

### Compare two training budgets from the same early adapter

Use the [verified step-48 export from the guest experiment](../docs/vm-lab.md#check-the-same-actions-and-loss-formula) and the local TRL environment. Stop other CPU workloads. Keep the same one-thread limits as above. Give [the controller](budget.py) a fresh output directory and a free local port.

```sh
python -m benchmarks.budget \
  --model models/SmolLM2-135M-Instruct --banking77 data/banking77 \
  --adapter runs/rc2-vm/early-adapter --out runs/rc2-budget --port 29341
```

Keep the entire directory. It includes the initial grades and hashes, launch specifications, checkpoints, exported adapters and one trace per job before and after evaluation. The controller writes `budget.json` only after validating the full set of seeds and checking that the benchmark code and environment stayed unchanged.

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
python -m benchmarks.fleet "$out/budget.json" --switch full_retention \
  --warmup 2 --steps 6 --repeats 6 --report "$out/full-vs-budget.json"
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

To run the within-step control, keep the original study directories, including the exports. Run the following from the same checkout with the same model and data.

```sh
for first in instruction query; do
  python -m benchmarks.format_steps --model "$qwen" --layout "$first" \
    --study "$out/qwen-$first" --report "$out/qwen-steps-$first.json" || exit 1
done
```

The model download needs network access. Training and grading use local files. A split mismatch, truncation, incompatible loss trace, incomplete adapter, inconsistent export hash within an arm or relative L2 error above 0.001 invalidates the result.

### Reproduce the Linux CPU memory and recovery checks

Use the seed-42 export from the study above. This procedure needs the Git history, a Linux build at `bin/hematrain`, Python 3.12, uv and the CPU dependencies from [the lab image](../tests/Dockerfile) installed in an otherwise clean Python interpreter. Start in the source checkout in Bash. Both virtual environments inherit the same fixed CPU libraries. Neither inherits a HemaTrain install. The two wheels carry the same version, so keep them in separate directories.

```sh
set -eo pipefail
out=$(realpath runs/rc2-study)
model=$(realpath models/SmolLM2-135M-Instruct)
tools="$PWD/tools"
launcher="$PWD/bin/hematrain"
test -x "$launcher"
work=$(mktemp -d)
mkdir "$work/old"
git archive a73ccd2d88988b60c3567d694d7998f3819e2ecb | tar -x -C "$work/old"
export SOURCE_DATE_EPOCH=1798329600
uv build --wheel --out-dir "$work/original" "$work/old"
uv build --wheel --out-dir "$work/contiguous" .
unset PYTHONPATH
cd "$work"
for arm in original contiguous; do
  python3.12 -m venv --system-site-packages "$work/$arm/env"
  export HEMATRAIN_PYTHON="$work/$arm/env/bin/python"
  "$HEMATRAIN_PYTHON" -m pip install --no-deps --no-index "$work/$arm/"*.whl
  "$HEMATRAIN_PYTHON" -m pip check
  "$HEMATRAIN_PYTHON" - "$out/stages-42" "$model" "$work/$arm" <<'PY'
import json, sys
from pathlib import Path

study, model, dest = map(Path, sys.argv[1:])
job = json.loads((study / "grpo_shared.json").read_bytes())
job["cluster"].update(workers=1, target_nodes=1, min_nodes=1, retries=0,
                      global_batch=2, micro_batch=2)
cfg = job["train"]
cfg.update(prefix_sharing=False, data=str(study / "policy-data"), model=str(model),
           adapter=str(study / "ddp/adapter-000000000144"), output=str(dest / "policy"),
           steps=9, checkpoint_every=9, async_checkpoint=False, benchmark_warmup=2)
(dest / "memory.json").write_text(json.dumps(job))
job["cluster"].update(workers=2, global_batch=4, retries=1)
cfg.update(steps=12, checkpoint_every=4, async_checkpoint=True, benchmark_warmup=0)
(dest / "replay.json").write_text(json.dumps(job))
PY
  "$launcher" run "$work/$arm/memory.json" | tee "$work/$arm/events.jsonl"
done
```

Compare `done.peak_rss_bytes` and check the loss traces and action hashes. To try the allocator control, rerun the original wheel with `MALLOC_MMAP_THRESHOLD_=131072` in a fresh output directory. Use the final wheel for the separate failure test. The script kills one of its own two worker processes and checks recovered state against a clean run.

```sh
export HEMATRAIN_PYTHON="$work/contiguous/env/bin/python"
"$HEMATRAIN_PYTHON" "$tools/recovery.py" --launcher "$launcher" \
  --job "$work/contiguous/replay.json" --strategy ddp --async-checkpoint \
  --report "$work/replay-result.json"
```

### Compare over the network

For the Linux tests, set up [the disposable SSH lab](../docs/release.md#isolated-linux-network-lab) and its `network_trial` shell function. Both peers need enough memory for the pretrained model. The datasets, model files, credentials and training outputs remain inside the lab for each invocation. The controller copies only the required public inputs into the test volume. Only the result JSON and terminal logs leave the lab.

```sh
network_trial --compare-only --compare 6 --compare-with prefix --model "$model" \
  --banking77 "$data" --report "$out/linux-prefix.json"
network_trial --compare-only --compare 3 --compare-with fp16 --model "$model" \
  --banking77 "$data" --limited-image hematrain-limited:local --report "$out/linux-precision.json"
network_trial --compare-only --compare 3 --compare-with fp16-prefix --model "$model" \
  --banking77 "$data" --limited-image hematrain-limited:local --report "$out/linux-fp16-prefix.json"
for codec in int12 int8; do
  network_trial --compare-only --compare 3 --compare-with "$codec" --model "$model" \
    --limited-image hematrain-limited:local --report "$out/linux-$codec.json"
done
```

Use the [paired launcher](../docs/optimization.md#run-a-paired-measurement) to measure the actual workload on provisioned hosts. Keep a held-out quality check separate from the timing run. RC2 timing jobs have unique output paths, no retries, two synchronization points around the timed steps and one extra step to keep the final save outside the measurement. The runner fails closed if the measured build, counts, data or loss checks disagree.

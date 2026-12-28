# HemaTrain measurements

**RC2** · [Performance and accuracy](rc2.md) · [Raw evidence](results/rc2/) · [Qualification on a provisioned fleet](../docs/optimization.md)

In the [two Linux guests](rc2.md#two-linux-guests) on one Mac, warm LoRA training ran **1.36× as fast as PyTorch DDP at batch four and 1.72× at batch eight**. From a strong adapter, [complete GRPO jobs](rc2.md#complete-online-grpo-runs) ran 4.74× as fast as TRL at the median for very short answers. From an earlier checkpoint, TRL made larger accuracy gains and neither trainer passed the score floor. See [the learning check on 347 reserved examples](rc2.md#results-on-reserved-questions). These CPU results cannot rank GPU systems.

We ran [32 more GRPO jobs](rc2.md#results-at-one-and-four-passes) from the earlier checkpoint on the Mac. At the same number of passes, HemaTrain finished sooner in all 16 pairs, and TRL had higher median accuracy at each budget. With four passes against TRL’s one, HemaTrain matched or exceeded both accuracy scores and finished sooner in **3/8** seeds. The rule required at least six.

## Reproduce RC2

The [RC2 instructions](rc2.md#reproduce-rc2) cover paired timing, teacher-forced gradients, accuracy and network experiments. Download and verify the pinned files using the [original staging commands](#reproduction). The [one-command DDP comparison](../docs/optimization.md#from-one-controller) runs the same public experiment on two Linux machines you control.

## RC1 archive

The numbered sections below describe the original release candidate. Use the RC1 source at commit `cf627ed3042e6bbb0ff5f57825c5577907aa8b99` to reproduce those specific results.

Open the [interactive report](../docs/evidence.html) locally to change the link, model, trial, training horizon and seed. It uses no network services. Each section links to its measurements. All experiments ran on **one Apple M4 computer** with a non-dedicated CPU. Network timings use Linux ARM64 containers. No physical multi-host, GPU or RDMA timing is implied.

## 1. Train through failure

The strongest failure test used two separate Ubuntu guests, an external controller, private SSH and NFSv4.2. The first placement trained a 24-step LoRA adapter and a second job used it for DiLoCo GRPO. Before each job, `qualify` executed both 2-rank and 1-rank layouts without saving the update. An earlier shared VirtioFS mount exposed the same files but independent client locks. HemaTrain rejected it before training.

We forced the entire first guest off at reported step 6. Its last observed durable checkpoint was step 4. The other guest restored step 4 and reported ready **93.36 seconds** after the stop request. The NFS server on the surviving guest had a 90-second lease. The reader verified the linked PEFT export after reopening step 32. Sixteen committed windows contained 1,024 completions, excluding any discarded work. Each had a nonzero gradient. The new one-rank layout used four accumulation rounds in place of two. The optimizer restored outer momentum and reset the replica-local moments. This is a recovery test with a changed trajectory. [Raw events](results/linux-vm.json) · [Procedure and limitations](../docs/vm-lab.md)

### SSH container tests

| Injected fault | Ranks | Observed → restored step | Next ready | GRPO windows with nonzero gradients |
| --- | ---: | ---: | ---: | ---: |
| [FSDP2 SFT, shrink](results/linux-wheel.json) | 2 → 1 | 5 → 4 | 3.64 s | 12/12 |
| [HSDP SFT, spare](results/linux-hsdp.json) | 4 → 4 | 4 → 4 | 7.40 s | 12/12 |
| [DiLoCo GRPO, spare](results/linux-diloco.json) | 4 → 4 | 6 → 4 | 6.04 s | 6/6 |

The controller killed one entire worker container after observing a durable checkpoint. All peers used OpenSSH, separate interfaces and a shared local volume. Recovery time is measured to the next `ready` event. The four-rank jobs retained two hosts with two ranks each using a spare. These are individual fault injections. The 2→1 FSDP job had to restore to fewer ranks. GRPO used the adapter produced by each SFT job.

We also [killed the controller container](results/linux-controller.json) at DDP SFT step 6. By 0.36 s both live peers had no remaining training processes and could take the writer lock. The lab explicitly restarted the controller and relaunched the job. It restored step 4 at 3.99 s after the kill request, finished SFT at step 24 and used the adapter for all 12 GRPO updates. This test closed the SSH connections. It does not represent a silent partition or automatic controller failover.

### Same-layout process replay

| Strategy | Mode | Ranks | Async save | Next ready |
| --- | --- | ---: | --- | ---: |
| [DDP](results/replay-ddp.json) | SFT | 2 | No | 5.58 s |
| [DDP FP16](results/replay-fp16.json) | SFT | 2 | Yes | 6.30 s |
| [FSDP2](results/replay-fsdp.json) | SFT | 2 | Yes | 6.09 s |
| [HSDP](results/replay-hsdp.json) | SFT | 4 | Yes | 7.02 s |
| [DiLoCo](results/replay-diloco.json) | SFT | 2 | No | 4.30 s |
| [DDP](results/replay-grpo.json) | GRPO | 2 | No | 3.89 s |
| [DDP FP16](results/replay-fp16-grpo.json) | GRPO | 2 | Yes | 3.67 s |
| [DiLoCo](results/replay-diloco-grpo.json) | GRPO | 2 | Yes | 3.48 s |

Each test kills a worker and compares the final run against an uninterrupted one. The equality check covers **adapter tensors, AdamW and any outer optimizer state, random state, data cursor, exported adapter tensors and loss trace**. The fixtures run 12 steps on CPU, with the last durable checkpoint at step 4 before injection. Same-layout equivalence on this workload is a stronger check than restoring a step number. It gives no guarantee of bitwise replay for different GPU kernels, changed layouts or nondeterministic models.

## 2. LoRA quality and GRPO

The [pinned SmolLM2-135M-Instruct snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) uses a Llama backbone. We trained 460,800 LoRA parameters on two CPU ranks. Each seed used the same 64 synthetic supervised examples (32 distinct cases and polite variants), 16 separate policy prompts and 24 held-out cases balanced over four support queues. No label legend appears in the prompt. The report contains [all per-example outcomes and losses](results/pretrained.json). Cases are hand-written, small and related by subject. These are task-specific checks of learning and adapter portability.

The table counts **exact greedy queue code followed by EOS, out of 24**. Base scored zero for this output format. The evaluation reloads each adapter with stock Transformers and PEFT outside the training loader. It also measures mean teacher-forced negative log likelihood on the correct code and EOS. The two GRPO columns both begin at the DDP SFT adapter for that row.

| SFT steps | Seed | DDP SFT | DiLoCo SFT | DDP GRPO | DiLoCo GRPO |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 42 | 11 | 5 | 9 | 8 |
| 48 | 43 | 5 | 7 | 6 | 6 |
| 48 | 44 | 7 | 6 | 11 | 7 |
| 144 | 42 | 14 | 6 | 17 | 18 |
| 144 | 43 | 18 | 11 | 20 | 20 |
| 144 | 44 | 15 | 5 | 17 | 14 |

**Read the tradeoff.** With 144 supervised updates, DiLoCo SFT trailed DDP in all three runs. DDP GRPO improved on DDP SFT for all three seeds at that horizon. DiLoCo GRPO beat, tied and lost to DDP GRPO once each. With only 48 supervised updates, GRPO sometimes hurt. We added the longer horizon after observing the initial shorter run. These are exploratory measurements on the same evaluation cases. They cannot establish general model quality or a universal winner.

SFT used rank 8, alpha 16 on `q_proj` and `v_proj`, AdamW, constant learning rate 0.0005, global batch 4, microbatch 2, maximum length 96, and 3 or 9 epochs. DiLoCo synchronized every four steps with outer learning rate 0.7 and momentum 0.9. Both policy variants used eight prompt batches, four generations per prompt, two policy updates per batch, maximum four new tokens, temperature 1.25, learning rate 0.00005 and KL weight 0.02 relative to the supervised adapter. The local policy variant synchronized every two prompt batches. The quality runs predate the redundant startup broadcast removal. Do not use their incidental timings to compare throughput.

### Interval and outer learning rate

We saw the four-step DiLoCo results before adding the other intervals. Figure 6 in [Scaling Laws for DiLoCo](https://papers.nips.cc/paper_files/paper/2025/file/99acb4c087266e80b547aed79247266b-Paper-Conference.pdf) motivated a second set of lower outer rates, chosen before running the interval sweep. The study concerns pretraining. We tested a specific hypothesis about short windows on LoRA and left the inner learning rate fixed. All runs below use 144 updates, 576 supervised examples and 1,152 targets. Syncs count cross-replica gradient or adapter synchronizations. Startup, progress, checkpointing and control traffic are additional.

| SFT strategy | Outer rate | Syncs | Seed 42 | Seed 43 | Seed 44 | Median / 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [DDP](results/pretrained.json) | — | 144 | 14 | 18 | 15 | 15 |
| [DDP FP16](results/compression.json) | — | 144 | 14 | 18 | 15 | 15 |
| [DiLoCo · 2](results/windows.json) | 0.7 | 72 | 14 | 6 | 9 | 9 |
| [DiLoCo · 2](results/rates.json) | 0.1 | 72 | 11 | 15 | 9 | 11 |
| [DiLoCo · 4](results/pretrained.json) | 0.7 | 36 | 6 | 11 | 5 | 6 |
| [DiLoCo · 4](results/rates.json) | 0.2 | 36 | 8 | 10 | 11 | 10 |
| [DiLoCo · 8](results/windows.json) | 0.7 | 18 | 9 | 10 | 9 | 9 |
| [DiLoCo · 8](results/rates.json) | 0.3 | 18 | 10 | 14 | 9 | 10 |

Reducing the outer rate improved five of nine paired exact scores, tied two and reduced two. It lifted the median at every interval. Even the highest DiLoCo median, 11 of 24, remained below the DDP median of 15. A wide interval cuts synchronization count but does not directly specify bytes or time. We measured those separately below.

On this workload the DDP FP16 variant reproduced all 72 per-seed outcome flags from uncompressed DDP. The largest difference in mean held-out loss was 0.000186. This observation covers fewer than a hundred decisions on 24 distinct examples. It does not guarantee that rounding is harmless on another workload.

### Four intents from BANKING77

To check whether the synthetic results transfer, we chose a second task before running these models. [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) is a public dataset from PolyAI, licensed under [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE). See Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/), 2020. **This is a four-way subset. It cannot be compared with published 77-class accuracy.** The original data and trained adapters are excluded from the release.

The [splitter](banking.py) uses the first four classes in the upstream `categories.json` order. They map to A through D in order of card arrival, card linking, exchange rate and an incorrect exchange rate on a card payment. We collapse whitespace, check for duplicates ignoring case across the selected rows, and order each class's training queries by SHA-256 of UTF-8 text. The first 48 queries per class train SFT. The next eight supply separate policy prompts. All 40 official test queries in each class remain in upstream order. No prompt describes the mapping.

The same [evaluation code](pretrained.py) scores the correct one-token answer and EOS for each model. For this study it also generates greedily from the prompt alone with stock Transformers and the exported PEFT adapters. Any disagreement with the teacher-forced correctness flags fails the run. The [results](results/banking.json) include hashes for each split, the settings and export hashes for each job, and all 160 outcomes per model. A zero denotes the wrong code, one the right code without EOS, and two an exact answer.

Each SFT job trains for 144 updates on 192 examples, three epochs. DiLoCo has a four-step window. Both GRPO jobs start from the identical uncompressed DDP adapter for that seed, verified by its file digest. They take eight prompt batches, one pass over 32 prompts, and sample four completions per prompt. Other settings match the synthetic workload. This experiment compares fixed sample budgets. It uses neither early stopping nor test-based checkpoint selection. Repeated seeds share the same test cases and do not provide independent datasets.

| Training | Seed 42 | Seed 43 | Seed 44 | Median exact / 160 | Median target loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base model | 0 | 0 | 0 | 0 | 11.4874 |
| DDP SFT | 146 | 147 | 143 | 146 | 0.1406 |
| DDP SFT, FP16 exchange | 146 | 147 | 143 | 146 | 0.1409 |
| DiLoCo SFT, outer rate 0.7 | 103 | 84 | 55 | 84 | 0.5792 |
| DiLoCo SFT, outer rate 0.2 | 114 | 104 | 112 | 112 | 0.3847 |
| DDP SFT → DDP GRPO | 148 | 150 | 146 | 148 | 0.1244 |
| DDP SFT → DiLoCo GRPO | 148 | 150 | 144 | 148 | 0.1297 |

The unadapted model produced one correct code without EOS and zero exact answers. DDP SFT with FP16 exchange matched all 480 full-precision outcome flags across the three seeds. Reducing the DiLoCo SFT outer rate improved all three runs, but the median still lagged DDP by 34 answers. At 0.7, seed 44 missed every card-linking query. Check per-class results before trading quality for lower traffic.

Eight DDP GRPO batches gained two, three and three exact answers. The changes included both corrections and regressions. On seed 42, six failed cases became correct and four correct cases became failures. On seed 44 the mean target loss rose from 0.1189 to 0.1244 despite the exact-score gain. For seeds 42, 43 and 44, respectively, 10, 11 and 7 of 32 groups had reward variation in each policy variant. Identical median counts can mask different per-query outcomes. The 160 cases and three seeds are too few to make a general claim about either RL strategy.

## 3. Cross-host traffic and wall time

| Model and link | Strategy | TX (MB) | Training (s) | Of which saves (s) | Whole job (s) | Held-out loss | Exact / 24 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [135M · 5 Mbit/s](results/smollm2-limited.json) | DDP | 185.10 | 288.35 | 0.78 | 302.32 | 0.681 | 11 |
| [135M · 5 Mbit/s](results/smollm2-limited.json) | DiLoCo | 57.87 | 231.17 | 19.67 | 250.53 | 0.805 | 5 |
| [135M · unshaped](results/smollm2-direct.json) | DDP | 177.68 | 63.02 | 0.23 | 77.26 | 0.681 | 11 |
| [135M · unshaped](results/smollm2-direct.json) | DiLoCo | 55.54 | 84.65 | 0.32 | 96.87 | 0.805 | 5 |
| [Tiny · 5 Mbit/s](results/linux-limited.json) | DDP | 8.17 | 15.80 | 0.33 | 20.22 | 2.073 | — |
| [Tiny · 5 Mbit/s](results/linux-limited.json) | DiLoCo | 2.60 | 5.43 | 1.27 | 10.21 | 2.266 | — |
| [Tiny · unshaped](results/linux-direct.json) | DDP | 7.85 | 0.74 | 0.04 | 7.09 | 2.073 | — |
| [Tiny · unshaped](results/linux-direct.json) | DiLoCo | 2.50 | 0.49 | 0.03 | 5.72 | 2.266 | — |

On the 135M workload, DiLoCo sent **68.7% fewer bytes** on both links. At 5 Mbit/s it took less wall time in each pair despite spending about 20 seconds on its three saves. On the unshaped network DDP finished sooner in every pair. The smallest gap there was under a second. DDP also answered more held-out questions in every pair. Repeating one seed tests timing variation and repeatability. It does not give three independent quality observations.

These are medians of three paired trials per condition, alternating which system runs first. Check the per-trial JSON. Every job executed 48 optimizer batches, 192 samples, global batch four, two Linux peers with one rank each, seed 42, checkpoint interval 16, and a final export. DDP synchronized 48 times. DiLoCo took four local batches per outer update and synchronized 12 times. The two algorithms optimize differently. Compare validation loss before treating traffic reduction as useful progress.

- The **135M workload** used the supervised settings in section 2, 384 target tokens and 24 held-out tickets. The shared Docker volume contained only the six verified public snapshot files, synthetic data and experiment outputs.
- The **tiny workload** used a randomly initialized Llama on [two-digit copy prompts](../examples/compare/train.jsonl), 576 target tokens, microbatch one, rank 32, alpha 64 on `q_proj`, `v_proj` and `lm_head`, and learning rate 0.002. Held-out loss averages 24 target tokens from eight unseen copy prompts. It cannot be compared numerically to the ticket loss.
- The restricted condition used Linux `netem` at **5 Mbit/s with 20 ms added on egress at each peer**. This does not mean a 20 ms round trip. A shared Docker bridge is a controlled experiment and has no independent physical network.
- TX sums the two interfaces' transmitted bytes including SSH, rendezvous, collective protocols and control traffic. Receive bytes are recorded separately. The shared volume traffic does not cross these interfaces. Do not count TX and RX twice or equate an FP32 delta size with wire traffic.
- Training time uses the trainer's reported active interval. Job time covers the launch, model load, training, final export and shutdown. Evaluation occurs afterward. Numbers can move considerably with background load, especially for the tiny model.
- The first constrained 135M trials overlapped an emulated x64 image build in the same development VM. The 135M unshaped DDP job times varied from 51 to 88 seconds. Compare pairs within a workload. Do not subtract times across experiments to estimate pure network delay.
- [Earlier measurements](results/development/) are retained for context. Before the DDP startup change, shaped tiny jobs had medians of 8.62 MB sent with DDP and 2.59 MB with DiLoCo. In two separate unshaped sets the training-time winner reversed. This is why we report whole-job time, validation and traffic together.

### Compressed gradients on the 5 Mbit/s link

The DiLoCo quality gap motivated a separate, paired test with full-precision DDP versus DDP exchanging FP16 gradients. Both ran 48 synchronized updates. The batch, rank-8 LoRA, 135M model, target positions, optimizer settings and three saves stayed fixed. We measured a fresh full-precision baseline alongside the compressed jobs.

| Model and link | Strategy | TX (MB) | Training (s) | Of which saves (s) | Whole job (s) | Held-out loss | Exact / 24 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [135M · 5 Mbit/s](results/smollm2-fp16.json) | DDP | 185.35 | 204.33 | 0.48 | 213.50 | 0.681 | 11 |
| [135M · 5 Mbit/s](results/smollm2-fp16.json) | DDP FP16 | 92.93 | 122.68 | 0.44 | 131.70 | 0.681 | 11 |

In this test, FP16 reduced transmitted bytes by **49.9%** and median job time by **38.3%**. The compressed job finished sooner in all three pairs. Both paths scored 11 of 24 in each pair. The mean held-out losses were 0.680959 for FP32 and 0.680955 for FP16. These timings are specific to this CPU and a deliberately slow link. The full-precision median changed from 302 to 214 seconds between the two studies, so the absolute times do not support a direct comparison between compressed DDP and DiLoCo. Check [the overflow and rounding behavior](../docs/operations.md#if-the-link-limits-ddp) before enabling compression.

## 4. Same-host training comparisons

### Full 48-update runs

We ran two independent experiments with 135M SmolLM2. Each compared HemaTrain with another implementation on the **same two CPU ranks** and alternated the order for six pairs. The 64 training cases repeat for three epochs. The first eight updates warm up the process. The next 40 process 160 examples with 320 target tokens. Every comparison checks all 48 losses, including warmup. These runs use identical initial tensors, FP32, batch order, collation, target-only vocabulary projection, learning rate, AdamW settings and global gradient clipping. The native training loop emits its usual metrics.

| Paired reference | HemaTrain targets/s | Reference targets/s | HemaTrain peak RSS | Reference peak RSS | Max loss gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PyTorch DDP](results/cpu-torch.json) | 21.81 | 16.74 | 1,153 MiB | 1,320 MiB | 0 |
| [DeepSpeed ZeRO-2](results/cpu-zero.json) | 23.60 | 23.30 | 1,153 MiB | 1,152 MiB | 8.64 × 10⁻⁶ |

The [reference code](torch_baseline.py) uses the same model and data loaders as the native job. Plain PyTorch owns its DDP forward, loss, backward, clipping, AdamW update and measurement loop independently. The DeepSpeed variant passes that same model and optimizer to [DeepSpeed 0.20.4](https://pypi.org/project/deepspeed/0.20.4/). Its engine owns backward, gradient partitioning, clipping and updates. We required ZeRO stage 2, two partitions, 48 updates and zero skipped steps on **both** ranks. A 1,048,576-element bucket fits the 460,800 trainable LoRA gradients. CPU communication overlap is off and the frozen model stays replicated. This uses the Gloo CPU path on Apple Silicon, outside the Intel CPU setup described in the [accelerator guide](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/accelerator-setup-guide.md). It says nothing about optimized CUDA or MPS performance.

HemaTrain finished the measured updates faster in four of six pairs against each reference. The DeepSpeed difference falls well within the trial variation. The PyTorch ranges overlap substantially. Plain PyTorch used its usual initial parameter broadcast, which can affect peak memory. Startup is outside both timing windows. Each native job takes one extra update to keep the final checkpoint out of the timed region. RSS includes the full run. This machine was not dedicated. Compare only the two columns in a single row. We reran the HemaTrain side for each reference.

### TRL SFTTrainer

[HemaTrain](compare.py) and the [TRL harness](trl_baseline.py) use PyTorch 2.16.0, Transformers 5.27.1, PEFT 0.22.0 and TRL 1.20.0. Both use the same stream, tokenizer, local batch shapes, order, masks, optimizer and precision. The harness adapts the TRL data loader to avoid a second sampler and provides the accumulated global count of valid labels. TRL runs its own [SFTTrainer forward](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/sft_trainer.py), [fused loss](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/utils.py), backward and optimizer scheduling. For two workers it verifies an actual PyTorch DistributedDataParallel wrapper. The HemaTrain side invokes the native CLI, including its telemetry.

| Workload | HemaTrain targets/s | TRL targets/s | HemaTrain peak RSS | TRL peak RSS |
| --- | ---: | ---: | ---: | ---: |
| [135M, two ranks, 6 pairs](results/cpu-ddp.json) | 38.75 | 27.61 | 1,152 MiB | 1,936 MiB |
| [Tiny, one rank, 5 pairs](results/cpu.json) | 21,152 | 7,124 | 364 MiB | 448 MiB |

Medians across trials on one M4, CPU FP32, one thread per worker. The two-rank benchmark used eight warmup and eight measured updates (64 target tokens in the timed half of epoch one). Only two target tokens per example count, regardless of prompt length. Across pairs it ranged from 20.5 to 44.4 targets/s for HemaTrain and 20.9 to 32.1 for TRL. HemaTrain was faster in five of six trials. Timing order alternates. The one-rank workload used 1,024 fixed-length digit-copy records, global batch eight, microbatch four, 12 warmup and 100 measured updates (26,400 targets), learning rate 0.001. Both workloads use rank 8 LoRA on query and value projections.

Elapsed time excludes initialization, checkpointing and export. The native job performs one extra step after timing to move the final save outside the window. Peak RSS is the largest worker's process high-water mark over the whole run, including startup and the native final save. It excludes the other rank and controller. The machine was also doing other work. An [earlier tiny run](results/development/cpu.json) measured 34,723 vs 27,406 targets/s. This much variation makes extrapolating speedups unreliable.

### A comparison we rejected

The first longer 135M run used eight warmup and 40 measured updates. The harness requires equal tokens, samples, batch size and update counts and compares **each measured loss** with relative tolerance 0.0001 and absolute tolerance 0.00001. Steps 29, 32, 35, 44, 47 and 48 missed that threshold. The maximum gap was 0.000207. [The rejected trace](results/cpu-ddp-rejected.json) contains no speed result. We then chose the shorter first-epoch window above, keeping both tolerances unchanged.

To isolate the difference, [a single-process experiment](objectives.py) fed the same two microbatches per update to HemaTrain’s selected-target cross entropy and TRL’s fused head. It reproduced **both distributed loss traces exactly** for all 40 measured updates. At the same weights across the 48 updates the maximum loss gap was 0.0000562 and maximum relative gradient L2 difference was 0.000969. Small numerical differences at the head accumulated under independent optimizers. This experiment separates those differences from networking. It does not make the longer timing comparison pass. [Full objective audit](results/objectives.json)

### One epoch on the BANKING77 subset

These paired experiments used the [public split above](#four-intents-from-banking77) with two CPU ranks, seed 42, one thread per worker and the same optimizer, masking and LoRA setup as the training study. We checked all 48 updates, including eight warmup steps, against the same loss thresholds. The paired window consumed exactly 192 distinct training queries. Only the 320 targets in the final 40 updates count towards throughput. The HemaTrain harness adds a 49th update outside both windows to isolate its final save.

| Reference | HemaTrain targets/s | Reference targets/s | HemaTrain faster | Peak RSS, HemaTrain / reference | Max loss gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PyTorch DDP](results/public-torch.json) | 23.92 | 25.34 | 2 of 6 | 1,153 / 1,574 MiB | 0 |
| [DeepSpeed ZeRO-2](results/public-deepspeed.json) | 39.96 | 40.00 | 4 of 6 | 1,153 / 1,152 MiB | 1.03 × 10⁻⁵ |
| [TRL with standard loss](results/public-trl-rejected.json) | Rejected | — | — | — | 6.08 × 10⁻⁴ |
| [TRL with HemaTrain loss](results/public-trl-shared.json) | 44.29 | 44.16 | 3 of 6 | 1,152 / 1,814 MiB | 0 |

Use the median speeds **within each row**. Conditions changed considerably between studies on this shared CPU. HemaTrain itself ranged from 22.0 to 32.3 targets/s against PyTorch and 42.6 to 48.7 against the TRL loop with shared loss. Plain PyTorch won four pairs on the public data, reversing the direction of the synthetic results. The nearly equal medians in the other two accepted rows and this variability provide no basis for a general speed advantage. The peak memory statistic is the largest individual worker's RSS including startup.

**Why two TRL rows?** The standard head missed tolerance on 11 of 48 updates in its first pair, so the comparison stopped and withheld timings. A [single-process replay](results/public-objectives.json) reproduced both full loss paths exactly. At identical weights, maximum absolute loss difference was 0.0000556 and maximum relative gradient L2 difference was 0.000698. We also checked all 48 HemaTrain losses in every public pair against the first 48 updates of the longer seed-42 DDP training run. They matched exactly.

For a separate experiment, [SharedLossSFTTrainer](trl_baseline.py) overrides the [TRL loss method](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/sft_trainer.py) to use HemaTrain's selected-target cross entropy. This also omits TRL’s usual per-token entropy and accuracy collection. TRL and Transformers still manage DDP, backward, clipping, scheduling and optimizer steps. The extra row compares the training loops with a common loss. It cannot substantiate a throughput claim for standard TRL.

## 5. Rollout generation

The [rollout benchmark](rollout.py) isolates collection on a single CPU thread, using the pinned 135M base with a fresh rank-8 adapter in evaluation mode. Two arithmetic prompts have 65 and 104 tokens. The first is left-padded. Both request four completions of up to 12 tokens at temperature 1. Each path computes only the final vocabulary projection. The timed region includes sampling, text decoding and reward calculation. Reference-policy scoring, policy optimization, model load and initial prompt tokenization are outside the timer. This experiment tests generation efficiency and distribution agreement. It has no task-accuracy claim.

| Method | Median valid tokens/s | What is reused |
| --- | ---: | --- |
| Full prefix | 13.16 | The model processes the entire current sequence at each step |
| KV cache | 65.75 | Each completion has its own cached prompt and generated prefix |
| Shared prefill + KV cache | 80.32 | Each prompt is processed once. Its KV state is then copied for four independent completions |

All [six orders of the three methods](results/rollout.json) ran once, with a different seed per order. Each produced 96 valid tokens. The shared path beat ordinary KV caching in five of six trials. Tokens, masks, rewards and advantages matched for each seed, with maximum sampled log-probability gap 0.0000234 including the warmup. The warmup also compared all vocabulary probabilities for the 96 live predictions. The largest total variation distance was 0.00000894. The preset limits were 0.0002 for the sampled log probabilities and 0.0001 for total variation. Different devices, decoding budgets or cache implementations can change these results.

## 6. Numerical accuracy and input throughput

[Elastic resizing](results/resize.json) checked all six updates against one uninterrupted worker. We changed placements after steps two and four while holding the global batch at four. DDP and FSDP2 moved from 2 → 1 → 2 workers. Both had a maximum absolute adapter error of 3.28 × 10⁻⁷. HSDP moved from 4 → 2 → 4 with a maximum error of 3.73 × 10⁻⁷. Maximum loss difference across the three tests was 4.77 × 10⁻⁷. The comparison covered every saved adapter and cursor, including both restarts. It uses planned checkpoint boundaries. The separate fault tests above interrupt live workers.

[The SFT reference](results/parity.json) checked every optimizer step, valid target count and cursor for a local, sharded, uneven-length Llama workload. Maximum absolute adapter differences against one worker were 3.13 × 10⁻⁷ (two-rank DDP), 3.13 × 10⁻⁷ (two-rank FSDP2) and 3.73 × 10⁻⁷ (four-rank HSDP). For a different algorithm, the DiLoCo reference used independent replica optimizers and PyTorch SGD with Nesterov on the shared anchor. Maximum adapter differences across the three boundaries were [1.19 × 10⁻⁶ for SFT](results/diloco-parity.json) and [7.45 × 10⁻⁸ for GRPO](results/grpo-diloco-parity.json). The latter used a full-prefix rollout reference, two policy updates per group and 20 informative groups.

The [index benchmark](index.py) ran six alternating pairs after one warmup per implementation. Both indexed 524,288 synthetic UTF-8 records across four local shards, **51.54 MiB** total, with variable lengths, mixed line endings and missing trailing newlines. Median throughput was **501.8 MiB/s with Blood and 180.1 MiB/s with Python**. Each run matched the input fingerprint and every one of the 524,292 offsets, including four initial zeroes. The timer includes the parent hash, process and pipe overhead, offset spool and in-memory index. It excludes corpus creation, checking the completed arrays, tokenization and training. [Individual times](results/index.json) show scheduling variation. The full scan still repeats on each rank at startup.

## Reproduction

Follow the [build and validation guide](../docs/release.md). Use new filenames for each comparison. The CLI refuses to overwrite results or diagnostics and prints speeds only after every pair passes. To run the tiny comparison through Make, use `make bench BENCH_REPORT=runs/first.json`. The air-gapped examples require no pretrained snapshot. For the 135M experiments, download the pinned public snapshot once into an ignored directory. The [harness](pretrained.py) checks the SHA-256 of each file. Model files and trained adapters are omitted from distribution.

```sh
mkdir -p runs
model=models/SmolLM2-135M-Instruct
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir "$model" \
  --include config.json generation_config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json
python -m benchmarks.index --report runs/index.json
python -m benchmarks.rollout --model "$model" --report runs/rollout.json
python -m benchmarks.compare --report runs/cpu.json
python -m benchmarks.compare --model "$model" --workers 2 --warmup 8 --steps 8 --repeats 6 --report runs/cpu-ddp.json
python -m benchmarks.compare --baseline torch --model "$model" --workers 2 --warmup 8 --steps 40 \
  --repeats 6 --report runs/cpu-torch.json --diagnostic runs/cpu-torch-rejected.json
for steps in 48 144; do
  for seed in 42 43 44; do
    python -m benchmarks.pretrained --model "$model" --steps "$steps" --seed "$seed" --out "runs/tickets-$steps-$seed"
  done
done
for seed in 42 43 44; do
  for width in 2 8; do
    python -m benchmarks.pretrained --model "$model" --steps 144 --seed "$seed" \
      --sft-window "$width" --out "runs/window-$width-$seed"
  done
  for settings in "2 0.1" "4 0.2" "8 0.3"; do
    width=${settings% *}
    rate=${settings#* }
    python -m benchmarks.pretrained --model "$model" --steps 144 --seed "$seed" \
      --sft-window "$width" --outer-lr "$rate" --out "runs/rate-$width-$seed"
  done
  python -m benchmarks.pretrained --model "$model" --steps 144 --seed "$seed" \
    --fp16 --out "runs/compressed-$seed"
done
```

To run the additional four-intent benchmark, use the same model directory. The loader checks all three source file hashes before training. Each seed produces six adapters, including the compressed SFT variant and the lower-rate DiLoCo run.

```sh
mkdir -p data/banking77
source_url=https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data
for file in categories.json train.csv test.csv; do
  curl --fail --location --retry 2 "$source_url/$file" --output "data/banking77/$file" || exit 1
done
for seed in 42 43 44; do
  python -m benchmarks.pretrained --model "$model" --banking77 data/banking77 \
    --seed "$seed" --steps 144 --out "runs/banking-$seed"
done
```

We installed DeepSpeed separately with existing versions pinned. From the project root, with the project environment active and the same `model` path set, run

```sh
uv pip freeze --exclude-editable > runs/constraints.txt
uv venv --python .venv/bin/python runs/zero-env
uv pip install --python runs/zero-env/bin/python -r runs/constraints.txt
DS_ACCELERATOR=cpu DS_BUILD_OPS=0 uv pip install --python runs/zero-env/bin/python \
  --constraint runs/constraints.txt deepspeed==0.20.4
uv pip check --python runs/zero-env/bin/python
runs/zero-env/bin/python -m benchmarks.compare --baseline deepspeed --model "$model" --workers 2 \
  --warmup 8 --steps 40 --repeats 6 --report runs/cpu-zero.json --diagnostic runs/cpu-zero-rejected.json
```

For the public-data comparisons use the same environment as above for each framework. Point at the same verified dataset as for the quality runs. Each command writes an accepted result **or** exits with diagnostics, depending on numerical agreement. Start with empty output filenames. The paired order alternates every trial.

```sh
for ref in trl torch deepspeed trl-shared; do
  runtime=.venv/bin/python
  if [ "$ref" = deepspeed ]; then runtime=runs/zero-env/bin/python; fi
  "$runtime" -m benchmarks.compare --baseline "$ref" --model "$model" --workers 2 \
    --banking77 data/banking77 --warmup 8 --steps 40 --repeats 6 \
    --report "runs/public-$ref.json" --diagnostic "runs/public-$ref-rejected.json"
done
```

The standard TRL loss hit the numerical rejection gate on this public workload. With its diagnostic trace, compare the two losses at fixed weights and replay their separate trajectories.

```sh
python -m benchmarks.objectives --model "$model" --banking77 data/banking77 \
  --diagnostic runs/public-trl-rejected.json --report runs/public-objectives.json
```

The following long TRL comparison on the synthetic task deliberately exits nonzero when loss parity fails. It writes diagnostics to a different path from any accepted comparison. Run the objective audit separately after observing that rejection.

```sh
python -m benchmarks.compare --model "$model" --workers 2 --warmup 8 --steps 40 --repeats 1 \
  --report runs/accepted.json --diagnostic runs/rejected.json
python -m benchmarks.objectives --model "$model" --diagnostic runs/rejected.json --report runs/objectives.json
```

Use the [Linux lab function](../docs/release.md#isolated-linux-network-lab) for traffic and injected SSH faults. With the same pinned model and dedicated lab, run

```sh
network_trial --compare 3 --compare-only --model "$model" --report runs/smollm2-direct.json
network_trial --compare 3 --compare-only --model "$model" --limited-image hematrain-limited:local --report runs/smollm2-limited.json
network_trial --compare 3 --compare-only --model "$model" --limited-image hematrain-limited:local \
  --compare-with fp16 --report runs/smollm2-fp16.json
```

The training harness writes a `result.json` inside each output directory. The combined files in the release are JSON arrays made from those results. Group the runs by `tickets-*` (six synthetic studies), `window-*` (six extra interval runs), `rate-*` (nine lower-rate runs), `compressed-*` (three FP16 runs) and `banking-*` (three public studies). For example, `jq -s . runs/banking-*/result.json > runs/banking.json` combines the three public studies without changing their contents.

The [report generator](report.py) validates the checked-in receipts and derives the interactive charts. Run `python -m benchmarks.report --check` to detect changed inputs or a stale report. Keep working results separate until the workloads, rejected trials and conditions have been reviewed.

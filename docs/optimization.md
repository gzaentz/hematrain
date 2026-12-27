# Tuning a rented cluster

Start by measuring an ordinary DDP run that fits in memory. Keep the dataset, model, seed, global batch, optimizer, update count and evaluation fixed. Tune for time to the required validation score. A faster step with poorer validation can cost more overall.

## Share a repeated prompt

Set `"prefix_sharing": true` under `train` for a compatible job. It is opt-in. The worker checks for a full-attention Llama, Qwen2 or Qwen3 using SDPA, zero attention dropout and a supported fixed RoPE scheme. It rejects sliding windows, unknown positional schemes and alternate attention backends. LoRA dropout is zero throughout HemaTrain.

Consider two rows that begin with the same three tokens. At that point one row predicts a different word from the other. The packed forward has one predictor for those three tokens. Both cross-entropy terms remain in the loss. If their next tokens differ, each new node has its own hidden state, attention history and position. Identical tokens after a fork stay separate. Gradients from every use accumulate into the same earlier nodes.

- **SFT** builds histories through the last supervised predictor in each row. It keeps every selected label in row-major order. The global denominator counts the original supervised tokens, including repeated targets.
- **GRPO** still samples independent actions, with a shared prompt prefill. The reference and each learner update recompute their own differentiable scores. Repeated histories share one log-softmax distribution. EOS is scored and later padding is excluded. The objective still averages per completion. No intermediate representation crosses a weight update.
- **Long replicated GRPO** uses one prompt forward per batch and a batched suffix inside one DDP forward. It activates for replicated policies on CUDA, CPU prompts of at least 256 tokens, or when the tree exceeds its bounds. Each call constructs fresh prompt keys and values with gradients and explicitly passes position IDs. This relies on differentiable operations in the pinned Transformers dynamic cache. The [general cache guidance](https://huggingface.co/docs/transformers/cache_explanation) warns against training with inference caches. Do not substitute static, detached or quantized state here. See [the independent objective and multi-rank checks](../tests/test_policy_oracle.py).
- **Bounded memory** protects large or diverse batches. A dense mask has one boolean per ordered pair of nodes. The tree needs at least two rows, at least 10% repeated valid histories, at most 65,536 input slots and at most twice the padded rows' attention area. It stops at 2,048 nodes on CPU and 512 on CUDA. Attention kernels can require more memory than the mask itself. SFT and sharded GRPO return to the ordinary path when packing is ineligible. One worker can use a different layout from another while making the same number of outer model calls.

The optimization can change floating-point accumulation order. It is most likely to help with shared instructions and grouped rollouts. A dense mask can also change the selected attention kernel. Measure before committing a long run. For unsharded CPU rollouts the trainer skips forward calls once every row has stopped. It still draws inactive actions to keep the generator aligned for the next batch. Sharded workers always make the full number of decode calls.

## Retain weights for sharded decoding

For GRPO with `fsdp` or `hsdp`, `"retain_rollout_weights": true` keeps the gathered weights on each device during one no-gradient generation microbatch. This avoids gathering the same weights for every token. All FSDP units reshard before the reference adapter is selected and before training. The default is false.

**Choose a weight budget.** With retention enabled, `"rollout_weight_budget_mib": 0` (default) requires room for the full gathered model. Set a positive integer to limit how much stays gathered between tokens. For example, to try 256 MiB add these fields under `train` in a GRPO job.

```json
{
  "strategy": "fsdp",
  "retain_rollout_weights": true,
  "rollout_weight_budget_mib": 256
}
```

The planner counts global parameter elements times their stored element size once per weight, including tied embeddings. It assigns each transformer block its own cost and groups the remaining parameters at the root. It takes the largest whole units that fit, breaking ties by model order. This greedy selection can leave space unused. If no unit fits, the worker reports an error. All ranks check the same plan before training. The `ready` event reports `retained_units`, `sharded_units` and `retained_weight_bytes`.

**Leave headroom.** Local shards, temporary gathers for other units, optimizer state, allocator overhead and KV cache are additional. This setting cannot bound total device memory. Qualify representative long inputs before launching a full run. The [two-worker test](../tests/test_rollout_weights.py) counts actual gather calls and input bytes, verifies the next gradient and injects failures at different retention levels.

## Run a paired measurement

From the source checkout on the controller, use an existing trusted cluster job. Both endpoints need the same worker version and local snapshots. Prepare the output mount and network as for [ordinary training](operations.md). The command uses the resources already provisioned. It starts real training and writes one final checkpoint and export per trial arm.

```sh
python -m benchmarks.fleet path/to/job.json --switch prefix_sharing \
  --warmup 4 --steps 16 --repeats 4 --report runs/paired.json
```

For sharded GRPO, replace `prefix_sharing` with `retain_rollout_weights` to measure that option independently. If you set a positive weight budget, the candidate uses it. The control reshards every unit after every token. The command first launches a collective probe. It then alternates the enabled and disabled order, with retries disabled. It creates new sibling output paths with a random measurement identifier. The source job and existing training output are untouched. The launcher uses the requested hosts and ports. Avoid running another job on the same ports. Trial files remain available for inspection.

A barrier after warmup starts the timer. Another barrier after the final measured optimizer step and its metrics ends it. The report uses the longest interval across workers. Ordinary runs have neither extra barrier. The measured training rate excludes startup, warmup and an extra final step for saving. The separate `launch_ratio` is the median paired wall-time ratio, reference time divided by candidate time. It includes those costs and worker shutdown. Both timers exclude the initial collective probe. Set `--timeout` for a wall-clock limit per invocation. It defaults to 3,600 seconds. The maximum worker RSS and CUDA allocation include startup and saving. GPU model information describes rank zero. The tool checks the data, model, starting adapter, runtime, optimizer configuration and placement size. It compares every warmup and measured loss, with relative tolerance 0.0001 and absolute tolerance 0.00001. For GRPO, sequence counts, valid token counts, reward means and tied-group fractions must match. Both arms also hash the sampled token IDs, completion masks and rewards, including warmup, on each rank. The combined digest must match. Hashing overhead is inside both timed runs. No raw completions are logged by this check. The older RC1 reference lacks this digest and its own timing event. Cross-release measurements have weaker guarantees. Rejected timings are withheld. Inspect the job logs and evaluate held-out answers before choosing a setting. Mixed precision can miss the tolerance.

## Does another host save time?

With uncompressed DDP supervised training, set `target_nodes` to the full fleet and `min_nodes` to the smaller comparison. Both counts must divide the global batch after multiplying by workers per node and microbatch size. Keep `prefix_sharing` at the intended production value. Use a fresh report on the controller.

```sh
python -m benchmarks.fleet path/to/job.json --switch scale_out \
  --warmup 8 --steps 40 --repeats 6 --report runs/scale.json
```

The first hosts in the inventory form the smaller placement. Both arms keep the model, optimizer, input order, global batch, microbatch and update count fixed. Blood changes gradient accumulation. The report records actual world sizes and checks the worker signatures and losses. The `hematrain` series uses the target placement. The `standard` series uses the minimum. The throughput ratio divided by the host-count ratio gives parallel efficiency. For a doubling in hosts, a 1.4× speedup is 70% efficiency. The separate `launch_ratio` compares wall time from launching the job through checkpointing, export and shutdown. This includes warmup and the additional save step, with the initial probe excluded. On short runs a faster training loop can still take longer overall.

A change in rank count can alter rounding order enough to reject a trial. Sampling also changes with rank count, so GRPO cannot use this comparison. A single rank can have a different memory peak from a larger group. Qualify each placement first.

Only synchronous DDP, FSDP and HSDP are supported by the other two switches. DiLoCo has a different update rule. See [the measurement record](../benchmarks/README.md) for the tested boundaries.

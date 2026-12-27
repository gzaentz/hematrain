# Grouped online GRPO

For LongRoPE models, set `max_length + max_new_tokens` within the model's original
context window. HemaTrain rejects larger requests and missing original limits.
Crossing the [switch from short to long rotary frequencies](https://raw.githubusercontent.com/huggingface/transformers/v5.27.1/src/transformers/modeling_rope_utils.py) during generation
can change the probabilities when the same sequence is scored in one pass.

Import the implementation with
`from hematrain.grpo import make_rollout, grpo_loss`. The policy callable takes
`(input_ids, attention_mask)` and returns a tensor of causal logits with shape
`[batch, time, vocabulary]` or an object with a `.logits` tensor. The logits at
position *t* predict token *t + 1*. Both inputs are on the same device.
Prompts must be left padded, with a real token at the final position. Supply one
string reference per prompt and a tokenizer with integer `eos_token_id` and
`pad_token_id`, plus `decode(list[int], skip_special_tokens=True)`.

```python
rollout = make_rollout(
    policy,
    prompt_ids,
    prompt_mask,
    references,
    tokenizer,
    num_generations=4,
    max_new_tokens=32,
    temperature=0.8,
    generator=rank_generator,
    reference_forward=reference_policy,
)
for _ in range(updates_per_rollout):
    optimizer.zero_grad()
    loss, metrics = grpo_loss(policy, rollout, clip_epsilon=0.2, beta=0.01)
    loss.backward()
    optimizer.step()
```

Pass `reference_forward` only when a fixed reference policy is available.
`beta=0` needs no reference. For `beta>0`, the rollout must include reference
log probabilities. Freeze the reference and keep its weights unchanged. For
distributed training, construct independent per-rank sampling generators and
use the same number of prompts and generations on each rank. Aggregate local
metrics using the appropriate counts. Each rank must use the same
`max_new_tokens`, reference presence and number of loss calls. Generation
continues making policy calls after all local rows finish so collective calls
stay aligned. There are exactly `max_new_tokens` policy calls during sampling,
one optional reference call, and one policy call per loss evaluation.

In the training CLI, `kl_reference=initial` is the default. With an initial
adapter and `beta>0`, HemaTrain freezes a copy of its LoRA matrices and shares
the frozen base. Without an initial adapter, the adapter-free base is the
initial policy. Set `kl_reference=base` to use the adapter-free base even when
starting from an adapter. The reference remains fixed across policy updates.

## Objective and masks

Each prompt is repeated `num_generations` times in prompt-major order.
Completions are sampled from the temperature-scaled categorical distribution.
The rollout stores detached log probabilities from that same distribution.
Rewards are normalized within each prompt using population standard deviation
plus 0.0001. Equal-reward groups have zero advantages. For every valid token,
the loss uses the negative minimum of the importance ratio times the advantage
and its clipped counterpart. Ratios compare the current and stored old
temperature-scaled token probabilities. The optional KL term uses
`exp(ref_logp - current_logp) - (ref_logp - current_logp) - 1`.
The implementation averages over valid tokens within each sequence and then
over sequences. EOS is included in the loss. All positions after EOS are
masked, including when EOS and padding share an ID. A completion that reaches
the length limit retains all generated tokens. The ratio and KL exponential
inputs are capped at 80 to avoid float32 overflow at extreme policy changes.
Reusing a rollout for `policy_updates` optimizer steps can move the policy
away from the stored behavior probabilities.

The default reward is 1 for an exact trimmed nonempty string match, 0.75 for
an equivalent final numeric expression when the reference is entirely
numeric, and 0 otherwise. Numeric comparisons use exact rational arithmetic
for integer, decimal and simple fraction expressions. This heuristic can
reward a response that mentions the correct number without answering the
question. Use a task-specific `reward_fn(completion, reference)` when stronger
verification is required.

## Dropout and caching

Passing an `nn.Module` or its bound method enables evaluation mode during
forward calls and restores all prior training flags afterward. For opaque
callables, disable dropout on the underlying model yourself. Evaluation mode
still permits gradients. When using activation checkpointing, keep the model
in evaluation mode through backward so recomputation also has dropout disabled.

The default library sampler recomputes the full prefix. For efficient cached decoding,
pass `decode_forward` to `make_rollout`. It receives full IDs, full attention
mask and the previous cache, initially `None`. Return logits of shape
`[batch, time, vocabulary]` and a non-None updated cache. The final time step
is used for sampling. The callback must invoke the same policy exactly once
per call. Its cache is private to the rollout.

For the pinned Transformers 5 causal models that support `cache` and
`position_ids`, an adapter can use the following pattern. Wrap the actual
policy, including any distributed wrapper, so every call enters that wrapper.

```python
import torch


class Policy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        return self.model(
            input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False
        ).logits

    def decode(self, ids, mask, cache):
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        step_ids = ids if cache is None else ids[:, -1:]
        step_positions = positions if cache is None else positions[:, -1:]
        result = self.model(
            input_ids=step_ids,
            attention_mask=mask,
            position_ids=step_positions,
            cache=cache,
            use_cache=True,
        )
        return result.logits, result.cache


policy = Policy(model)
rollout = make_rollout(
    policy, prompt_ids, prompt_mask, references, tokenizer, decode_forward=policy.decode
)
```

Check the model's cache API before use. Some architectures require
`cache_position` or different position handling. Compare cached and uncached
log probabilities on left-padded batches for the actual model and precision.
Cached generation can use substantially more memory. A generator must match
the sampling tensor's device.

The training CLI shares the first prompt prefill for supported Llama,
Mistral, Qwen2 and Qwen3 models. It repeats the resulting KV cache for each
generation, so later decoding still holds a cache per completion. Other
models use the ordinary repeated-prompt path. The pinned Transformers 5 API
uses `cache` and returns `.cache`. See the [KV cache guide](https://huggingface.co/docs/transformers/en/kv_cache).

The [CPU sampling comparison](../benchmarks/README.md#5-rollout-generation)
checks actions and their log probabilities against full-prefix generation.
The training tests also compare shared and uncached logits on left-padded
Llama, Mistral, Qwen2 and Qwen3 fixtures as completions diverge.

### Repeated histories during training

The sampling cache is discarded before scoring. With `train.prefix_sharing`,
the reference and each learner build separate, fresh histories. Short
groups can share attention paths in a tree. For long replicated prompts,
the learner computes one prompt per group and sends gradients through each
use of its keys and values. The first action in each row has its own target
even when its distribution is shared. Each row retains its own length,
reward, old log probabilities and clipped ratio.

The [optimization guide](optimization.md) covers supported model types,
the optional FSDP2 memory tradeoff, fallback bounds and verification.
[Independent tests](../tests/test_policy_oracle.py) compare every trainable
gradient and two optimizer updates against full-vocabulary scoring.

## Sources

- Shao et al., [DeepSeekMath, section 4.1.1, equations 3 and 4](https://arxiv.org/html/2402.03300v3)
  describes grouped advantages, clipped token ratios, sequence averaging and
  the reference-policy KL estimate.
- Hugging Face, [TRL GRPO Trainer documentation](https://huggingface.co/docs/trl/grpo_trainer)
  describes the original GRPO loss and alternative token and fixed-length
  normalizations. This implementation uses the original per-sequence
  normalization, which can introduce response-length bias.
- Hugging Face, [TRL trainer implementation](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py)
  provides a maintained comparison for sampling, masks and metrics.

Sources reviewed on 27 December 2026. This module implements the stated
objective directly and does not depend on TRL.

## Deployment and rollout choices

Research reviewed on 27 December 2026. These are architecture choices, and
their throughput depends on the model, GPU memory and network.

- **DDP with LoRA** is the simplest choice when the frozen model, KV cache and
  activations fit on each GPU. HemaTrain verifies loaded model digests on every rank before skipping DDP’s usual initial broadcast.
  Steady-state gradient synchronization covers the trainable adapters.
- **HSDP** (`train.strategy=hsdp`) shards within a replica and replicates across
  replicas. `cluster.replica_workers` defaults to `workers`, giving one replica
  per host. A smaller value must divide `workers`. Backbone gathers stay on
  the host and adapter gradients synchronize across hosts. The
  `[replicas, replica_workers]` mesh requires enough memory for a complete
  model per replica. Global FSDP can
  gather backbone weights across hosts on every decode call. See the
  [PyTorch FSDP2 guide](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
  and [HSDP explanation](https://huggingface.co/docs/transformers/fsdp#multi-node-training-with-hsdp).
- **DiLoCo** (`train.strategy=diloco`) runs [local policy updates](diloco.md#grouped-reinforcement-learning).
  A replica generates a fresh group from its own policy for each inner batch.
  This changes the policy trajectory and the rollout distribution. Start with
  `local_steps=2`. Keep synchronous DDP as the quality baseline.

The [four-intent BANKING77 runs](../benchmarks/README.md#four-intents-from-banking77)
used 32 groups and 128 completions per policy. Between 7 and 11 groups
per seed had reward variation. The exact-answer count rose for all three
DDP seeds, but the loss rose on one. Track both task quality and how
often the sampled group actually provides a learning signal.

Other systems offer useful designs when rollout time dominates.

- [verl/HybridFlow](https://arxiv.org/abs/2409.19256) and
  [NeMo RL](https://docs.nvidia.com/nemo/rl/guides/grpo) coordinate distributed
  training with specialized generation engines. [OpenRLHF](https://openrlhf.readthedocs.io/en/latest/async_training.html)
  also offers separate rollout GPUs and a bounded async queue.
- [TRL/vLLM](https://huggingface.co/docs/trl/vllm_integration) supports
  colocated or dedicated inference. Colocation competes for GPU memory,
  while dedicated inference needs policy synchronization and spare GPUs.
- [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/overview.md),
  [AReaL](https://arxiv.org/abs/2505.24298) and
  [SLiME](https://github.com/THUDM/slime/blob/main/docs/en/advanced/rl-systems.md)
  explore asynchronous or partial rollouts. [ECHO-2](https://arxiv.org/abs/2602.02192)
  studies distributed rollout workers and bounded staleness. Async generation
  needs the actual behavior log probabilities and policy versions, including
  per-token versions if weights change mid-response. Bound staleness and check
  training/inference probability agreement before trusting the updates.

Measure rollout time, inter-host traffic, peak memory and update quality on the
same workload before adding an inference service. If using dynamic vLLM LoRA
loading, restrict its management endpoints to trusted administrators as advised
by the [vLLM security guide](https://docs.vllm.ai/en/stable/usage/security/#dynamic-lora-loading).

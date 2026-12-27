"""Independent full-vocabulary GRPO oracle on fixed, teacher-forced tokens."""

import copy

import pytest
import torch
from torch import nn

from hematrain.config import Train
from hematrain.grpo import Rollout, grpo_loss, grpo_objective
from hematrain.model import load
from hematrain.prefix import GroupedPolicy, pack_rollout


class FullPolicy(nn.Module):
    """Plain PEFT forward, deliberately projecting every position and vocabulary item."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        return self.model(
            input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False
        ).logits


def full_logps(policy, ids, mask, prompt_length, temperature):
    logits = policy(ids, mask)[:, prompt_length - 1 : -1].float() / temperature
    labels = ids[:, prompt_length:]
    return logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def oracle_loss(policy, rollout, beta, epsilon):
    """Scalar sequence/token loops independent of the production loss helpers."""
    logps = full_logps(
        policy, rollout.input_ids, rollout.attention_mask, rollout.prompt_length, rollout.temperature
    )
    sequence_losses = []
    for row in range(logps.shape[0]):
        terms = []
        for col in range(logps.shape[1]):
            if not bool(rollout.completion_mask[row, col]):
                continue
            current = logps[row, col]
            ratio = (current - rollout.old_logps[row, col]).clamp(max=80).exp()
            clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
            advantage = rollout.advantages[row]
            term = -torch.minimum(ratio * advantage, clipped * advantage)
            if beta:
                delta = rollout.ref_logps[row, col] - current
                term = term + beta * (delta.clamp(max=80).exp() - delta - 1)
            terms.append(term)
        sequence_losses.append(torch.stack(terms).mean())
    return torch.stack(sequence_losses).mean()


def fixed_rollout(policy, reference, length, temperature, shared_pad):
    prompts = torch.tensor([[0, 1, 8], [1, 9, 10]]).repeat_interleave(3, dim=0)
    prompt_mask = torch.tensor([[0, 1, 1], [1, 1, 1]]).repeat_interleave(3, dim=0)
    # EOS is 2. EOS contributes to the objective, subsequent padding does not.
    tokens = torch.tensor([[2, 0, 0], [11, 12, 2], [13, 14, 15], [16, 2, 0], [17, 18, 19], [20, 21, 2]])[
        :, :length
    ]
    valid = torch.tensor(
        [[1, 0, 0], [1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 1]], dtype=torch.bool
    )[:, :length]
    if shared_pad:
        prompts = prompts.masked_fill(prompt_mask == 0, 2)
        tokens = tokens.masked_fill(~valid, 2)
    ids = torch.cat((prompts, tokens), dim=1)
    mask = torch.cat((prompt_mask, valid.long()), dim=1)
    with torch.no_grad():
        behavior = full_logps(policy, ids, mask, 3, temperature)
        ref = full_logps(reference, ids, mask, 3, temperature).masked_fill(~valid, 0)
        # Force both clipped and unclipped ratios for both advantage signs.
        offsets = torch.tensor([0.5, -0.5, 0.0, 0.5, -0.5, 0.0])[:, None]
        old = (behavior + offsets).masked_fill(~valid, 0)
    return Rollout(
        ids,
        mask,
        valid,
        old,
        torch.tensor([1.0, -1.0, 0.5, -1.0, 1.0, -0.5]),
        torch.tensor([1.0, 0.0, 0.5, 0.0, 1.0, 0.5]),
        temperature,
        3,
        3,
        ref,
        [""] * 6,
    )


@pytest.mark.parametrize("shared_pad", [False, True])
@pytest.mark.parametrize("engine", ["rows", "tree", "branched"])
@pytest.mark.parametrize(
    "length,temperature,beta", [(1, 0.7, 0.0), (1, 1.3, 0.1), (3, 0.7, 0.1), (3, 1.3, 0.0)]
)
def test_grpo_matches_full_vocab_oracle(engine, length, temperature, beta, shared_pad):
    torch.manual_seed(21)
    model, _ = load(Train("data", "out", 1, mode="grpo", targets=["q_proj", "v_proj", "lm_head"]))
    model.eval()
    # Nonzero B makes gradients for both LoRA factors meaningful.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name and param.requires_grad:
                param.normal_(std=0.04)
    reference = FullPolicy(copy.deepcopy(model)).eval()
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if "lora_B" in name:
                param.add_(0.02)
    reference.requires_grad_(False)
    expected = FullPolicy(copy.deepcopy(model)).eval()
    actual = FullPolicy(model).eval()
    rollout = fixed_rollout(expected, reference, length, temperature, shared_pad)
    opt_actual = torch.optim.AdamW(
        [p for p in actual.parameters() if p.requires_grad], lr=0.003, weight_decay=0.0
    )
    opt_expected = torch.optim.AdamW(
        [p for p in expected.parameters() if p.requires_grad], lr=0.003, weight_decay=0.0
    )
    for _ in range(2):
        opt_actual.zero_grad(set_to_none=True)
        opt_expected.zero_grad(set_to_none=True)
        if engine == "tree":
            tree = pack_rollout(rollout)
            assert tree is not None
            loss, metrics = grpo_objective(tree.logps(model, rollout), rollout, beta=beta)
        elif engine == "branched":
            policy = GroupedPolicy(model).eval()
            loss, metrics = grpo_objective(policy(grouped=rollout), rollout, beta=beta)
        else:
            loss, metrics = grpo_loss(actual, rollout, beta=beta)
        target = oracle_loss(expected, rollout, beta, 0.2)
        torch.testing.assert_close(loss, target, rtol=2e-5, atol=2e-6)
        assert 0 < metrics["clip_fraction"].item() < 1
        loss.backward()
        target.backward()
        actual_params = dict(actual.named_parameters())
        expected_params = dict(expected.named_parameters())
        assert actual_params.keys() == expected_params.keys()
        for name, p in actual_params.items():
            if p.requires_grad:
                assert p.grad is not None and expected_params[name].grad is not None, name
                torch.testing.assert_close(
                    p.grad,
                    expected_params[name].grad,
                    rtol=3e-4,
                    atol=2e-6,
                    msg=lambda msg, name=name: f"{name}: {msg}",
                )
        opt_actual.step()
        opt_expected.step()
        for name, p in actual_params.items():
            if p.requires_grad:
                torch.testing.assert_close(
                    p,
                    expected_params[name],
                    rtol=3e-4,
                    atol=3e-6,
                    msg=lambda msg, name=name: f"{name}: {msg}",
                )


def _mixed_worker(rank, rendezvous):
    # The two replicas intentionally take different paths. Their collective
    # schedules must still agree, including on the first rebuilt DDP bucket.
    from datetime import timedelta

    import torch.distributed as dist

    from hematrain.distributed import accumulate, wrap
    from hematrain.network import bind_fabric

    torch.set_num_threads(1)
    bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        cfg = Train(
            "data", "out", 1, mode="grpo", prefix_sharing=True, targets=["q_proj", "v_proj", "lm_head"]
        )
        base, _ = load(cfg)
        with torch.no_grad():
            for name, p in base.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.04)
        reference = FullPolicy(copy.deepcopy(base)).eval()
        ddp = wrap(base, cfg, torch.device("cpu"), {}).eval()
        rollout = fixed_rollout(reference, reference, 3, 0.91, True)
        for step in range(3):
            ddp.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            for micro in range(2):
                with accumulate(ddp, micro == 1):
                    if rank == 0:
                        scores = ddp(grouped=rollout)
                    else:
                        scores = pack_rollout(rollout).logps(ddp, rollout)
                    loss, _ = grpo_objective(scores, rollout, beta=0.1)
                    (loss * (1 + rank + step + micro)).backward()
                (oracle_loss(reference, rollout, 0.1, 0.2) * (1.5 + step + micro)).backward()
            for p, want in zip(base.parameters(), reference.parameters(), strict=True):
                if p.requires_grad:
                    torch.testing.assert_close(p.grad, want.grad, rtol=3e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_branches_and_tree_can_mix_across_ddp_ranks(tmp_path):
    torch.multiprocessing.spawn(_mixed_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True)

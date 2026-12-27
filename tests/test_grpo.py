from dataclasses import replace

import pytest
import torch
from torch import nn

from hematrain.grpo import grpo_loss, make_rollout, score_answer


class Tokenizer:
    eos_token_id = 5
    pad_token_id = 0

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(str(t) for t in tokens if t not in (0, 5))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([0.1, -0.3, 0.2, 0.5, -0.2, 0.0]))
        self.dropout = nn.Dropout(0.9)
        self.calls = []

    def forward(self, ids, mask):
        self.calls.append((ids.shape[1], self.training, torch.is_grad_enabled()))
        return self.dropout(self.bias).expand(*ids.shape, -1)


class ScriptedPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, ids, mask):
        self.calls += 1
        next_token = torch.where(ids == 2, 3, 5)
        return torch.full((*ids.shape, 6), -100.0).scatter_(-1, next_token.unsqueeze(-1), 100.0)


def prompts():
    return torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1], [1, 1]])


def test_scores():
    assert score_answer("", "") == 0
    assert score_answer("  Paris ", "Paris") == 1
    assert score_answer("The result is 1,250.", "1250") == 0.75
    assert score_answer("Answer: 0.5", "1/2") == 0.75
    assert score_answer("Answer: -0.5", "-1/2") == 0.75
    assert score_answer("3 then 7", "3") == 0
    assert score_answer("3", "question 3") == 0
    assert score_answer("1/0", "0") == 0


def test_rollout_timing_requires_matched_actions_and_distributions():
    from benchmarks.rollout import check

    ids, mask = prompts()
    sample = make_rollout(
        ScriptedPolicy(), ids, mask, ["", "3"], Tokenizer(), num_generations=2, max_new_tokens=2
    )
    p = torch.tensor([[0.2, 0.8]] * 4)
    probs = [p, p]
    assert check(sample, sample, probs, probs) == (0, 0)
    with pytest.raises(ValueError, match="total variation"):
        check(sample, sample, probs, [p, p.flip(-1)])
    with pytest.raises(ValueError, match="log probability"):
        check(sample, replace(sample, old_logps=sample.old_logps + 0.1), [], [])
    with pytest.raises(ValueError, match="unmatched input_ids"):
        check(sample, replace(sample, input_ids=sample.input_ids + 1), [], [])


def test_eos_padding_and_fixed_calls():
    ids, mask = prompts()
    policy, reference = ScriptedPolicy(), ScriptedPolicy()
    rollout = make_rollout(
        policy,
        ids,
        mask,
        ["", "3"],
        Tokenizer(),
        num_generations=2,
        max_new_tokens=4,
        reference_forward=reference,
    )
    assert policy.calls == 4
    assert reference.calls == 1
    assert rollout.input_ids[:, 2:].tolist() == [[5, 0, 0, 0]] * 2 + [[3, 5, 0, 0]] * 2
    assert (
        rollout.completion_mask.tolist()
        == [[True, False, False, False]] * 2 + [[True, True, False, False]] * 2
    )
    assert torch.equal(rollout.attention_mask[:, 2:].bool(), rollout.completion_mask)
    assert rollout.texts == ["", "", "3", "3"]
    assert torch.equal(rollout.old_logps, rollout.ref_logps)
    assert not rollout.old_logps.requires_grad
    assert torch.equal(rollout.advantages, torch.zeros(4))


def test_skipping_finished_calls_preserves_every_draw_and_mask():
    ids, mask = prompts()

    def run(skip):
        generator = torch.Generator().manual_seed(241)
        policy = ScriptedPolicy()
        sample = make_rollout(
            policy,
            ids,
            mask,
            ["", "3"],
            Tokenizer(),
            num_generations=2,
            max_new_tokens=8,
            skip_finished=skip,
            generator=generator,
        )
        return sample, policy.calls, generator.get_state()

    original, full_calls, full_state = run(False)
    short, calls, state = run(True)
    assert (calls, full_calls) == (2, 8)
    assert torch.equal(state, full_state)
    for key in ("input_ids", "completion_mask", "attention_mask", "old_logps", "advantages", "rewards"):
        assert torch.equal(getattr(original, key), getattr(short, key))


def test_temperature_old_logps_grouping_and_dropout():
    ids, mask = prompts()
    policy = Policy()
    scores = iter([0.0, 1.0, 3.0, 3.0])
    rollout = make_rollout(
        policy,
        ids,
        mask,
        ["a", "b"],
        Tokenizer(),
        num_generations=2,
        max_new_tokens=3,
        temperature=0.7,
        generator=torch.Generator().manual_seed(42),
        reward_fn=lambda *_: next(scores),
    )
    assert policy.training
    assert all(not training and not grad for _, training, grad in policy.calls)
    expected = torch.log_softmax(policy.bias.detach() / 0.7, dim=0)[rollout.input_ids[:, 2:]]
    assert torch.allclose(rollout.old_logps[rollout.completion_mask], expected[rollout.completion_mask])
    assert torch.allclose(rollout.advantages[:2], torch.tensor([-0.9998, 0.9998]), atol=1e-5)
    assert torch.equal(rollout.advantages[2:], torch.zeros(2))
    loss, metrics = grpo_loss(policy, rollout)
    assert loss.requires_grad
    assert metrics["ratio_mean"].item() == pytest.approx(1, abs=1e-6)
    assert metrics["zero_std_group_fraction"].item() == 0.5
    assert policy.calls[-1][1:] == (False, True)
    assert policy.training
    loss.backward()
    assert policy.bias.grad is not None and torch.isfinite(policy.bias.grad).all()


def test_clipping_and_kl_with_masked_tokens():
    ids, mask = prompts()
    policy = Policy()
    rollout = make_rollout(
        policy,
        ids[:1],
        mask[:1],
        ["a"],
        Tokenizer(),
        num_generations=2,
        max_new_tokens=2,
        generator=torch.Generator().manual_seed(8),
        reference_forward=Policy(),
    )
    shifts = torch.tensor([[0.69314718], [-0.69314718]])
    changed = replace(
        rollout, old_logps=rollout.old_logps - shifts, advantages=torch.tensor([1.0, -1.0])
    )
    loss, metrics = grpo_loss(policy, changed, clip_epsilon=0.2, beta=0.1)
    assert loss.item() == pytest.approx(-0.2, abs=1e-6)
    assert metrics["clip_fraction"].item() == pytest.approx(1)
    assert metrics["kl"].item() == pytest.approx(0, abs=1e-6)
    loss.backward()
    assert torch.allclose(policy.bias.grad, torch.zeros_like(policy.bias.grad), atol=1e-6)


def test_reuse_rollout_and_reference_kl():
    ids, mask = prompts()
    policy, reference = Policy(), Policy()
    with torch.no_grad():
        reference.bias.add_(torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    rollout = make_rollout(
        policy,
        ids,
        mask,
        ["a", "b"],
        Tokenizer(),
        num_generations=2,
        max_new_tokens=2,
        generator=torch.Generator().manual_seed(7),
        reference_forward=reference,
    )
    old = rollout.old_logps.clone()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        loss, metrics = grpo_loss(policy, rollout, beta=0.1)
        assert torch.isfinite(loss)
        assert metrics["kl"].item() >= -1e-6
        loss.backward()
        optimizer.step()
    assert torch.equal(old, rollout.old_logps)
    assert reference.bias.grad is None


def test_validation():
    ids, mask = prompts()
    policy = Policy()
    for kwargs in (
        {"temperature": 0},
        {"temperature": float("nan")},
        {"num_generations": 1},
        {"max_new_tokens": 0},
    ):
        with pytest.raises(ValueError):
            make_rollout(policy, ids, mask, ["a", "b"], Tokenizer(), **kwargs)
    with pytest.raises(ValueError):
        make_rollout(policy, ids, torch.tensor([[1, 0], [1, 1]]), ["a", "b"], Tokenizer())
    rollout = make_rollout(
        policy, ids, mask, ["a", "b"], Tokenizer(), max_new_tokens=1, num_generations=2
    )
    with pytest.raises(ValueError, match="reference_forward"):
        grpo_loss(policy, rollout, beta=0.1)
    with pytest.raises(ValueError, match="clip_epsilon"):
        grpo_loss(policy, rollout, clip_epsilon=0)


def test_cached_decode_protocol_matches_uncached():
    ids, mask = prompts()
    policy = Policy()
    steps = []

    def decode(full_ids, full_mask, cache):
        steps.append((full_ids.shape[1], cache))
        assert full_mask.shape == full_ids.shape
        model_ids = full_ids if cache is None else full_ids[:, -1:]
        return policy(model_ids, full_mask), full_ids.shape[1]

    common = dict(num_generations=2, max_new_tokens=4, temperature=0.8)
    a = make_rollout(
        policy, ids, mask, ["a", "b"], Tokenizer(), generator=torch.Generator().manual_seed(12), **common
    )
    b = make_rollout(
        policy,
        ids,
        mask,
        ["a", "b"],
        Tokenizer(),
        decode_forward=decode,
        generator=torch.Generator().manual_seed(12),
        **common,
    )
    assert steps == [(2, None), (3, 2), (4, 3), (5, 4)]
    assert torch.equal(a.input_ids, b.input_ids)
    assert torch.equal(a.old_logps, b.old_logps)
    with pytest.raises(ValueError, match="non-None cache"):
        make_rollout(
            policy,
            ids,
            mask,
            ["a", "b"],
            Tokenizer(),
            decode_forward=lambda x, m, c: (policy(x, m), None),
            **common,
        )

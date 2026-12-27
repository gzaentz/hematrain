import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hematrain.config import Train, validate
from hematrain.diloco import DiLoCo, nesterov, pack_adam, unpack_adam


def test_outer_step_matches_sgd_nesterov():
    anchor = torch.tensor([1.0, -2.0])
    velocity = torch.zeros_like(anchor)
    reference = torch.nn.Parameter(anchor.clone())
    sgd = torch.optim.SGD([reference], lr=0.7, momentum=0.9, nesterov=True)
    for displacement in [torch.tensor([0.1, 0.3]), torch.tensor([-0.5, 0.1]), torch.tensor([0.2, 0.8])]:
        reference.grad = displacement.clone()
        sgd.step()
        nesterov(anchor, velocity, displacement, lr=0.7, momentum=0.9)
        torch.testing.assert_close(reference, anchor, rtol=0, atol=0)
        torch.testing.assert_close(sgd.state[reference]["momentum_buffer"], velocity, rtol=0, atol=0)


def test_per_replica_moment_roundtrip_and_changed_layout(monkeypatch):
    from hematrain import diloco

    model = torch.nn.Linear(5, 2)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
    for _ in range(2):
        model(torch.arange(5.0).view(1, -1)).sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    row = pack_adam(optimizer, params)
    other = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
    unpack_adam(other, params, row)
    torch.testing.assert_close(other.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
    rows = torch.stack([torch.zeros_like(row), row])
    state = {
        "optimizer_state": {
            "velocity": torch.ones(12),
            "names": ["weight", "bias"],
            "replica_workers": 1,
            "inner": rows,
        }
    }
    monkeypatch.setattr(diloco, "agreement", lambda *_: None)
    groups = SimpleNamespace(width=1, count=2, slot=1)
    restored = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
    policy = DiLoCo(model, restored, groups, None, state)
    assert not policy.reset_inner
    torch.testing.assert_close(restored.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
    groups = SimpleNamespace(width=1, count=1, slot=0)
    resized = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
    policy = DiLoCo(model, resized, groups, None, state)
    assert policy.reset_inner and not resized.state
    torch.testing.assert_close(policy.velocity, torch.ones(12))


@pytest.mark.parametrize(
    "args",
    [
        {"local_steps": 1},
        {"local_steps": 3},
        {"checkpoint_every": 5},
        {"outer_momentum": 1},
        {"outer_lr": -1},
        {"outer_momentum": 0},
        {"mode": "grpo", "activation_checkpointing": True},
        {"strategy": "ddp"},
        {"local_steps": True},
        {"async_checkpoint": 1},
    ],
)
def test_invalid_windows_and_unrelated_options(args):
    fields = dict(data="x", output="out", steps=12, checkpoint_every=4, local_steps=2, strategy="diloco")
    with pytest.raises(ValueError):
        Train.parse({**fields, **args})


@pytest.mark.skipif(not Path("bin/hematrain").exists(), reason="make build")
def test_all_examples_validate_and_enforce_replica_layout():
    for job_path in Path("examples").glob("*.json"):
        job = json.loads(job_path.read_text())
        drill = subprocess.check_output(["bin/hematrain", "drill", job_path], text=True, timeout=5)
        assert drill.strip()
        for line in drill.splitlines():
            placement = json.loads(line)
            cfg = validate(job, placement)
            assert placement["replicas"] * placement["replica_workers"] == placement["world"]
            with pytest.raises(ValueError, match="replica"):
                validate(job, {**placement, "replicas": 99999})
            if cfg.strategy == "diloco":
                assert cfg.steps % cfg.local_steps == 0


def test_window_metrics_distinguish_sequence_and_token_means():
    from hematrain.diloco import window_summary, window_sums
    from hematrain.grpo import POLICY_MEANS

    # Two replicas, two equal-sized prompt batches each. Completion lengths
    # differ, but a longer response must never receive extra policy weight.
    updates = [
        {
            **dict.fromkeys(POLICY_MEANS, value),
            "tokens": tokens,
            "grad_norm": 2.0,
            "sequence_count": 2,
            "rollout_seconds": 0.25,
        }
        for value, tokens in ((0, 2), (0, 2), (1, 6), (1, 6))
    ]

    def summarize(grpo):
        a, b = (window_sums(part, grpo=grpo) for part in (updates[:2], updates[2:]))
        summed = [x + y for x, y in zip(a, b, strict=True)]
        return window_summary(summed, 2, 2, grpo=grpo)

    result = summarize(True)
    assert result["tokens"] == 16 and result["sequence_count"] == 8
    assert result["grad_norm"] == 2 and result["rollout_seconds"] == 0.5
    assert all(result[key] == 0.5 for key in POLICY_MEANS)
    assert summarize(False) == {"tokens": 16, "grad_norm": 2.0, "loss": 0.75}

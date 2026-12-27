"""The independent evaluator must keep order and never show the label to generate()."""

import math
from types import SimpleNamespace

import pytest
import torch

from benchmarks.pretrained import grade
from hematrain.model import tiny


def test_stock_transformers_batching_matches_scalar_with_unequal_lengths():
    torch.manual_seed(41)
    model, tokenizer = tiny()
    model.eval()
    rows = [dict(prompt="text" * n, response=y) for n, y in zip([2, 1, 5, 2, 3], "ABACD", strict=True)]
    single = grade(model, tokenizer, rows, check_generation=True, batch_size=1)
    batch = grade(model, tokenizer, rows, check_generation=True, batch_size=3)
    assert math.isclose(single.pop("target_nll"), batch.pop("target_nll"), rel_tol=0, abs_tol=1e-5)
    assert single["checked_generations"] == len(rows)
    assert single == batch


def test_order_masking_eos_and_independent_generation_check():
    _, tokenizer = tiny()
    a, b, c, d = tokenizer.encode("ABCD", add_special_tokens=False)
    eos = tokenizer.eos_token_id
    queries = ["three", "a", "bc", "four"]
    answers = dict(zip(queries, [(a, eos), (b, c), (d, eos), (b, d)], strict=True))
    rows = [dict(prompt=p, response=t) for p, t in zip(queries, "ABCD", strict=True)]

    class Reader:
        corrupt = False

        def expected(self, ids, mask):
            text = [tokenizer.decode(row[m.bool()][1:]) for row, m in zip(ids, mask, strict=True)]
            return torch.tensor([answers[t] for t in text])

        def __call__(self, *, input_ids, attention_mask, position_ids, logits_to_keep, use_cache):
            assert logits_to_keep == 2 and not use_cache
            assert torch.equal(position_ids, (attention_mask.cumsum(-1) - 1).clamp_min(0))
            chosen = self.expected(input_ids[:, :-1], attention_mask[:, :-1])
            logits = torch.zeros((len(input_ids), 2, len(tokenizer)))
            logits.scatter_(2, chosen.unsqueeze(-1), 1.0)
            return SimpleNamespace(logits=logits)

        def generate(self, *, input_ids, attention_mask, **kwargs):
            # Any answer token in the prompt makes the lookup fail.
            chosen = self.expected(input_ids, attention_mask)
            if self.corrupt:
                chosen.fill_(eos)
            return torch.cat([input_ids, chosen], dim=1)

    reader = Reader()
    result = grade(reader, tokenizer, rows, check_generation=True, batch_size=3)
    assert result["outcomes"] == [2, 1, 0, 0]
    assert result["correct_code"] == 2 and result["exact_with_eos"] == 1
    reader.corrupt = True
    with pytest.raises(ValueError, match="case 2"):
        grade(reader, tokenizer, rows, check_generation=True, batch_size=3)
    with pytest.raises(ValueError, match="batch size"):
        grade(reader, tokenizer, rows, check_generation=True, batch_size=0)
    with pytest.raises(ValueError, match="evaluation rows"):
        grade(reader, tokenizer, [], check_generation=True, batch_size=2)

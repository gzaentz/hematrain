"""Two matched SFT controls with longer, varying-length Qwen3 targets.

Move the same instruction before or after the user's ticket. Compare sharing
only within each format. Grade the final (extra, untimed) update with PEFT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

from . import banking
from .compare import paired_rates, validate_pair, write_new
from .fleet import launch_ratios

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DIGESTS = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}
INSTRUCTION = (
    'Route this support ticket. Return one compact JSON object with the key "intent". '
    "Use exactly one of the following values. Choose the most specific match.\n"
    + "\n".join(banking.CLASSES)
)
WARMUP, STEPS, REPEATS = 2, 6, 4
BATCH = 8
LENGTH = 192
ARMS = ("hematrain", "standard")
EXPECTED = {
    "instruction": ("96da4e4d330b5d9617b85a89e24b887f7a694ec540edb84a4cf573123e085263", 4084, 1940, 12),
    "query": ("95f3901ebecec8be5983a30f2deebda11a908916b6684a327e158b07e660bc07", 4040, 4040, 0),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(tokenizer, rows, layout):
    for code, text in rows:
        parts = [INSTRUCTION, text]
        if layout == "query":
            parts.reverse()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "\n\n".join(parts)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        label = banking.CLASSES["ABCD".index(code)]
        target = json.dumps({"intent": label}, separators=(",", ":"))
        yield {"prompt": prompt, "response": target}


def positions(data, tokenizer):
    from hematrain.data import BatchStream, JsonlDataset
    from hematrain.prefix import pack

    pads = used = switched = tokens = 0
    with JsonlDataset(data, ["train.jsonl"]) as dataset:
        stream = BatchStream(
            dataset, tokenizer, mode="sft", max_length=LENGTH, batch_size=BATCH // 2, seed=42
        )
        for rank in (0, 1):
            batches = list(stream.batches(epoch=0, rank=rank, world_size=2, drop_last=True))
            for b in batches[WARMUP : WARMUP + STEPS]:
                ids = b["input_ids"]
                targets = b["labels"][:, 1:] != -100
                tree = pack(ids, b["attention_mask"], targets, "cpu")
                pads += ids.numel()
                used += tree.input_ids.numel() if tree else ids.numel()
                switched += int(tree is not None)
                tokens += int(targets.sum())
    return dict(rows=pads, effective=used, packed=switched, tokens=tokens)


def evaluate(snapshot, tokenizer, rows, adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    )
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True, is_trainable=False).eval()
    return greedy(model, tokenizer, rows)


def greedy(model, tokenizer, rows):
    """Exact greedy match of every JSON token followed by EOS, with no reference in the input."""
    import torch
    from transformers import GenerationConfig

    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    if tokenizer.bos_token_id is not None or eos == pad:
        raise ValueError("unexpected token conventions for the pinned tokenizer")
    labels = [tokenizer.encode(r["response"], add_special_tokens=False) + [eos] for r in rows]
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=max(map(len, labels)),
        use_cache=True,
        pad_token_id=pad,
        eos_token_id=eos,
    )
    results, outputs = [], []
    tokenizer.padding_side = "left"
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = tokenizer(
                [r["prompt"] for r in rows[start : start + 8]],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
            predictions = model.generate(
                input_ids=batch.input_ids, attention_mask=batch.attention_mask, generation_config=cfg
            )[:, batch.input_ids.size(1) :].tolist()
            for p, y in zip(predictions, labels[start : start + 8], strict=True):
                answer = p[: p.index(eos) + 1] if eos in p else p
                outputs.append(answer)
                results.append(int(answer == y))
    fingerprint = hashlib.sha256(json.dumps(outputs, separators=(",", ":")).encode()).hexdigest()
    return {"exact": sum(results), "outcomes": results, "generation_sha256": fingerprint}


def assess(root, snapshot, tokenizer, test, trial):
    import torch
    from safetensors.torch import load_file

    grades, weights = {}, {}
    for arm in ARMS:
        paths = [
            root / f"run-bench-{trial['id']}-{i}-{arm}" / f"adapter-{WARMUP + STEPS + 1:012d}"
            for i in range(REPEATS)
        ]
        hashes = [digest(p / "adapter_model.safetensors") for p in paths]
        if len(set(hashes)) != 1:
            raise ValueError("non-repeatable adapter export within an arm")
        values = load_file(paths[0] / "adapter_model.safetensors")
        weights[arm] = torch.cat([values[k].flatten().float() for k in sorted(values)])
        if weights[arm].numel() != trial["environment"]["trainable"]:
            raise ValueError("incomplete Qwen3 adapter")
        grades[arm] = dict(hashes=hashes, **evaluate(snapshot, tokenizer, test, paths[0]))
    relative = torch.linalg.vector_norm(
        weights["hematrain"] - weights["standard"]
    ) / torch.linalg.vector_norm(weights["standard"])
    return dict(relative_l2=relative.item(), grades=grades)


def verify(receipt, layout):
    fingerprint, rows, used, packed = EXPECTED[layout]
    if not (
        receipt["layout"] == layout
        and receipt["model"] == MODEL
        and receipt["revision"] == REVISION
        and receipt["banking_revision"] == banking.REVISION
        and receipt["model_files"] == DIGESTS
        and receipt["data_sha256"] == fingerprint
        and receipt["seed"] == 42
        and receipt["steps_to_grade"] == WARMUP + STEPS + 1
    ):
        raise ValueError("unexpected Qwen3 workload")
    trial = receipt["trial"]
    env = trial["environment"]
    shape = receipt["positions"]
    if not (
        trial["switch"] == "prefix_sharing"
        and trial["hosts"] == 1
        and trial["micro_batch"] == BATCH // 2
        and env["runtime"] == "0.1.0rc2"
        and env["backend"] == "gloo"
        and env["strategy"] == "ddp"
        and env["world"] == 2
        and env["device"] == "cpu"
        and env["dtype"] == "float32"
        and env["mode"] == "sft"
        and env["gradient_compression"] == "none"
        and env["trainable"] == 28 * 8 * (1024 + 2048 + 1024 + 1024)
        and env["total"] == 597196800
        and len(env["workload"]) == 64
        and env["global_batch"] == BATCH
        and shape == dict(rows=rows, effective=used, packed=packed, tokens=394)
    ):
        raise ValueError("unexpected Qwen3 worker or token counts")
    runs = trial["runs"]
    if len(runs["hematrain"]) != REPEATS or paired_rates(runs, "standard") != trial["paired"]:
        raise ValueError("incomplete Qwen3 trials")
    for i, (a, b) in enumerate(zip(runs["hematrain"], runs["standard"], strict=True), 1):
        validate_pair(a, b, i, baseline="standard")
        if a["prefix_sharing"] is not True or b["prefix_sharing"] is not False:
            raise ValueError("incorrect Qwen3 arm settings")
        for r in (a, b):
            if not (
                r["timer"] == "synchronized_rank_max"
                and r["retain_rollout_weights"] is False
                and 0 < r["seconds"] < r["launch_seconds"] < math.inf
                and r["tokens"] == shape["tokens"]
                and r["global_batch"] == BATCH
                and r["tokens_per_second"] == r["tokens"] / r["seconds"]
                and r["steps"] == STEPS
                and r["warmup"] == WARMUP
                and r["samples"] == BATCH * STEPS
                and r["peak_rss_bytes"] > 0
                and r["peak_cuda_bytes"] == 0
            ):
                raise ValueError("invalid Qwen3 timing")
    if median(launch_ratios(runs)) != trial["launch_ratio"]:
        raise ValueError("invalid Qwen3 wall timing")
    for k in ARMS:
        grade = receipt["grades"][k]
        if not (
            len(grade["hashes"]) == REPEATS
            and len(set(grade["hashes"])) == 1
            and all(
                len(h) == 64 and all(c in "0123456789abcdef" for c in h)
                for h in (grade["hashes"][0], grade["generation_sha256"])
            )
            and len(grade["outcomes"]) == 160
            and all(x in (0, 1) for x in grade["outcomes"])
            and grade["exact"] == sum(grade["outcomes"])
        ):
            raise ValueError("invalid Qwen3 evaluation")
    if not 0 <= receipt["relative_l2"] <= 1e-3:
        raise ValueError("Qwen3 adapters disagree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--banking77", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", choices=("instruction", "query"), required=True)
    args = parser.parse_args()
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(1)
    snapshot = args.model
    if any(digest(snapshot / k) != v for k, v in DIGESTS.items()):
        raise ValueError("expected the pinned Qwen3 snapshot")
    root = args.out
    data = root / "sft"
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    train, _, test = banking.load(args.banking77)
    train = list(records(tokenizer, train, args.layout))
    test = list(records(tokenizer, test, args.layout))
    for r in train + test:
        lengths = [len(tokenizer.encode(v, add_special_tokens=False)) for v in r.values()]
        if sum(lengths) + 1 > LENGTH:
            raise ValueError("truncated training or grading input")
    root.mkdir()
    data.mkdir()
    with (data / "train.jsonl").open("x") as stream:
        for r in train:
            print(json.dumps(r), file=stream)
    shape = positions(data, tokenizer)
    print(args.layout, shape, flush=True)
    job = dict(
        cluster=dict(
            nodes=[dict(host="local", address="127.0.0.1")],
            workers=2,
            target_nodes=1,
            min_nodes=1,
            global_batch=BATCH,
            micro_batch=BATCH // 2,
            retries=0,
            port=29864,
        ),
        train=dict(
            data=str(data),
            model=str(snapshot),
            output=str(root / "run"),
            steps=WARMUP + STEPS + 1,
            max_length=LENGTH,
            seed=42,
            lr=0.0001,
            async_checkpoint=True,
        ),
    )
    write_new(root / "job.json", job)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.fleet",
            str(root / "job.json"),
            "--switch",
            "prefix_sharing",
            "--repeats",
            str(REPEATS),
            "--warmup",
            str(WARMUP),
            "--steps",
            str(STEPS),
            "--report",
            str(root / "paired.json"),
        ],
        check=True,
    )
    trial = json.loads((root / "paired.json").read_text())
    result = dict(
        model=MODEL,
        revision=REVISION,
        model_files=DIGESTS,
        seed=42,
        banking_revision=banking.REVISION,
        layout=args.layout,
        positions=shape,
        data_sha256=digest(data / "train.jsonl"),
        steps_to_grade=WARMUP + STEPS + 1,
        trial=trial,
        **assess(root, snapshot, tokenizer, test, trial),
    )
    verify(result, args.layout)
    write_new(root / ("qwen-" + args.layout + ".json"), result)
    print(result["relative_l2"], [result["grades"][arm]["exact"] for arm in ARMS])


if __name__ == "__main__":
    main()

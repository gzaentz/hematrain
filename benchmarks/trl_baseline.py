"""TRL SFT baseline and local paired DDP benchmark workers."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

# Keep the command local and prevent telemetry before importing HF libraries.
if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from datasets import IterableDataset as HuggingFaceStream
from torch.utils.data import DataLoader, IterableDataset
from transformers import TrainerCallback
from transformers.trainer_callback import PrinterCallback
from trl import SFTConfig, SFTTrainer

from hematrain.data import BatchStream, JsonlDataset


class StreamBatches(IterableDataset):
    """Yield the native stream's global batches as ordered microbatches."""

    def __init__(self, stream: BatchStream, global_batch: int, micro_batch: int, rank=0, world_size=1):
        super().__init__()
        self.stream = stream
        self.global_batch = global_batch
        self.micro_batch = micro_batch
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return (len(self.stream.dataset) // self.global_batch) * (
            self.global_batch // (self.micro_batch * self.world_size)
        )

    def __iter__(self):
        if self.world_size > 1:
            # Match HemaTrain's per-rank collation, including padding and the
            # globally dropped tail. No second Accelerate sampler is applied.
            batches = self.stream.batches(
                epoch=self.epoch, rank=self.rank, world_size=self.world_size, drop_last=True
            )
            try:
                for _ in range(len(self)):
                    batch = next(batches)
                    labels = batch["labels"].clone()
                    labels[:, 0] = -100
                    yield {
                        "input_ids": batch["input_ids"],
                        "attention_mask": batch["attention_mask"],
                        "labels": labels,
                    }
            finally:
                batches.close()
            return
        batches = self.stream.batches(epoch=self.epoch, drop_last=True)
        try:
            for batch in batches:
                for start in range(0, self.global_batch, self.micro_batch):
                    stop = start + self.micro_batch
                    labels = batch["labels"][start:stop].clone()
                    # The first label has no preceding logit and never contributes to NLL.
                    labels[:, 0] = -100
                    yield {
                        "input_ids": batch["input_ids"][start:stop],
                        "attention_mask": batch["attention_mask"][start:stop],
                        "labels": labels,
                    }
        finally:
            batches.close()


class EpochLoader(DataLoader):
    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)


class StreamSFTTrainer(SFTTrainer):
    """Preserve stream order and avoid a second sampler or padding pass."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        result = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        self.measurements.observe(result[0] if return_outputs else result, labels)
        return result

    def get_train_dataloader(self):
        # Each rank already receives its own stream; do not shard it again.
        return EpochLoader(self.batches, batch_size=None, num_workers=0, collate_fn=lambda batch: batch)


class PairedSFTTrainer(StreamSFTTrainer):
    """Normalize over all valid targets in the accumulated global update."""

    loss_is_scaled_for_ga = True

    def _get_num_items_in_batch(self, batch_samples, device):
        count = sum(batch["labels"][:, 1:].ne(-100).sum() for batch in batch_samples)
        count = torch.as_tensor(count, device=device)
        dist.all_reduce(count)
        if not count.item():
            raise ValueError("no target tokens in this update")
        return count


class SharedLossSFTTrainer(PairedSFTTrainer):
    """Training-loop comparison only. Bypasses TRL's fused head and its metrics."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        from hematrain.training import supervised_loss

        if return_outputs or num_items_in_batch is None or not self.args.average_tokens_across_devices:
            raise ValueError("shared loss requires the global target count during paired training")
        nll = supervised_loss(model, inputs, inputs["input_ids"].device)
        loss = nll * (dist.get_world_size() / num_items_in_batch)
        self.measurements.observe(loss, inputs["labels"])
        return loss


class Measurements:
    def __init__(self):
        self.samples = 0
        self.tokens = None
        self.step_loss = None
        self.losses = []
        self.warmup_losses = []

    def observe(self, loss, labels):
        targets = labels[:, 1:]
        count = targets.ne(-100).sum().detach()
        self.tokens = count if self.tokens is None else self.tokens + count
        self.samples += labels.shape[0]
        detached = loss.detach()
        self.step_loss = detached if self.step_loss is None else self.step_loss + detached

    def end_step(self):
        self.losses.append(self.step_loss)
        self.step_loss = None

    def reset_counts(self):
        self.warmup_losses, self.losses = self.losses, []
        self.samples = 0
        self.tokens = None


class TimingCallback(TrainerCallback):
    def __init__(self, measurements: Measurements, warmup: int, steps: int, cuda: bool, paired=False):
        self.measurements = measurements
        self.warmup = warmup
        self.steps = steps
        self.cuda = cuda
        self.paired = paired
        self.started = None
        self.seconds = None

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()
        if self.paired:
            dist.barrier()

    def on_train_begin(self, args, state, control, **kwargs):
        if self.warmup == 0:
            self.sync()
            self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        self.measurements.end_step()
        if state.global_step == self.warmup:
            self.sync()
            self.measurements.reset_counts()
            self.started = time.perf_counter()
        if state.global_step == self.warmup + self.steps:
            self.sync()
            self.seconds = time.perf_counter() - self.started


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes. Linux reports KiB.
    return int(value if sys.platform == "darwin" else value * 1024)


def run_baseline(
    cfg, cluster: dict, warmup: int, *, model_loader=None, paired=False, shared_loss=False
) -> dict:
    """Train for warmup + cfg.steps updates and report measured steady-state work."""
    if cfg.mode != "sft":
        raise ValueError("TRL baseline requires mode='sft'")
    if shared_loss and not paired:
        raise ValueError("shared loss requires the paired training loop")
    if cfg.device not in ("cpu", "cuda") or cfg.dtype not in ("float32", "bfloat16"):
        raise ValueError("unsupported device or dtype")
    world = dist.get_world_size() if paired and dist.is_initialized() else 1
    rank = dist.get_rank() if paired and dist.is_initialized() else 0
    if paired and (world != 2 or cfg.device != "cpu"):
        raise ValueError("paired baseline requires two initialized CPU ranks")
    if not paired and int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("TRL baseline supports one process only")
    if cfg.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("CUDA baseline requires exactly one visible CUDA device")
    global_batch = cluster["global_batch"]
    micro_batch = cluster["micro_batch"]
    if (
        isinstance(global_batch, bool)
        or isinstance(micro_batch, bool)
        or not isinstance(global_batch, int)
        or not isinstance(micro_batch, int)
        or micro_batch < 1
        or global_batch < 1
        or global_batch % (micro_batch * world)
    ):
        raise ValueError("global_batch must be a positive multiple of micro_batch")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0 or cfg.steps < 1:
        raise ValueError("warmup must be nonnegative and steps must be positive")

    if model_loader is None:
        from hematrain.model import load

        model_loader = load

    model, tokenizer = model_loader(cfg)
    accumulation = global_batch // (micro_batch * world)
    measurements = Measurements()
    timer = TimingCallback(measurements, warmup, cfg.steps, cfg.device == "cuda", paired=paired)

    with (
        JsonlDataset(cfg.data, cfg.shards) as dataset,
        tempfile.TemporaryDirectory(prefix="trl-baseline-") as output,
    ):
        if len(dataset) < global_batch:
            raise ValueError("dataset must contain at least one full global batch")
        stream = BatchStream(
            dataset,
            tokenizer,
            mode="sft",
            max_length=cfg.max_length,
            batch_size=micro_batch if paired else global_batch,
            seed=cfg.seed,
            prefetch=cfg.prefetch,
        )
        train_data = StreamBatches(stream, global_batch, micro_batch, rank, world)
        args = SFTConfig(
            output_dir=output,
            use_cpu=cfg.device == "cpu",
            bf16=cfg.dtype == "bfloat16",
            fp16=False,
            per_device_train_batch_size=micro_batch,
            gradient_accumulation_steps=accumulation,
            max_steps=warmup + cfg.steps,
            learning_rate=cfg.lr,
            weight_decay=0.0,
            lr_scheduler_type="constant",
            warmup_steps=0,
            max_grad_norm=cfg.clip,
            save_strategy="no",
            logging_strategy="no",
            eval_strategy="no",
            report_to="none",
            disable_tqdm=True,
            seed=cfg.seed,
            data_seed=cfg.seed,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            activation_checkpointing=False,
            average_tokens_across_devices=paired,
            ddp_find_unused_parameters=False if paired else None,
            ddp_broadcast_buffers=False if paired else None,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=cfg.max_length,
            packing=False,
            padding_free=False,
        )
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=0.0
        )
        trainer_type = PairedSFTTrainer if paired else StreamSFTTrainer
        if shared_loss:
            trainer_type = SharedLossSFTTrainer
        trainer = trainer_type(
            model=model,
            args=args,
            train_dataset=HuggingFaceStream.from_generator(train_data.__iter__),
            processing_class=tokenizer,
            callbacks=[timer],
            optimizers=(optimizer, None),
        )
        trainer.measurements = measurements
        trainer.batches = train_data
        trainer.remove_callback(PrinterCallback)
        if cfg.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        trainer.train()

    if timer.seconds is None or measurements.tokens is None or len(measurements.losses) != cfg.steps:
        raise RuntimeError("training stopped before the measurement window completed")
    if len(measurements.warmup_losses) != warmup:
        raise RuntimeError("incomplete warmup loss trace")
    losses = torch.stack(measurements.warmup_losses + measurements.losses)
    if paired:
        if not isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel):
            raise RuntimeError("TRL did not use DistributedDataParallel")
        counts = torch.tensor([measurements.samples, measurements.tokens.item()], dtype=torch.int64)
        dist.all_reduce(counts)
        samples, tokens = map(int, counts.tolist())
        dist.all_reduce(losses)
        losses /= world
    else:
        tokens = int(measurements.tokens.item())
        samples = measurements.samples
    seconds = timer.seconds
    return {
        "loss_implementation": "hematrain" if isinstance(trainer, SharedLossSFTTrainer) else "trl",
        "updates": trainer.state.global_step,
        "steps": cfg.steps,
        "seconds": seconds,
        "samples": samples,
        "tokens": tokens,
        "tokens_per_second": tokens / seconds,
        "samples_per_second": samples / seconds,
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if cfg.device == "cuda" else 0,
        "final_loss": float(losses[-1].item()),
        "warmup_losses": losses[:warmup].tolist(),
        "losses": losses[warmup:].tolist(),
        "global_batch": global_batch,
        "warmup": warmup,
    }


def paired_worker(job, rank, port, listen_fd, report, warmup, shared_loss):
    """Join a pre-bound loopback rendezvous. Only rank zero receives the descriptor."""
    from hematrain import distributed
    from hematrain.config import Train

    cfg = Train.parse(job["train"])
    if cfg.device != "cpu" or job["cluster"]["workers"] != 2 or rank not in (0, 1):
        raise ValueError("paired workers require exactly two local CPU ranks")
    torch.set_num_threads(1)
    plan = {"nodes": [{"host": "local", "address": "127.0.0.1"}], "workers": 2, "world": 2, "port": port}
    if rank == 0:
        if listen_fd is None:
            raise ValueError("rank zero requires the pre-bound loopback socket")

        def take_bound_socket(host, requested_port):
            if host != "127.0.0.1" or requested_port != port:
                raise ValueError("unexpected rendezvous address")
            return listen_fd

        distributed.listen_fd = take_bound_socket
    distributed.connect(cfg, plan, slot=0, local_rank=rank)
    try:
        result = run_baseline(cfg, job["cluster"], warmup, paired=True, shared_loss=shared_loss)
        if not all(math.isfinite(result[key]) for key in ("seconds", "final_loss")):
            raise ValueError("nonfinite benchmark result")
        result["rank"] = rank
        report.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="JSON job file")
    parser.add_argument("--report", type=Path, help="write the JSON report to this path")
    parser.add_argument("--warmup", type=int, default=2, help="unmeasured optimizer updates")
    parser.add_argument("--paired-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shared-loss", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--listen-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    from hematrain.config import Train

    with args.job.open(encoding="utf-8") as file:
        job = json.load(file)
    if args.paired_worker:
        if args.report is None or args.rank is None or args.port is None:
            parser.error("paired worker requires report, rank and port")
        paired_worker(
            job, args.rank, args.port, args.listen_fd, args.report, args.warmup, args.shared_loss
        )
        return
    if args.shared_loss:
        parser.error("shared loss requires paired workers")
    cfg = Train.parse(job["train"])
    report = run_baseline(cfg, job["cluster"], args.warmup)
    rendered = json.dumps(report, sort_keys=True, allow_nan=False)
    if args.report:
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

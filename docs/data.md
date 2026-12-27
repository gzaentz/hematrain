# Streaming data

`JsonlDataset` indexes explicitly named JSONL shards below a trusted directory.
It reads the files sequentially once to hash their bytes and record offsets.
Text is read and parsed only when a record is requested. Input is UTF-8 JSON,
exactly one object per line. Blank and whitespace-only lines are errors.
A final newline is optional. Shard order and names are part of the fingerprint.
Empty shards are allowed. The combined dataset must fill at least one global batch.

```python
from contextlib import closing
from hematrain.data import BatchStream, JsonlDataset

with JsonlDataset("/data", ["train/part-000.jsonl", "train/part-001.jsonl"]) as data:
    stream = BatchStream(data, tokenizer, mode="sft", max_length=2048, batch_size=4, seed=17, prefetch=2)
    print(data.fingerprint)
    with closing(
        stream.batches(epoch=0, cursor=0, rank=rank, world_size=world_size, drop_last=True)
    ) as batches:
        for batch in batches:
            # Pass only model inputs to the model.
            inputs = {k: batch[k] for k in ("input_ids", "attention_mask", "labels")}
            # Save batch["next_cursor"] after the corresponding optimizer step
            # is committed and every rank has completed the same global batch.
```

## Records and tensors

SFT accepts either `{"text": "..." }` or `{"prompt": "...", "response": "..."}`.
Text is encoded with an optional BOS and a required EOS. Text is right-truncated
to fit and all real tokens are labels. Prompt and response are encoded separately,
without automatic special tokens. This means token boundaries can differ from
encoding their concatenation. The response is right-truncated if needed, reserving
one context token and EOS. The prompt is then left-truncated to fit, retaining
BOS when at least two context slots remain. Prompt and padding labels are -100.
SFT uses right padding. The model must perform the usual causal label shift.

GRPO accepts `{"prompt": "...", "answer": "..."}`. Prompts are left-truncated
to `max_length`, retaining an inserted BOS when there is room. GRPO uses left
padding and returns `answers` as a list of strings in batch order. It does not
append EOS to prompts. Set the generation budget separately from `max_length`.

Both modes return CPU `torch.long` tensors named `input_ids` and
`attention_mask`, padded to the longest example in the local batch. Padding uses
`pad_token_id` or falls back to `eos_token_id`. The tokenizer must implement
`encode(text, add_special_tokens=False) -> list[int]` and expose the relevant
token IDs. BOS is optional. SFT requires EOS and a maximum length of at least
three. Empty encoded text or response fails with the shard and line number.
A prompt must encode to at least one token including any inserted BOS.

## Order, checkpoints, and distributed execution

Each epoch uses a deterministic, keyed permutation of global example indices.
Its output depends on dataset order, seed, and epoch. The mapping is computed
on demand, with no in-memory permutation. A batch includes `positions` and
`next_cursor`. Each position is an offset into the shuffled epoch.
At a given cursor, rank `r` takes positions `cursor+r`,
`cursor+r+world_size`, and so on. A global batch covers at most
`batch_size * world_size` positions.

Checkpoint the epoch and the shared `next_cursor` after a completed optimizer
step and agreement across ranks. With gradient accumulation, save the cursor
only once all contributing microbatches are committed. Restore the dataset
fingerprint, seed, epoch, cursor, tokenizer identity and preprocessing settings.
Reject mismatches before resuming. The fingerprint covers shard names, order
and bytes. It does not cover tokenizer files, training configuration or code.

The cursor is independent of world size. After a world-size change, resume
from that exact cursor. The next group starts there even when the cursor is
not divisible by the new global batch size. `drop_last=True` discards the
final group if it is smaller than a full global batch. On exhaustion, advance
the epoch and reset the cursor to zero. The discarded tail is not carried into
the next epoch. Changing world size or batch size can therefore change which
tail is dropped. With `drop_last=False`, the last group can produce different
numbers of examples or no batch on some ranks. Synchronous DDP should use
`drop_last=True` unless the caller explicitly handles uneven inputs.

## Native indexing and the training loop

The local launcher passes its own executable to the worker. On SSH peers,
install a matching executable named `hematrain` on the remote PATH. The
worker streams each shard once to `hematrain index` while hashing the same
bytes. Its child receives an empty environment and no shard path. The
Blood routine is limited to standard I/O and produces an initial zero and
exclusive record ends, encoded as little-endian unsigned 64-bit offsets.
The parent spools offsets in a temporary file, then reads them into memory.
Without the executable the worker uses equivalent Python indexing.

The [effect tests](../tests/test_effects.py) compile temporary variants that try
to open a file, create a socket, read an environment variable or access the
process service. Blood must reject each variant at the indexer's call site.
These tests cover the routine's declared services. The Python tokenizer and
the rest of the native executable have their own privileges.

The reader caches at most 16 file descriptors, opens them relative to the
trusted root, and uses positional reads with metadata checks. Indexes are
rebuilt on each rank at startup. This imposes a full data scan on every
restart. Local read-only replicas avoid simultaneous remote scans.

The launcher freezes the global training batch even when the world changes.
Each rank consumes its strided positions across the same global window,
and the trainer discards a shared incomplete epoch tail. An update is
never resumed halfway through accumulation. DiLoCo commits only complete
outer windows. One epoch must contain at least one full global batch.

## Resource and safety limits

Indexing requires one 64-bit offset per record plus a small amount of per-shard
metadata. It reads all bytes at startup to compute the fingerprint, so this
implementation is suitable when that index and startup scan fit the deployment.
No text corpus or full shuffle order is kept in memory. The default
`max_line_bytes` is 8 MiB including the line terminator. Lower it for untrusted
or small-record corpora. Tokenization can temporarily use memory proportional
to the current records and tokenizer output.

`prefetch=0` is synchronous. A positive value uses one thread to tokenize
up to `prefetch` batches ahead of the current batch. The thread runs the
caller-supplied tokenizer, which must be trusted and safe to call from that
thread. The generator's `close()` waits for any active work and cancels queued
work. Close the generator before closing the dataset, including on early exit.
A tokenizer that hangs cannot be interrupted by this thread mechanism.

Shard paths must be relative and cannot contain symlinks or parent traversal.
Directory-relative opens anchored to the root reject symlink components and
nonregular files. The root path and its ancestors must be trusted. The reader
checks file identity, size and timestamps before and after reads to catch
ordinary modifications. If only the metadata change time moves, the reader
reopens the anchored path and checks its full SHA-256 against the original
digest before accepting another record. This also catches a same-size edit
whose modification time was restored. Keep shards immutable during training. These checks do
not provide OS isolation or protect against a privileged writer. Platforms
without the required POSIX open flags are rejected.

## API references

- [Hugging Face tokenizer encode](https://huggingface.co/docs/transformers/main_classes/tokenizer#transformers.PreTrainedTokenizer.encode)
  documents the special-token option and list output.
- [Python directory-relative file opens](https://docs.python.org/3/library/os.html#os.open)
  and [open flags](https://docs.python.org/3/library/os.html#os.O_NOFOLLOW)
  describe the file primitives used here.
- [Python thread pools](https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.ThreadPoolExecutor)
  document executor shutdown and cancellation behavior.
- [Python JSON decoding](https://docs.python.org/3/library/json.html#json.loads)
  documents the hooks used to reject duplicate keys and nonfinite values.

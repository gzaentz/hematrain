# Shared-filesystem checkpoints

**Upgrading from RC1.** The worker version is part of the run fingerprint. Finish or recover an existing run with its matching worker and launcher. Use the resulting verified adapter as `train.adapter` with RC2 and a new output directory. This starts a new optimizer, data cursor and random stream. Changing prefix sharing, gathered weight retention, its memory budget or gradient compression also requires a fresh output. Never remove a fingerprint check to reuse incompatible state.

`hematrain.checkpoint` publishes atomic adapter-only checkpoints.
The module has no process-group dependency. Use a dedicated shared POSIX
directory with working advisory `flock`, atomic same-filesystem directory
renames, and durable file and directory `fsync`. Test these semantics on the
actual mount before relying on crash durability. Object stores and filesystems
without these guarantees are unsupported.

## Trainer behavior

For exact replay, keep the identical worker wheel, hardware, library builds and layout. Compare the wheel SHA-256 on every host. The run fingerprint checks the runtime version, so it cannot distinguish two local builds from different commits using the same version. In particular, do not mix earlier development wheels with the packaged RC2 Linux worker. A change to CPU projection layout can change floating-point rounding.

HemaTrain fingerprints the model, tokenizer snapshot, initial adapter, dataset,
training settings, runtime versions and global batch. The active world size is
deliberately excluded. Its global cursor stores the epoch and consumed position.
Rank zero holds the output lease for the entire attempt. Every rank verifies
that lease and checks agreement on the inputs, latest step, cursor and verified payload digest. A
checkpoint includes LoRA weights, optimizer state, rank RNG states and progress.
FSDP2 gathers only trainable tensors and their moments. On resize the trainer
reshards restored tensors and derives new per-rank seeds. For a changed
DiLoCo replica layout, see [inner state semantics](diloco.md#recovery-semantics).

With `train.async_checkpoint=true`, rank zero takes an owned CPU copy at the
boundary, then writes and checks the snapshot on a single background thread.
GPU transfers and collectives still occur synchronously. At most one write
is outstanding. A new save waits for the prior write. A write failure
propagates to the training process. The last step flushes all writes and
publishes synchronously before adapter export. Budget CPU RAM for this copy.

A metrics row can have `checkpoint_requested=true` while `committed=false`.
Only `durable_step` is an acknowledged recovery point at the time of the
row. On restart the store checks the actual published directories, so a
durable save can be discovered even when the worker died before logging it.
Metrics are append-only observations and may contain replayed steps.

The final `adapter-NNNNNNNNNNNN` directory is a standalone PEFT adapter.
Resume from the separate checkpoint store. It includes a checked manifest and a base identity.
A warm start reads these weights with a fresh optimizer. If the destination
already exists, a retry verifies its contents and refuses to replace them.

### Exports on NFS

A published adapter must never replace a prior directory. HemaTrain first tries
an atomic no-replace rename. A filesystem such as NFS may reject this operation.
In that case it syncs the prepared sibling directory and creates a relative
symbolic link at the final name. The destination has to be absent. The reader
checks the link name, step, sibling location, complete file manifest, base and
adapter identity. Retain the hidden `.export-STEP-ID` target. To move an adapter
elsewhere, copy the resolved directory including `hematrain.json`. An interrupted
export may leave an unreferenced generation. A lost reply after link creation
must not result in the removal of its target.

The controller requires a working cross-machine lock. A newly launched job
refuses a competing lease immediately. During an automatic restart, it waits
a bounded time for a previous server lease to expire and never steals a lock.
For the test NFSv4.2 mount we used a synchronous server export, no client-only
locking, `lookupcache=none` and `actimeo=0`. These choices favor visibility
over metadata performance. Verify the effect of [client mount options](https://man7.org/linux/man-pages/man5/nfs.5.html)
and [network lock semantics](https://man7.org/linux/man-pages/man2/flock.2.html)
on the actual storage service. The server must survive worker loss.

## Library contract

```python
from hematrain.checkpoint import CheckpointStore, fingerprint_run

# Use immutable revisions and include every setting affecting compatibility.
fingerprint = fingerprint_run(
    {
        "base_model_revision": base_revision,
        "adapter_config": adapter_config,
        "optimizer_config": optimizer_config,
        "dataset_revision": dataset_revision,
        "global_batch": global_batch,
        "seed": seed,
    }
)
store = CheckpointStore(checkpoint_dir, run_fingerprint=fingerprint, keep_last=3)

# All ranks participate in the caller's state gathering and barriers.
# Only rank zero calls save, after an optimizer step has completed.
if rank == 0:
    store.save(
        rank=rank,
        step=global_step,
        data_cursor={"epoch": epoch, "position": position},
        adapter_state=full_adapter_state,
        optimizer_state=full_optimizer_state,
        rng_states=all_rank_rng_states,
        training_state={"scheduler": scheduler_state},
    )

# Coordinate recovery across ranks in the caller.
state = store.load_latest_or_none()  # None only if no checkpoint was published
```

`save` returns the published directory. It snapshots tensors onto CPU and
accepts plain tensors, finite Python scalars, strings, None, dictionaries with
string or integer keys, lists, and tuples. Adapter state must be a nonempty
string-to-tensor dictionary. Convert NumPy RNG arrays and custom objects into
tensors or primitive values before saving. The data cursor must be JSON.
Gather RNG state for every rank and restore it on the corresponding rank.
Include scaler, scheduler, accumulation and sampler state in `training_state`
when needed. Checkpoint only at a safe optimizer-step boundary, or include
all partial accumulation state explicitly.

The caller must gather a full adapter state and a compatible full optimizer
state on rank zero. For FSDP, the gathering and redistribution APIs depend
on the FSDP version and wrapping strategy. All required ranks must participate
in collectives, even if only rank zero writes. Do not pass sharded or
distributed tensor objects. Coordinate save success or failure across ranks
before continuing, and restore model, optimizer, RNG and data position using
the matching distributed APIs. This module cannot verify the completeness of
the caller's gathered states or enforce that the adapter excludes base weights.

## Publication and recovery

An exclusive lock serializes writers and retention. The writer creates a
private staging directory, writes and syncs the payload and a manifest
containing its size and SHA-256, syncs the directory, renames it atomically,
then syncs the root. A save error after rename can mean publication succeeded.
Inspect recovery before retrying. A run identity is established before the
first checkpoint. A different fingerprint is rejected. Fingerprints detect
configuration mismatches and accidental mixing. They are not authentication.

Readers hold a shared lock and scan published checkpoints newest first,
verifying the manifest, size, and digest before `torch.load(weights_only=True)`.
Corrupt copies are skipped with a warning. `load_latest()` raises
`CheckpointError` when no copy exists. `load_latest_or_none()` returns `None`
for an uninitialized or empty store and raises when published copies are all
invalid. A different run raises `CheckpointMismatch`. A replacement for a
corrupt step is allowed after recovery, provided it is newer than the latest
valid step. A valid checkpoint cannot be overwritten.

Retention keeps the newest `keep_last` digest-valid copies. Cleanup only removes
recognized directories with matching ownership metadata and known regular files.
Unexpected files, links, or damaged ownership metadata are preserved for manual
inspection. Thus disk usage can exceed the retention target after damage or
foreign files. Abandoned owned staging directories are removed on the next save.
Keep the root private to the training service. Digests detect accidental damage
and do not protect against an attacker who can alter the directory.
`weights_only=True` reduces deserialization risk but does not make untrusted
files safe or prevent resource exhaustion.

## PyTorch references

- [Serialization semantics and weights-only security](https://docs.pytorch.org/docs/stable/notes/serialization.html)
- [torch.load and map_location](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
- [FSDP full optimizer state and redistribution](https://docs.pytorch.org/docs/stable/fsdp.html)
- [FSDP2 checkpoint tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [CUDA RNG state collection](https://docs.pytorch.org/docs/stable/generated/torch.cuda.get_rng_state_all.html)

"""Keep FSDP2 weights gathered during a no-grad rollout only."""

from contextlib import contextmanager

import torch
from torch.distributed.fsdp import FSDPModule


@contextmanager
def retain_for_decode(model):
    """Retain gathered weights until the rollout ends, then restore sharding.

    ``model`` is the root returned by ``distributed.wrap``, whose FSDP units
    all use ``reshard_after_forward=True``. Non-FSDP models need no changes.
    The context is for inference before any adapter swap or backward. A failed
    forward requires an FSDP iteration reset, which discards pending gradients.
    Retaining the entire model requires enough device memory for its gathered
    parameters in addition to the rollout cache.
    """
    if not isinstance(model, FSDPModule):
        yield
        return

    # reshard() is non-recursive, unlike set_reshard_after_forward().
    units = [module for module in model.modules() if isinstance(module, FSDPModule)]
    try:
        model.set_reshard_after_forward(False)
        with torch.no_grad():
            yield
    except BaseException:
        # A failed forward can leave FSDP in FORWARD state, where reshard()
        # alone may be a no-op. The public reset also clears iteration hooks.
        model.reset_iter_state()
        raise
    finally:
        model.set_reshard_after_forward(True)
        for unit in units:
            unit.reshard()

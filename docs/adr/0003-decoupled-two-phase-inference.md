# Inference is split into predict and evaluate, persisting predictions

Full-domain inference writes its reconstructed predictions to a zarr store on
the NAS (phase 1, `inference_predict.py`), and metrics and plots are computed
from that store in a separate pass (phase 2, `eval_from_zarr.py`). The one-pass
path is CPU-bound — spatial reconstruction and accumulator fan-out dominate,
leaving the GPUs near idle — so the model forward was being re-paid every time
we wanted to change a plot or add a metric. Persisting the predictions once
makes phase 2 cheap and re-runnable, and leaves the predictions themselves
available for work we haven't thought of yet.

## Consequences

The storage is substantial and deliberate: roughly 107 MB per timestep for
Napoli, about 7.2 TB for the five-city test set and an estimated 36 TB for a
full-timestep run. This is affordable only because the datasets moved to the NAS
on 2026-07-31; it would not have fit on scratch. Exceedance channels dominate
that volume and must be stored rather than recomputed, because the survival
function is nonlinear and so does not commute with the Hann blending used to
reconstruct overlapping patches.

`inference_eval.py` is kept as the one-pass path and is byte-identical to the
two-phase result on a single device, which is what makes the split safe to
trust. Two invariants hold it together: phase 1 writes each timestep at its
global slot so DDP ranks write disjoint chunks of one shared store, and phase 2
iterates each rank's slots contiguously and in increasing order, because some
accumulators use order-dependent reservoirs.

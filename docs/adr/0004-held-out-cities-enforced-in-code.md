# The held-out city split is enforced in code, not by convention

_Where the guard runs: see the 2026-10-15 amendment at the end. The enforcement stands; the city list below (Bologna, Venezia-Mestre, Roma) is
superseded — now Roma, Pescara, Torino per ADR 0012 — and the
"epistemic uncertainty is future work" no are superseded by ADR 0012 and ADR 0008._

`src/utils/cee_protocol.py` refuses at runtime to let a held-out city (Bologna,
Venezia-Mestre, Roma) enter training, validation, calibration or model
selection, and hashes the declared split into the provenance written alongside
predictions. The split is the load-bearing claim of the paper — spatial
generalization to cities the model has never seen — and it is exactly the kind
of thing a hurried config edit breaks silently and unrecoverably, months before
anyone notices. A convention in a document cannot fail a job; this can.

## Consequences

The module holds policy, not model logic, and states the explicit no-s as
firmly as the yes-s: no observations exist for this work, Dortmund is not
evidence for Italian Mediterranean-summer performance, epistemic uncertainty is
future work, and the Student-t scale is surrogate residual uncertainty rather
than total physical uncertainty. Each of those is a claim a reader might
otherwise assume in our favour.

Enforcement is only as good as the names it compares. The guard originally used
exact string matching against `Venezia-Mestre`, while the data layer writes
`Venezia_Mestre` and inference addresses the same city as `Venezia` — so the one
spelling it caught was the one no downstream config produces. City names are now
normalized before comparison, and the guard deliberately over-catches (matching
a held-out city's separator-free form and first token too): wrongly blocking a
city costs a rename, wrongly admitting one contaminates the evidence silently.

## Amendment (2026-10-15, issue #19): where the guard actually runs

The text above said the split was refused "at runtime" in training. It was not:
`scripts/train.py` never called the guard, and in the ERA5-Land pipeline the
protocol was checked but the development overrides of `train_emulator.py`
(`--train-cities`, `--val-cities`, `--*-years`) replaced its cities and years
unchecked, so `--train-cities ROMA` trained on a held-out city in silence. The
enforcement points are now, and only, these:

- **Every fitting stage of the emulator goes through `stage_split`**
  (`src/era5land/sampling.py`): training and validation data
  (`train_emulator.py`) and the frozen frame (`fit_era5land_frame.py`). It validates
  the protocol, and in a fitting stage (train, val) it refuses an override that
  names a held-out city, in any spelling, or a test year (2022-23): the temporal
  test split is evidence too. Development runs that narrow the protocol
  (Trento 2018) stay possible. Tests: `tests/unit/test_era5land_sampling.py`.
- **Legacy inference** (`inference_predict.py`) validates the protocol and stamps
  its hash into the store only when `cee_config` returns one, i.e. the protocol is
  enabled and names the run's tag. `production.yaml` is dormant until the new model
  exists, so today a v3 run is checked only with `cee=legacy_v3_dist_studentt`.
  The emulator has no inference entry point yet; when it does, it must call
  `assert_inference_city`.
- **The legacy `scripts/train.py` is deliberately not guarded.** It trains the v3
  zarr pipeline, whose split (Pescara and Torino in training) the current protocol
  would reject; it no longer trains the paper's model. A future entry point that
  fits anything for the paper must take its cities and years from `stage_split`.
- Calibration and model selection have no code yet; when they do, the same rule.

# Epistemic uncertainty: deep ensemble primary, MC dropout and the bottleneck SDE as comparator arms

The emulator must report an epistemic spread that demonstrably grows on inputs
unlike training. The primary mechanism is a **deep ensemble** (M independent
members, one per GPU under the 4-GPU cap; M fixed after the store's measured
epoch cost, provisionally 4), because it has the strongest empirical record of
growing under distribution shift. Two **comparator arms** are trained and judged
on the same criteria: **MC dropout** (dropout kept active at inference, on the
same architecture) and the **bottleneck SDE** (a separate model, not an ensemble
of SDE models, so each mechanism is assessed on its own). The SDE is kept because
it performed well in the user's earlier work; nothing guarantees a priori that its
noise is epistemic rather than learned latent aleatoric variability, which is
exactly what the criteria test.

## Pre-registered criteria

A mechanism's spread counts as epistemic only if it passes both:

1. **Monotone along the ladder of unseenness**: in-sample → held-out reanalysis
   cities → forecast cities (retrain plan §6).
2. **Spread-error skill on held-out cities**: the epistemic spread ranks pixel-hour
   absolute error beyond what the aleatoric scale already explains (rejection
   curve: discarding the most uncertain pixels lowers MAE).

Criterion 1 alone is satisfied by noise that grows with distance from training
without knowing where the model is wrong. A failure on either is reported as such.

## Considered options

- **Evidential heads**: one forward pass, but poorly calibrated as epistemic in the
  literature; rejected.
- **SDE + MC dropout only** (the retrain plan's choice): kept as arms, demoted from
  primary because neither has the ensemble's evidence under shift.

## Amendment (2026-10-13): M = 4, checked after training

**M = 4**, one member per GPU under the 4-GPU cap, so the ensemble trains in parallel in
about one day (measured: ~38 patches/s per member on one L40S, ≈ 24 h for 50 epochs of
65,536 samples). The literature's default is one higher: Lakshminarayanan et al. (2017)
recommend M = 5 ("Recommended default values are M=5", §2.4, Algorithm 1) and report that
"Ensembles, even for M=5, significantly improve uncertainty quality in all the cases"
(§4); their ImageNet sweep (Fig. 4, M = 1 to 10) keeps improving up to M = 10. Ovadia et
al. (2019) find deep ensembles the most robust method under dataset shift, with about
five members. Neither gives a saturation point for our setting, so M = 4 is a cost
choice, not a literature value, and it is checked:

- **Subset check, free after training:** members are exchangeable, so both pre-registered
  criteria are recomputed on every subset of 2, 3 and 4 members. If the epistemic spread
  and its spread-error skill have stabilized by 3-4 members, M = 4 stands and the paper
  reports the curve; if they still move at 4, members are added (a fifth costs one more
  GPU-day).
- The two comparator arms (MC dropout, bottleneck SDE) are one model each, so the full
  programme is about 6 GPU-days.

Sources:
- B. Lakshminarayanan, A. Pritzel, C. Blundell, "Simple and Scalable Predictive
  Uncertainty Estimation using Deep Ensembles", NeurIPS 2017, arXiv:1612.01474
  (read: https://ar5iv.labs.arxiv.org/html/1612.01474).
- Y. Ovadia et al., "Can you trust your model's uncertainty? Evaluating predictive
  uncertainty under dataset shift", NeurIPS 2019, arXiv:1906.02530
  (https://papers.nips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html;
  ensemble-size statement from the authors' summary,
  https://research.google/blog/can-you-trust-your-models-uncertainty/ — the paper itself
  was not read for it).

## Amendment (2026-10-15): verdict rules, two axes, comparators defined (ADR 0017)

Before any training, after a simulated pre-submission review found the criteria unable
to decide without rules: criterion 1 is evaluated along **two axes** (place: training
cities' test years against held-out cities in the same years; forcing: the same city and
valid hours under ERA5-Land and forecast forcing), not along one ladder, because the
forecast rung changes forcing and place together and is not "further" than the held-out
cities on any measure. The statistic, strata, bootstrap, verdict rules (all three
held-out cities; at least 5 aligned cycles per city on the forcing axis), the definitions
of the MC-dropout and SDE arms, and the comparison of the epistemic spread with the
**residual scale** (no longer "aleatoric", ADR 0009) are in ADR 0017, tagged
`preregistration-2026-10-15b`.

## Amendment (2026-11-03): learning rate 1.5e-4, the four members retrained

The first ensemble (`ens_fc_v1`, launched 2026-11-02, lr 3e-4, members = seeds 0-3, one
per GPU) lost member 3: its training loss jumped at step 16531 (epoch 4: 0.41 → 9 within
two steps), it recovered only to validation MAE ~0.55 °C, and at step ~47,300 (epoch 11)
it collapsed to a constant predictor (val MAE 5.9, RMSE 7.3, σ ≈ 6.9 °C, bias ≈ 0) for the
remaining 31 epochs. Members 0-2, same code, were healthy (val MAE 0.09 at epoch 43).

Diagnosis (2026-11-03; replay harness and outputs in
`<work>/logs/ensemble_fc_v1_20261102/debug_member3/`): replaying
epoch 4 from `member_3/checkpoints/epoch=3-step=16384.ckpt` (weights, AdamW and scheduler
state, the same batches) reproduces the logged losses to the last digit (9.019 at step
16539). The damage needs the two consecutive updates 16529 and 16530 (either alone
leaves the loss ≤ 0.61; both make every following batch 2.6-4.8); it is spread over the
large 512-channel bottleneck and decoder tensors, which moved 6-9 % of their norm in two
steps, with no single tensor carrying it. Falsified: bf16 (fp32 replay identical), the
FiLM layers (reverting all 48 conditioning tensors changes nothing), gradient clipping
(without it the replay breaks earlier, step 16409). Confirmed: lr 1.5e-4 (×0.5) and
9e-5 (×0.3) replay the same 400 steps with no jump.

Commands (from the repository root; `<work>/logs/ensemble_fc_v1_20261102/debug_member3/`):

```bash
H=<work>/logs/ensemble_fc_v1_20261102/debug_member3
CUDA_VISIBLE_DEVICES=3 uv run python $H/replay.py --out $H/run1.json          # 220 steps, RED at 16531
CUDA_VISIBLE_DEVICES=3 uv run python $H/replay.py --steps 160 --save-at 16529 --save-batches 6 \
    --out $H/pre16529.json                                                     # state before 16529
CUDA_VISIBLE_DEVICES=3 uv run python $H/probe.py                              # ~7 s, 4.844 at 16531
CUDA_VISIBLE_DEVICES=3 uv run python $H/minimise.py                           # batch vs update
CUDA_VISIBLE_DEVICES=3 uv run python $H/which_param.py                        # tensors moved, reverts
CUDA_VISIBLE_DEVICES=3 uv run python $H/hypotheses.py                         # bf16, FiLM, clip, lr
for c in "--lr-scale 0.3" "--lr-scale 0.5" "--clip 0"; do
    CUDA_VISIBLE_DEVICES=3 uv run python $H/replay.py --steps 400 $c; done    # GREEN, GREEN, RED
```

`run1.json` holds every replayed step (loss, Huber, NLL, pre-clip gradient norm, ν, cities,
times). The `pre16529.state.pt` the probes read is written by the second command into the
scratchpad path hard-coded in `probe.py` (`D`); edit `D` before rerunning elsewhere.

Decision (user, 2026-11-03): **lr 1.5e-4** for every member, and **all four retrained**
with it, since members must share one recipe to be exchangeable (the M-subset check above
treats them so). `ens_fc_v1` members 0-2 are kept as a reference at 3e-4, not as members.
Two guards come with the retraining (`src/era5land/guards.py`): a run whose validation
MAE stays above 1.5 × its best for two consecutive epochs is stopped, tagged `diverged`,
marked FAILED and not registered (on `ens_fc_v1` this fires at epoch 5 for member 3 and
never for members 0-2, whose worst ratio was 1.24); and `last.ckpt` is written every
epoch (it was written only with a new top-3 checkpoint, so member 3's stayed at epoch 3).

Correction (2026-11-04): the first version of the second guard (a separate
`ModelCheckpoint(save_top_k=0, save_last=True)`) wrote `last.ckpt` only at the end of
training, not every epoch. Lightning writes `last.ckpt` only when the same callback saved
a checkpoint in that epoch (`lightning/pytorch/callbacks/model_checkpoint.py:494-497`, 2.6.1),
and with `save_top_k=0` it never does; the only write left is `on_train_end` (`:535`).
Seen on `ens_fc_v2`: at epoch 48 members 0-2 had no `last.ckpt`, member 3's was written
one second after its last epoch (11:43:37). The test then in place checked the file only
after a completed run, so it could not tell the two apart. Fixed with an unmonitored
top-1 checkpoint named `last` (`training.fit_member`), tested on a run killed in epoch 4
with no new top-3 save since epoch 2 (`last.ckpt` at step 8). The `ens_fc_v2` members
completed their 50 epochs, so they are unaffected.

The change was decided on training batches and on the 2021 validation curves only; no
test year and no held-out city entered it (ADR 0017, "Development runs").

## Outcome of the subset check (2026-11-06, issue #41)

Run on `ens_fc_v2` as promised above, every subset of 2, 3 and 4 members scored as an
ensemble of its own on the ADR 0017 sample (daytime; numbers, commands and sources in
`docs/research/ens_fc_v2_evaluation/README.md`, "The M = 4 check on member subsets"):

- **Criterion 1 has stabilized.** R_c is 1.051/0.893/1.363 (Roma/Pescara/Torino) on average
  for pairs, triples and the four alike; Pescara is below 1 in all 11 subsets. The mean
  spread grows with M only as the small-sample bias of an SD, c₄(M): pair/four 0.866 =
  c₄(2)/c₄(4), triple/four 0.962 = c₄(3)/c₄(4).
- **The spread-error skill still moves at 4.** Criterion 2's gap is −0.0059/−0.0111/−0.0097 °C
  for pairs, −0.0040/−0.0058/−0.0071 for triples and −0.0031/−0.0038/−0.0057 for the four;
  every subset fails. By the rule above, members would be added.
- **Exploratory:** a line of the gap on 1/(M − 1) extrapolates to −0.0020/−0.0004/−0.0043 °C
  as M → ∞: closer to 0, not above it in Roma and Torino.

Whether to add members is decided with the revision of ADR 0017 (wayfinder map #39), since
criterion 2 also compares the spread against a σ that sits at its floor on 79-93 % of
pixel-hours (ADR 0017, outcome, criterion 2's secondaries). Any change is post hoc.

## Amendment (2026-11-07): the comparator arms are trained before the revision

The two comparator arms are trained and scored now, before the revision of ADR 0017
(map #39), with the members' recipe and seed 0. The reading of their outcome was fixed
before any comparator checkpoint existed: ADR 0017, amendment of 2026-11-07, tag
`comparators-reading-2026-11-07` (issue #45).

### Outcome of the comparator arms (2026-11-11, issue #45)

The SDE's spread collapsed: 0.7 % of the ensemble's. MC dropout's spread does not, but it
fails criterion 2 as the ensemble does. Following ADR 0017's reading of 2026-11-07, as
applied by the user's decision of 2026-11-11, the deep ensemble stays the primary mechanism,
and criterion 2's failure is attributed to its reference. Details: ADR 0017, "The comparator
arms (2026-11-11)".

## Amendment (2026-11-11): second round of comparator arms, decided, not built

Decided with the user on 2026-11-11 (grilling after #45), as input to the revision of
ADR 0017 (issue #46, map #39). Post hoc: chosen after the outcome of `mcdrop_fc_v2` and
`sde_fc_v2`, and the paper says so. Literature and code read for it, with sections and lines:
`docs/research/stochastic_comparators_literature.md`. This replaces, for the second round,
the bottleneck SDE that ADR 0017 ("Comparators") defines; ADR 0017 is amended when #46 is
registered.

- **Purpose.** The comparators serve the paper's methodological comparison: is the result
  the mechanism's? The deep ensemble stays the delivered model. They are compared at their
  own cost, declared, with no equal-budget arm.
- **Order.** Revision first (#46): σ_min is lowered, because at 0.2 °C σ sits at its floor on
  79-93 % of pixel-hours, above the errors there, so criterion 2 compared the spread with a
  softplus residue (ADR 0017, outcome, criterion 2's secondaries; issue #40;
  `docs/research/ens_fc_v2_evaluation/README.md`). The value is fixed in #46, of the order of
  0.01-0.02 °C (the targets are int16 at 0.01 °C). Then the four members are retrained on the
  new recipe on GPUs 0-3, then the comparators; the phases do not overlap, and each heavy phase
  is launched only after the user agrees. Criterion 2 keeps its registered form; its secondary
  "spread within σ classes" (`protocol.spread_within_scale_classes`) becomes a pre-registered
  secondary of the revision.
- **Arms** (separate from the `*_fc_v2` arms, which stay as reported), seed 0 so that
  `compare_arms.py` pairs each with member 0 of the new ensemble; a diverging arm is relaunched
  once with seed 1, declared, as in ADR 0017's amendment of 2026-11-07:
  - **MC dropout, p = 0.1**, retrained on the new recipe, as the reference dropout arm.
  - **Concrete dropout** (Gal et al. 2017), N counted per pixel, following the authors' setup
    for dense prediction (their expression is ambiguous, note §3). Expected, not decided: the
    learned p shrinks toward 0 with this much data, and that outcome is reported as is. The
    element-wise or spatial (channel) variant is still to be chosen in #46.
  - **SDE U-Net** (Monaco et al. 2025, *Comput. Geosci.* 205, 105992, co-authored by this
    repository's author; code `simone7monaco/probabilistic-rainprediction@0a5ac32`) in place of
    the bottleneck block. Where the paper is silent the code is followed: a per-pixel g at every
    encoder level computed from the network input, noise inside each encoder block (σ = 0.5,
    Δt = 4/depth with depth counted as the code counts it, input plus encoder levels), g trained
    by its own BCE (0 on training inputs, 1 on perturbed ones), F and G updated alternately on
    every batch with two optimizers at the same learning rate. Declared deviations: the
    perturbed inputs are physically plausible (statics swapped between training cities,
    meteorology beyond the training range, patches mixed), the same in training and
    validation, instead of white noise (1σ in the code's training step, 2σ in its validation
    step); F's loss is the members' (Huber + Student-t NLL); the shared learning rate is the
    members' 1.5e-4, not the code's 1e-4; 16 samples at inference, not 10. Diagnostic, not
    criterion: mean g per level on training inputs, perturbed inputs, training cities 2022-23
    and held-out cities.
- **Dropped.** A KL prior on the diffusion. No principled formulation exists: fitted by
  likelihood the diffusion goes to zero (Li et al. 2020 §5, Xu et al. 2022 §2.1), and where
  a KL is principled, prior and posterior share the diffusion (fixed in Xu, a learned prior
  parameter in Li) and the KL acts on the drift. Our reading, not the sources': this is also
  why `sde_fc_v2` collapsed.
- **Still open, in #46:** the value of σ_min; the concrete-dropout variant; the recipe of the
  perturbed inputs; the reading table of these arms, to be tagged before any checkpoint exists
  (a collapse threshold relative to the new ensemble's spread, one arm collapsed and the others
  not, arms that disagree, the reading of the g diagnostic); and #46's other options
  (city-bagging, larger M, criterion 1 conditioned on distance), not discussed here.

## Amendment (2026-11-11, second): the open items of the second round, decided in #46

These close the items left open above, in the grilling of issue #46. All of them are post
hoc. The full text, which this list only points to, is ADR 0017's amendment of 2026-11-11:

- **σ_min:** 0.01 °C, for members and comparators alike (not built yet: `emulator.py` still
  has 0.2).
- **M:** 4 for the delivered ensemble; the subset check is redone on the new ensemble.
- **City-bagging:** not in the delivered ensemble; a leave-one-city-out (LOCO) ensemble,
  M = 5, is an exploratory arm, delivered only under ADR 0017's delivery rule.
- **Concrete dropout:** the spatial (per-channel) variant.
- **SDE U-Net perturbed inputs:** three families, calibrated in distance from the training
  data; "mixed patches" dropped.
- **Reading table:** in ADR 0017.

Phases, unchanged: the four members first, then the comparators and LOCO (8 runs, two
rounds on GPUs 0-3). No phases overlap, and each is launched only on the user's go-ahead.

## Amendment (2026-11-15): StableAdamW at β2 0.99, after two members of `ens_fc_v3` diverged (issue #49)

`ens_fc_v3` (σ_min 0.01 °C, lr 1.5e-4, AdamW β2 0.999) lost members 2 and 3 to the divergence
guard, at epochs 8 and 20; members 0 and 1 finished (val MAE 0.104 / 0.102 °C). An exact replay
from the last good checkpoints puts both jumps in the AdamW runaway of nearly dormant deep
tensors: Adam's √v ≈ 2.6e-7 on a 512×1024 decoder shortcut, gradients of tens of √v sustained
for about ten steps, |m|/√v growing from 0.1 to 4.5, then median and σ collapse together. Not
bf16, not ν, no pixel near the 0.01 floor; the signature matches `ens_fc_v1` member 3. The
literature names the mechanism the "stuck-in-the-past scenario" (Wortsman, Dettmers et al.
2023, arXiv 2304.13013, §3.4; Adafactor §5). Facts and harness:
`docs/research/ens_fc_v3_divergence/README.md`; literature:
`docs/research/adam_instability_literature.md`.

**Decision (user, 2026-11-15):** the members are trained with **StableAdamW** (the paper's
Algorithm 2 with App. E.2's floor: each tensor's learning rate divided by max(1, RMS_t),
RMS_t = √mean(g_t²/max(û_t, ε²)), weight decay at the clipped rate) at **β2 = 0.99**, ε 1e-8
(unchanged), lr 1.5e-4 and global gradient clipping at 1.0 (unchanged). `src/era5land/optim.py`;
`EmulatorModule(betas=, eps=, update_clipping=)`, recorded in the checkpoint and as `train.*` in
MLflow; `update_clipping=False` with `betas=(0.9, 0.999)` is the old recipe. Training logs
`train/update_rms_max`, the largest RMS_t over the steps since the logger's last write (every
20): on the replay of member 3 the per-step value was 1.2-7.2 on the normal steps before, 11.8 at 82649, mostly 11-26 after (4.7 and 5.1 at 82651 and 82653) and rising 14.0 → 26.4 over 82655-82658, before the jump at 82659
(`probe4.txt`), the paper's App. D precursor.
All four members are retrained with the same recipe, as the user decided; the run name
`ens_fc_v4` is the implementer's. Since the recipe changed, `ens_fc_v3` members 0-1 are kept as
a record, not as members.

**What is not known.** A replay cannot rank a remedy: from the state before the jump, every
single change avoids it within 24 steps. Whether StableAdamW lowers the divergence rate is
measured only by the retraining; the guard still stops a member that diverges. Whether σ_min
0.01 made the runaway more frequent (v1 1/4, v2 0/4, v3 2/4) is open. Cost measured on one
L40S: 23.8 ms per optimizer step against AdamW's 8.2 (a Python loop over tensors, not torch's
`foreach`), about +3.5 % of a training step (0.445 s: 4096 steps in 30:21,
`<work>/logs/ens_fc_v3_20261111/member_0.log`).

### Outcome of `ens_fc_v4` (2026-11-17, issue #49)

All four members (seeds 0-3, GPUs 0-3, commit `21818b5`) finished 50 epochs on 2026-11-16
between 16:38 and 16:52 (`<work>/logs/ens_fc_v4_20261115/launcher.log`,
exit 0); none was stopped by the guard. Validation MAE at epoch 49: 0.104, 0.102, 0.099,
0.099 °C (`emulator_runs/ens_fc_v4/member_*/validation/val_metric_history.csv`), against 0.104
and 0.102 for `ens_fc_v3` members 0-1. Largest val/mae over its running best: 1.22, 1.56, 1.41,
1.23 (epochs 14, 7, 7, 26), the larger two single epochs at epoch 7 (member 1: running best 0.209
at epoch 4 → 0.327 at epoch 7 → 0.206 at epoch 8), recovered the next epoch; `ens_fc_v3`'s jumps went 0.21 → 0.77 and 0.16 → 0.70 and did not recover. From
epoch 2 on, `train/update_rms_max` had a median of 3.5-3.6 and never exceeded 9.8 (member 3 of
`ens_fc_v3`'s replay reached 12-26 before its jump). Four of four is what AdamW also gave on
`ens_fc_v2`, so this shows the recipe trains cleanly, not that it lowers the divergence rate.
`ens_fc_v4` is a candidate for the protocol's ensemble: by the user's decision of 2026-11-17 the
protocol runs wait for issue #57 (the median loss below), which fixes the delivered recipe.

**Median quality fell with σ_min 0.01, not with the optimizer.** `ens_fc_v2` (σ_min 0.2, AdamW)
ended at val MAE 0.086-0.087 °C (`emulator_runs/ens_fc_v2/member_*/validation/val_metric_history.csv`);
`ens_fc_v3` (σ_min 0.01, AdamW) members 0-1 at 0.104 and 0.102, `ens_fc_v4` (σ_min 0.01,
StableAdamW) at 0.099-0.104: about +15-20 %. A reading, not checked: at σ_min 0.01 the scale head's
NLL gradient reaches the shared trunk on most pixels (at 0.2 σ sat at the floor on 79-93 % of
pixel-hours, where it passed almost none), so the trunk serves the median less. Not decided.

## Amendment (2026-11-22): the members weigh the NLL 0.1, after the median lost 15-20 % at σ_min 0.01 (issue #57)

**Why.** `ens_fc_v4` (σ_min 0.01) ended at val MAE 0.099-0.104 °C against `ens_fc_v2`'s
0.086-0.087 (σ_min 0.2; outcome of 2026-11-17 above). Late checkpoints, no training
(`docs/research/issue57_trunk_gradients/`): at σ_min 0.01 the Student-t NLL sets the shared
trunk's Adam second moment, so Huber's part of each trunk step taken falls to 0.10-0.18 of
`ens_fc_v2`'s (0.05-0.09 against 0.48-0.50, 16 checkpoints from epoch 41, both optimizers). The
two gradients are near-orthogonal per batch, not opposed; the global clip is not a separate cause.

**Arms**, seed 0, 50 epochs, criteria fixed before training (#57 comment of 2026-11-17): mean val
MAE over epochs 39-49 ≤ the same-code σ_min 0.2 control + 0.003 °C, and single-member σ discard
gain / mean error ≥ 0.19 (`protocol.scale_discard_gain`, `scripts/scale_ranking.py`; v2 m0 and
v4 m0 both 0.214, `docs/research/issue57_scale_ranking/`). Results (`docs/research/issue57_arms/`):

| arm | val MAE 39-49 | σ gain / error |
|---|---|---|
| control: shared head, σ_min 0.2 | 0.0902 | 0.213 |
| separate scale head on detached decoder features, σ_min 0.01, seeds 0/1 | 0.0852 / 0.0866 | 0.202 / 0.198 |
| shared head, σ_min 0.01, λ_nll 0.1 | 0.0842 | 0.218 |

All three remedies pass; the control reproduces `ens_fc_v2`. The criteria do not separate the
separate head from λ 0.1 (0.0010, inside the separate head's seed spread of 0.0014).

**Decision (user, 2026-11-21): λ_nll = 0.1, shared head, σ_min 0.01**, everything else as
`ens_fc_v4` (StableAdamW β2 0.99, lr 1.5e-4, 50 epochs). Recommended over the separate head, and accepted, because it
changes one loss weight, not the architecture or the checkpoint layout, and ranks errors by σ a
little better (0.218 against 0.198-0.202). All four members retrained as **`ens_fc_v5`** (commit `7a2020f`, seeds 0-3), each
held to the same two criteria. **Outcome (2026-11-22, `docs/research/ens_fc_v5_acceptance/`):**
all four pass — val MAE 39-49 0.0842-0.0861 °C, σ gain / error 0.216-0.220, 80 % coverage
0.784-0.789; member 0 reproduces the trial arm exactly. `ens_fc_v5` replaces `ens_fc_v4` as the
candidate ensemble; `ens_fc_v4` is kept as a record. `EmulatorModule(lambda_nll=)` and
`train_emulator.py --lambda-nll` default to 0.1 since this amendment; `ens_fc_v1`-`v4` recorded
1.0 in their hparams and rebuild with it (`tests/integration/test_emulator_checkpoints.py`). The
separate head stays available (`--scale-head separate`), not used.

**What is not known.** Why the remedies beat the σ_min 0.2 control by 0.004-0.006 °C: the
criteria asked only that the gap close, against one control seed. Huber's share of the trunk step
is 0.34 at λ 0.1 against 0.58 for the control, so that share alone does not set the MAE.

## Amendment (2026-11-26): the second round as built, on Leonardo, with a hardware control (issue #56)

Before any checkpoint of these arms exists. Full text in ADR 0017, amendment of 2026-11-26 (tag
`preregistration-2026-11-26`); this list only points to it.

- **Perturbed inputs of the SDE U-Net:** family 2 alone (T2M, RH, wind, LW, UHI shifted by
  k = 2.07 frame σ, one sign per sample); families 1 and 3 dropped by the calibration rule, so g
  cannot see static novelty by construction (`docs/research/issue56_perturbations/README.md`).
- **SDE U-Net readings:** g reads the conditioning through its own FiLM blocks (forced: family 2
  changes only the conditioning, so a g blind to it could not learn), one noise injection per
  encoder level, the whole batch real plus the same batch perturbed in each G step, F and G each
  with the members' optimizer.
- **Concrete dropout readings:** N = 3,352,952,169,792, one p per residual block, no weight decay
  on the p logits, 30 passes.
- **Hardware:** the nine runs (MC dropout, concrete dropout, SDE U-Net, 5 LOCO members, and a
  control) are trained on CINECA Leonardo (one A100 each), not in two rounds on GPUs 0-3;
  `ens_fc_v5` was trained on L40S. The control, `ens_fc_v5` member 0 retrained on Leonardo,
  measures the machine's effect, which is reported beside every arm-vs-ensemble comparison.

## Note (2026-12-04): an exploratory SDE U-Net with a real left-out city as novelty (issue #62)

After the second round, whose SDE U-Net g sat at its floor or at 0 on every real input (#56 step
4), an exploratory arm is declared in ADR 0017's note of 2026-12-04: `sdeloco_fc_v5`, five SDE
U-Nets, each with F trained on four training cities. Its g reads only the spatial input and is
trained against 0 on the seen cities and a distance-graded label on the left-out one. It is post
hoc, outside the second round's reading table and thesis (b), and never the delivered model.

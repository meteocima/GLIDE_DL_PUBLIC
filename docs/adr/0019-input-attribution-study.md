# Input attribution: group Shapley per pixel, aggregated by morphological class

*Decided with the user 2026-10-26 (grilling, questions 1-7 of the attribution round),
completed 2026-12-16 (issue #23, §16-24). Exploratory, not part of ADR 0017's confirmatory
protocol; its expectations are written and tagged before any attribution is computed.*

The user needs to know which inputs the emulator relies on, for which output, and where
in the city: in open fields, street canyons, under tree canopies, by water. No published
study does this for a street-scale Tmrt/UTCI emulator (`docs/research/
attribution_literature.md`: Briegel et al. 2023/2025 emulate SOLWEIG with no attribution;
Wang et al. 2026 apply SHAP to SOLWEIG UTCI on subzone aggregates with a tabular model).
The legacy `src/utils/feature_importance.py` stratified by whole patch (a 256-px patch,
~770 m, classified by its mean SVF or building density), which mixes canyon and park in
one label. Decisions:

1. **Outputs explained**: the median UTCI and the residual scale σ, primary; exceedance
   probability at 32 and 38 °C, secondary; the ensemble's epistemic spread, after the
   ensemble exists.
2. **Per pixel**: attributions are computed for every output pixel and aggregated over
   the pixels sharing a condition, wherever they sit in a patch (the dense-output
   aggregation of Vinogradova et al. 2020).
3. **Two nested families of classes**: WUDAPT Local Climate Zones (`LCZ.tif`, already in
   every city's statics, unused by GLIDE-SOL; neighbourhood scale, comparable with the
   urban-climate literature) and street-scale physical classes derived from the inputs
   (open field, street canyon, under canopy, water, against a wall, courtyard), so a
   result reads "canyon within LCZ 2". Thresholds are fixed in the tagged expectations
   file, before computing.
4. **Physical input groups, not single channels.** The channels are strongly correlated
   (12 wind coefficients, shadow at t/t−1/t−2, wall height and aspect, the lags of the
   conditioning); removing or permuting one alone builds inputs no city has, which
   inflates correlated features (Hooker, Mentch, Zhou 2021). About nine static groups
   (buildings, trees, landuse, local wind, height offset to the forcing cell, SVF,
   current shadow, shadow memory) and nine conditioning groups (temperature, humidity,
   pressure, shortwave, longwave, wind, UHI, solar geometry, day-level terms); single
   channels only inside a group, where a question needs it.
5. **Main method: group Shapley values by permutation sampling.** With ~18 players each
   evaluation is one forward pass with some groups replaced by a reference, and it
   returns the attribution of every output pixel at once; ~50 orderings × 18 groups ≈ 900
   forward passes per patch. Additive (the groups sum to prediction minus reference) and
   it yields pairwise interactions (shadow × shortwave). Controls: integrated / expected
   gradients on a subset (agreement across methods; note gradient methods are blind to
   zero inputs, Mamalakis et al. 2022, and the shadow code is zero at night); retraining
   without 2-3 key groups (SVF, shadow memory, conditioning lags), the only test of
   whether a group is *needed* rather than *used*; the randomization sanity check
   (Adebayo et al. 2018). KernelSHAP on single channels is rejected as costlier and less
   exact (Chen et al. 2023).
6. **Population**: ADR 0017's evaluation sample (fixed positions, held-out cities and the
   training cities' test years); daytime primary, night and hot hours secondary.
7. **Expectations before results**: a file of physical expectations (e.g. by day in a
   canyon the current shadow dominates; at night longwave and UHI; under canopy trees
   outweigh buildings; in an open field shortwave and wind), with the class thresholds,
   committed and tagged before the first attribution is computed. The paper reports which
   held and which did not.

Decided in the second round (2026-10-26, questions 8-11):

8. **Reference input: values from other pixels and hours of the sample**, averaged over
   many draws (a marginal, expected-gradients-style reference): the attribution answers
   "how much does knowing this group's true value move the output, against a typical
   value". It stays on plausible inputs. A physical-absence reference (no buildings, no
   trees, open sky) is used only for targeted questions, switching linked groups off
   together (trees with the vegetation shadow) so the input stays consistent. The frame
   mean is not used: no real pixel looks like it.
9. **Ensemble: each of the four members attributed separately**; the paper reports the
   mean and the agreement across members, and calls an attribution the members disagree
   on not robust.
10. **New cities in the third axis by rule, not by choice** (recorded in ADR 0018).
11. **Class thresholds are measured, then decided**: a draft (open field: SVF ≥ 0.85, no
    tree, not water, no wall within 10 m; canyon: urban landuse, SVF < 0.5, buildings on
    two opposite sides within ~20 m; under canopy: tree > 2 m; water: landuse 3; against
    a wall: within 3 m of one; courtyard: enclosed by buildings on every side) is measured
    on the 8 cities, with the pixel fraction per class and city, and agreed with the user
    before it is tagged with the expectations.

Third round (2026-10-26, questions 12-15, prototype on branch
`prototype/morphology-classes`, page https://claude.ai/artifact/CbUQCqpxayXDhWrbgkT3hk):

12. **Water split**: *inland water* (landuse 3 within 100 m of a building) and *sea and
    open water* (the rest: 29-52 % of the domain at Pescara, Venezia, Napoli, Palermo),
    the latter reported apart.
13. **Courtyards kept** although rare (0.0-0.7 % of non-roof pixels), reported only where
    a minimum pixel count is reached (count to be fixed with the expectations).
14. **Urban open space** added: urban landuse, not a canyon, SVF from 0.5 to the
    open-field threshold (wide streets, squares). "Other" keeps the rest.
15. **Canyon by aspect ratio**: facing buildings within 20 m and H/W ≥ 0.5, with a *deep
    canyon* subclass at H/W ≥ 1.

Two definitions changed against the data: "against a wall" became *against a building*
(distance to the nearest building pixel ≤ 3 m), because `Walls.tif` also marks terrain
steps (a quarter of Trento's non-roof pixels); "open field" requires no tree, because the
saved SVF includes vegetation (median 0.05 under trees).

The thresholds above are **provisional**: the user reviews them with Andrea Zonato. They
block nothing until the expectations file is tagged, which happens after training and
before the first attribution.

Fourth round (2026-12-16, issue #23, questions 6-16; the model is `ens_fc_v5`, members
at epoch 49, the delivered ensemble — a longer schedule is a later experiment, see below):

16. **Seventeen groups.** Static (8): *buildings* (`building_height`, `walls`,
    `wall_aspect_sin/cos`), *trees*, *landuse* (4 one-hot), *local wind* (12 `windcoeff`),
    *height offset* (`hgt_minus_dem`), *SVF*, *current shadow* (2 bits at t), *shadow
    memory* (4 bits at t−1, t−2). Conditioning (9), each with its four lags: *temperature*
    (T2M), *humidity*, *pressure*, *shortwave*, *longwave*, *wind* (speed and direction),
    *UHI*, *solar geometry* (elevation, azimuth), *day-level terms* (day-mean T2M, day's
    maximum sun elevation, hours since sunrise, day of year). Current versus lagged values
    inside a group is a single-channel question, secondary. Declared limit: a marginal
    reference swaps solar geometry alone, so sun, shadow and shortwave can disagree in the
    composite input (§8 accepts this for every group).
17. **Reference drawn within the stratum** (amends §8): a daytime patch takes its
    references from daytime patch-hours, a night one from night ones, every city of the
    sample pooled; statics come whole from another patch, conditioning from another hour.
    One reference per permutation, permutations in antithetic pairs (an ordering and its
    reverse on the same reference). Otherwise shortwave would win by the day/night contrast
    alone; the question becomes "within the day, what moves the output".
18. **1,536 patches**: 8 per city and UTC hour over the 8 reference cities, from ADR 0017's
    sample (training cities: `test` stage, 2022-23; held-out cities: `held_out`, 2022-23),
    scored on the 128² cores with the coverage weights. 50 antithetic permutations ×
    17 groups ≈ 850 forward passes per patch and member (10.5 ms each, measured on an L40S
    in bf16, batch 16-64): ≈ 15 GPU-h for four members.
19. **Exceedance on the GPU**: P(Y > τ) from a per-member table of `scipy.stats.t.sf`
    on z ∈ [−60, 60], step 1e-3, interpolated linearly (checked against scipy, ≤ 1e-6).
20. **Reported quantities**, per member, class × stratum × output: *share* of a group =
    mean |φ_A| / Σ_B mean |φ_B| over the class's pixels (coverage-weighted); *rank* by
    mean |φ|; *sign* = mean φ. Per-pixel φ are saved (float16) and the classes applied
    afterwards, so a change of class thresholds re-aggregates without recomputing.
21. **Controls**: expected gradients on the same references, 64 (reference, α) draws per
    patch on 256 patches (32 per city), summed per group, agreement with Shapley =
    Spearman of the ranks per class; cascading weight randomization of member 0 (Adebayo
    et al. 2018), output side first, on the same 256 patches, passing if the Spearman with
    the original attribution falls below 0.5 once the heads are randomized.
22. **Retraining ablations on Leonardo**, seed 0, the `ens_fc_v5` recipe, 50 epochs:
    without SVF; without shadow memory; without the conditioning lags (t plus the
    day-level terms, 17 entries instead of 53). Inputs removed (an `drop_inputs`
    hyperparameter), not zeroed. Compared with `ens_fc_v5_leonardo` member 0 (same
    hardware) on mean val MAE over epochs 39-49 and on the `single` arm's daytime MAE per
    class on ADR 0017's `test` stage. A group is *needed* if the MAE worsens by more than
    3 %, above the hardware gap measured in #56 (+1.2-3.5 %). ≈ 480 core-h.
23. **Class thresholds**: the provisional ones of §11-15 are tagged as they stand; Andrea
    Zonato's review has not happened, and any change he asks for later is a declared
    deviation that re-aggregates only. **Minimum per cell** (class × city × stratum): 20
    patches and 5,000 pixels; below it the cell is reported only pooled over cities,
    marked "pooled".
24. **Expectations file** `docs/research/issue23_attribution/expectations.yaml`: the
    thresholds, the minimum, and each expectation as a testable statement (`id, class,
    stratum, output, claim, rationale`; claims "A ranks first", "A > B", share
    comparisons), static groups compared among themselves for spatial questions,
    conditioning groups among themselves for meteorological ones. Outcome rule: *held*
    if true on the mean of the four members **and** in at least three of four members;
    *not robust* if true on the mean but in fewer than three; otherwise *not held*.
    Committed and tagged `attribution-expectations-2026-12-16` before the first
    attribution.

Clarification of 2026-12-16, after the tag and **before any attribution was computed**
(user decision, issue #23, question 17):

25. **E3's `memory_positive`** reads *share(shadow memory) ≥ 1 % among the static groups*.
    The tagged file says "current shadow > shadow memory > 0", but a share is built from
    |φ| and is never negative, so the literal reading is empty; the sign (mean φ > 0) was
    rejected because whether earlier sun warms the sample more than the reference is not
    guaranteed. The 1 % floor says what the expectation meant: the ground's memory weighs.
    Also fixed then, from code review, without changing any claim: a class list (`land`,
    `urban`) is judged on its classes that meet the minimum, as the file's header says, and
    "not evaluated" only when none does.

**Later experiment (not in this study):** members end at epoch 49 because `--epochs` is
50 and the cosine schedule reaches zero there; validation MAE was still falling (member 0:
0.113 at epoch 29, 0.089 at 39, 0.082 at 49) and training Huber matches validation RMSE
(no overfitting), so a longer schedule may help. A one-member 100-epoch run is proposed in
issue #23, after the paper.

## Consequences

The attribution explains the emulator, not GLIDE-SOL's physics; agreement with what
GLIDE-SOL does by construction is evidence the emulator learned the physics, not proof of
the physics. Every number in it comes from the expectations file's thresholds, so changing
a threshold after seeing results voids the comparison for that class.

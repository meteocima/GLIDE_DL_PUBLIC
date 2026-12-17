# UTCI target stays in physical units

Every production run trains against UTCI in degrees Celsius rather than a
per-city z-score (`data.normalize_target: false`, standing since the
`prod_v2_utci_tc_unet` run of 2026-04-07). Normalizing the target per city would
make the emulator's output meaningless on a city whose target statistics we
don't have — which is every held-out city, and the whole point of the
spatial-generalization claim. Keeping physical units means a checkpoint can be
pointed at a new city with no target-side fitting at all, and makes every
downstream quantity — the UTCI thresholds, the Student-t scale, its floor —
physical and directly interpretable.

## Consequences

The loss operates on values around 24 rather than around 0, so head
initialization matters in a way it wouldn't otherwise: the zero-initialized
median head starts ~24 °C away from the data and, under the bounded Huber
gradient, closes that gap at roughly 0.8 °C per epoch. `median_bias_init` exists
to lazily set the head bias to the first batch's mean target, and is required
rather than optional whenever the target is physical.

Note this is necessary but not sufficient for a new city: the *input* side still
carries per-city normalization statistics, and copied constant-feature stats
(notably `meteo_HGT`) can collapse the model's output entirely. Physical targets
remove one obstacle to transfer, not all of them.

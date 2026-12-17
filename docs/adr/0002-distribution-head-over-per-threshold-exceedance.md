# Exceedance is derived from a predictive distribution, not trained per threshold

The model predicts a per-pixel Student-t distribution (median, per-pixel scale,
one global shape parameter) and every exceedance probability is read off its
survival function analytically. The obvious alternative — one trained output
channel per UTCI threshold, supervised with BCE — is not merely untried: it was
built and failed across four successive parametrizations, each with the same
fingerprint, the anchor threshold calibrating while every other channel
collapsed onto it. Deriving exceedance from a distribution removes the
base/delta decomposition those failures lived in, and makes monotonicity in the
threshold exact by construction rather than something to enforce.

## Considered options

- **K-channel monotone exceedance head with BCE** (v1-v4). Cold-anchored
  cumulative softplus welded the channels through a shared base; the
  center-anchored bidirectional rewrite fixed the sharing but not the collapse.
  Unbiased BCE on a rare class has restoring gradient of order the base rate, so
  the extreme thresholds drift on a near-flat plateau.
- **Quantile regression with 19 quantiles.** Abandoned earlier for a related
  reason: pinball loss pulls the spread onto the median, and three tiers of loss
  rebalancing and an explicit anti-collapse floor all failed to stop it.

## Consequences

There is no BCE anywhere in this model and the loss never backprops through the
CDF; the location is detached so the median head trains only via Huber and stays
a byte-for-byte drop-in for the deterministic baseline. The distribution's
parameters are stored in the predictions zarr attrs, so exceedance is
re-derivable at arbitrary thresholds later without the checkpoint. Quantile-only
metrics (PIT, coverage, pinball, CRPS) do not exist for this head by design, and
the inference code gates them off rather than computing something degenerate.

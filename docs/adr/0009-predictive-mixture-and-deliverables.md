# Deliverables come from an ensemble mixture of Student-t distributions; exceedance stays analytic

Extends ADR 0002 to the ensemble. Each member predicts a per-pixel Student-t
(median, scale, global shape); the predictive distribution is their equal-weight
mixture. Per pixel and hour the emulator delivers:

- the **median UTCI** (°C);
- **exceedance** P(UTCI > τ), the mean of the members' analytic survivals — one
  probability integrating both kinds of uncertainty, for the end user;
- the **aleatoric scale** (from the members' scales) and the **epistemic spread**
  (the spread of the members' medians) as two separate fields, for the paper.

Thresholds for training and evaluation are 9, 26, 32, 38, 46 °C; exceedance is
derivable at any threshold. There is still no BCE: it failed across four
parametrizations because the restoring gradient on a rare class is of the order of
its base rate.

**UTCI is the only target, permanently.** Ta, TMRT and WBGT exist in the reference
and are not used, not even as auxiliary targets.

## Deferred: per-threshold isotonic recalibration

If the in-sample reliability diagrams show systematic miscalibration, a monotone
per-threshold correction is fitted on the validation year of the training cities
(never on held-out cities), stored in the checkpoint and applied automatically as
the last inference step — end users never see or run it. It must preserve
P(>τ₁) ≥ P(>τ₂) for τ₁ < τ₂, which per-threshold fits do not guarantee on their
own. Deferred because it is complexity worth adding only if validation shows it is
needed.

## Amendment (2026-10-15): the scale is a residual scale; the median is the mixture's

The member's σ is not aleatoric uncertainty: the reference is deterministic and the
emulator receives almost all its inputs, so σ is mostly approximation error, with a
small irreducible part quantified a priori (ADR 0017). It is delivered as the
**residual scale**, the mean of the members' σ. The delivered **median** is the median of
the equal-weight mixture (where its survival is 0.5), so that it agrees with the
delivered exceedance; the epistemic spread is the standard deviation of the members'
medians (ddof = 1). Details and the verification references in ADR 0017.

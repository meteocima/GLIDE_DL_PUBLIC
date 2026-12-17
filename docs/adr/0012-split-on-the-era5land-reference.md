# Split on the new reference: corners re-measured on ERA5-Land, year-blocked time

**Spatial.** Training: Napoli, Palermo, **Bologna**, Trento, Venezia-Mestre. Held
out of every stage of fitting: Roma, Pescara, **Torino**. The principle is ADR
0006's — corners in training, interior held out, because a held-out city that
extrapolates measures extrapolation, not generalization — but the corners were
re-measured on the new forcing, and they moved.

ADR 0006's split (Roma, Bologna, Pescara held out) was first adopted here with a
reservation, since its bracketing was measured on VHR-REA_IT. Re-measured on the
ERA5-Land point plus morphology (15 axes, `scripts/measure_split_bracketing.py`),
Bologna is the hot, dry corner: T2M p95 32.5 °C against a training maximum of
30.4 (+2.05 K), mean RH 63.8% against a minimum of 67.4 — outside on the hot tail,
exactly where the 38 and 46 °C thresholds sit. Roma overshot T2M p95 by +1.08 K.
That split left 5 of 45 held-out cells outside, worst at 0.57 of the training span.

Of the 20 splits with Trento and Venezia-Mestre fixed in training (C(6,3)), holding out
Roma, Pescara and Torino is the best: 3 cells outside, all morphological and small
(Torino building fraction +0.31 span; Pescara building fraction −0.18 and height
−0.16), and every forcing axis bracketed. The next best are the old split (5,
0.57) and Napoli-for-Bologna (5, worst 1.77 on water fraction).

The measurement is marginal and per axis over 8 cities, one ERA5-Land point each:
support for the claim, not a guarantee.

**Temporal**, within training cities: train 2013-2020, validate 2021, test
2022-2023. Year blocks remove the leakage that day-level contiguous splits leave
through autocorrelation between adjacent days, and make the in-sample test a real
extrapolation in time.

## Consequences

Forecast cycle counts below are the number of cycle directories under
`<forecast archive>/runs/{City}/` on 2026-10-12.

The "forcing effect alone" cell of the measurement matrix (city seen in training,
WRF forcing) shrinks from 35 forecast cycles (Torino 21, Napoli 10, Palermo 4) to
16 (Napoli 10, Palermo 4, Bologna 2). All three held-out cities have forecast
cycles (Roma 11, Torino 21, Pescara 2), so their forcing effect stays recoverable
by subtraction against their reanalysis city effect.

Supersedes ADR 0006's city list and the held-out list in ADR 0004; enforced by
`src/utils/cee_protocol.py` and `configs/cee/production.yaml`.

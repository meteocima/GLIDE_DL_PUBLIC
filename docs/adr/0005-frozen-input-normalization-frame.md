# Input standardization uses one frozen frame, shipped with the checkpoint

Statistics for every model input are fitted once over the training cities and
travel with the weights, instead of being fitted per city from that city's own
record.

The per-city scheme asked the model to read each city's meteorology as an
anomaly against that city's own climatology while emitting UTCI in absolute
degrees. Nothing in the 19 input channels carried absolute climatological
information, so the conversion had to come from somewhere — and the only
candidate was the static morphology, which identifies each training city
uniquely. The evidence that it did is that the compensation is near-perfect
where it was learned and absent where it was not: Trento's climatology is
4.32 K below the training average, a model reading z-scores without compensating
would over-predict by +4.78 °C, and the observed bias is +0.068 °C. On the three
cities held out of fitting the bias is 3-6x larger and changes sign between
them.

Freezing the frame removes the fingerprint's reason to exist rather than
penalising it: the absolute information is in the inputs, so identifying the city
stops paying.

It is also the only option that makes running a new city well-posed. A forecast
cycle is 48 hours long, so a per-city climatology cannot be fitted even in
principle — the old scheme did not make forecast deployment expensive, it made
it impossible.

## Consequences

The frame is part of the checkpoint and cannot be changed without retraining, so
a mistake in it is a mistake in every downstream number. A city far outside the
training distribution now lands at a large z-score rather than being quietly
recentred, which is the honest behaviour but means out-of-range inputs surface as
degraded predictions instead of plausible ones.

It does not reach transforms that sit upstream in the data. The reanalysis wind
carries a per-city roughness factor applied before ingestion (0.429 in Trento to
0.778 in Venezia-Mestre), and pooling statistics leaves it untouched; it has to
be divided out separately. The same holds for any per-city encoding baked into
the stored fields — `landuse`, z-scored per city, was itself a city identifier
by construction.

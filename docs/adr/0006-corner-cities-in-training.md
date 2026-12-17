# The most extreme cities go into training, not into the held-out set

_The principle stands; the city list is superseded by ADR 0012, which re-measured
the corners on ERA5-Land forcing (Bologna trains, Torino is held out)._

Trento and Venezia-Mestre — the coldest, most mountainous city and the windiest,
flattest, most water-covered one — are training cities. The held-out set is Roma,
Bologna and Pescara, all of which sit in the interior of the training
distribution.

This inverts the intuition that the hardest cities make the best test. A city
that extrapolates measures extrapolation; only a city the training set brackets
measures generalization, which is what the claim is about. Venezia-Mestre under
the previous split was not a difficult test, it was a coverage hole: about 80% of
its surface was encoded in a way training never produced, and its wind
climatology sat 1.69 sigma outside the training range.

Measured over 10 input axes, Trento is extreme on 10 of them and Venezia-Mestre
on 5; between them they hold 16 of the 20 extreme positions. Roma and Pescara are
extreme on none. With the two corners inside, 29 of 30 bracketing cells put each
held-out city inside the training range, the exception being Roma exceeding the
training temperature maximum by 0.34 K against a 5.96 K span.

The trade this pays for is real: it spends the two cities that most exposed the
old model's failure. It is affordable only because the forecast archive supplies
30 further cities with GLIDE-SOL reference, never used in training — so the
transfer claim no longer rests on n = 3.

## Consequences

Trento and Venezia-Mestre have no forecast counterpart, so the coldest and the
windiest regimes are measurable only in-sample. Nothing external checks them.

Held-out cities are chosen for what they decompose, not only for being unseen:
Torino, Napoli and Palermo stay in training partly because they carry 35 forecast
cycles between them and so isolate the effect of changing forcing, while Roma,
Bologna and Pescara isolate the effect of changing city. Reassigning any of them
changes which effect is measurable, not merely how much held-out data there is.

The split is enforced at runtime and hashed into prediction provenance
(ADR 0004), so changing it means changing `configs/cee/production.yaml` and
invalidating the recorded `cee_split_hash` — deliberately noisy.

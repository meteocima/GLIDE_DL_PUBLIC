"""The physical expectations of the input attribution study, judged (ADR 0019 §24).

Each expectation of the tagged file (`docs/research/issue23_attribution/expectations.yaml`)
is a claim about one class × stratum × output, read on the shares of one group family.
Outcome: *held* if true on the mean of the members and in at least `MIN_MEMBERS` of them;
*not robust* if true on the mean only; *not held*; *not evaluated* when a cell it needs
falls below the minimum or holds no pixel.
"""

from __future__ import annotations

import numpy as np

from src.era5land.attribution import Cell

MIN_MEMBERS = 3
# E3's `memory_positive`: a share of |φ| is never negative, so "> 0" is read as a
# share of at least 1 % (ADR 0019 §25, clarification of 2026-12-16, before computing).
MEMORY_MIN_SHARE = 0.01


class NotEvaluated(Exception):
    """A cell the claim needs is empty or below the minimum."""


class _Mean:
    """The members' mean, read as one more member."""

    def __init__(self, members):
        self.members = members

    def cities(self):
        return self.members[0].cities()

    def cell(self, cls, stratum, output, city=None):
        cells = [m.cell(cls, stratum, output, city) for m in self.members]
        return Cell(
            cells[0].group_names,
            np.mean([c.mean_abs for c in cells], axis=0),
            np.mean([c.mean_signed for c in cells], axis=0),
            cells[0].patches,
            cells[0].pixels,
        )


def _ranked(cell, family):
    share = cell.share(family)
    if not np.isfinite(share).all():  # the family's |φ| sums to zero: nothing to rank
        raise NotEvaluated("the family's attributions are all zero")
    return [family[i] for i in np.argsort(-share, kind="stable")], dict(zip(family, share))


def _check(claim, get, cls, family, output, classes):
    """Whether `claim` holds for class `cls` (one class) on output `output`."""
    kind, arg = next(iter(claim.items()))
    order, share = _ranked(get(cls, output), family)
    if kind == "ranks_first":
        return order[0] == arg
    if kind == "greater":
        return share[arg[0]] > share[arg[1]]
    if kind == "ordered":  # the first above the second
        ok = share[arg[0]] > share[arg[1]]
        if claim.get("memory_positive"):  # ADR 0019 §25: the second weighs, share >= 1 %
            ok = ok and share[arg[1]] >= MEMORY_MIN_SHARE
        return ok
    if kind == "first_two":
        return set(order[:2]) == set(arg)
    if kind == "share_at_least_class":
        return (
            share[arg["group"]] >= _ranked(get(arg["other_class"], output), family)[1][arg["group"]]
        )
    if kind == "share_greater_than_class":
        return (
            share[arg["group"]] > _ranked(get(arg["other_class"], output), family)[1][arg["group"]]
        )
    if kind == "share_greater_than_every_class":
        others = []
        for other in classes.get(arg["classes"], [arg["classes"]]):
            try:
                others.append(_ranked(get(other, output), family)[1][arg["group"]])
            except NotEvaluated:
                continue  # a class below the minimum is left out of the comparison
        if not others:
            raise NotEvaluated(f"every class of {arg['classes']} below the minimum")
        return all(share[arg["group"]] > o for o in others)
    if kind == "same_first_as":
        return order[0] == _ranked(get(cls, arg), family)[0][0]
    if kind == "in_top_three":
        top = set(order[:3])
        return set(arg.get("all_of", ())) <= top and bool(top & set(arg.get("any_of", top)))
    raise ValueError(f"unknown claim {kind}")


def _holds(expectation, view, families, classes, minimum):
    claim = expectation["claim"]
    family = families[expectation["among"]]
    stratum = expectation["stratum"]
    outputs = expectation["output"]
    outputs = outputs if isinstance(outputs, list) else [outputs]

    def get(cls, output, city=None):
        try:
            cell = view.cell(cls, stratum, output, city)
        except KeyError as e:
            raise NotEvaluated(f"no pixel in {cls} / {stratum} / {city or 'pooled'}") from e
        if minimum and not cell.meets(**minimum):
            raise NotEvaluated(f"{cls} / {stratum} / {city or 'pooled'} below the minimum")
        return cell

    if "city_with_largest_share" in claim:
        arg = claim["city_with_largest_share"]
        shares = {}
        for city in view.cities():
            try:
                shares[city] = _ranked(get(expectation["class"], outputs[0], city), family)[1][
                    arg["group"]
                ]
            except NotEvaluated:
                continue
        if arg["city"] not in shares:
            raise NotEvaluated(f"{arg['city']} below the minimum")
        return max(shares, key=shares.get) == arg["city"], sorted(set(view.cities()) - set(shares))

    names = classes.get(expectation["class"], [expectation["class"]])
    results, skipped = [], []
    for c in names:  # a class below the minimum is left out; all of them: not evaluated
        try:
            results.append(all(_check(claim, get, c, family, o, classes) for o in outputs))
        except NotEvaluated as e:
            if len(names) == 1:
                raise
            skipped.append(f"{c}: {e}")
    if not results:
        raise NotEvaluated(f"every class of {expectation['class']} below the minimum")
    return all(results), skipped


def judge(expectation, members, families, classes=None, minimum=None) -> dict:
    """The outcome of one expectation on the members' summaries (each with
    `cell(class, stratum, output, city=None)` and `cities()`): `families` names the groups
    of each family (`static`, `conditioning`), `classes` expands a class list name (`land`,
    `urban`), `minimum` is `{"patches", "pixels"}` per cell."""
    classes = classes or {}
    out = {"id": expectation["id"]}
    try:
        mean_true, skipped = _holds(expectation, _Mean(members), families, classes, minimum)
        per_member = [_holds(expectation, m, families, classes, minimum)[0] for m in members]
    except NotEvaluated as e:
        return out | {"outcome": "not evaluated", "reason": str(e)}
    n_true = int(sum(per_member))
    if mean_true and n_true >= MIN_MEMBERS:
        outcome = "held"
    elif mean_true:
        outcome = "not robust"
    else:
        outcome = "not held"
    return out | {
        "outcome": outcome,
        "mean_true": mean_true,
        "members_true": n_true,
        "per_member": per_member,
        "skipped": skipped,
    }

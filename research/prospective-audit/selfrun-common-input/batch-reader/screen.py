"""Certified menu choices using a common candidate and a sorting-free first pass."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "service-trial/benchmark"))
from decisions import certify, eligible, pairs, roster
from packets import OffsetHeaderBox, np, physical, r, reader
from verified_storage import pair_sum

INF = math.inf


@dataclass
class Envelope:
    lower: object
    upper: object
    mass_low: float
    mass_high: float
    box_mass: float

    def support(self, d):
        # These two trials only select a dual price. Soundness uses the final
        # residual, independent of the trial heuristic or its convergence.
        price = 0.
        for _ in range(2):
            weights = np.where(d >= price, self.upper, self.lower)
            total = float(np.sum(weights))
            if total == 0:
                break
            price = float(np.dot(weights, d) / total)
        delta = d - price
        residual = pair_sum(np.where(delta >= 0, self.upper, self.lower) * delta)
        scale = max(1., abs(price), float(np.max(np.abs(d))))
        upper = math.nextafter(residual + (2.**-39 * scale) * self.box_mass, INF)
        mass = self.mass_low if upper >= 0 else self.mass_high
        if mass <= 0:
            return float(d.max())
        bound = math.nextafter(price + math.nextafter(upper / mass, INF), INF)
        return min(float(d.max()), bound)


def envelope(kind, row, v, producer):
    if kind == "pure":
        b = physical(*row, v, "offset")
        return Envelope(b.lower, b.upper, b.minimum, b.maximum, b.box_maximum)
    if kind == "mixed":
        b = OffsetHeaderBox(*row, producer)
        if b.reason:
            f = b.fallback["offset"]
            return Envelope(f.lower, f.upper, f.minimum, f.maximum, f.box_maximum)
        mode = "offset"
    else:
        b = reader.HeaderBox("native", *row, producer, True)
        if b.reason:
            return None
        mode = "native"
    # Discard the disjunction over which coordinate attains the maximum.
    low = np.minimum.reduce(b.branches) if len(b.branches) > 1 else b.branches[0]
    high = b.high
    lower_sum = math.nextafter(pair_sum(low) * (1 - 2.**-43), 0.)
    upper_sum = math.nextafter(pair_sum(high) * (1 + 2.**-43), INF)
    lo, hi = reader.intersect(b.masses[mode], [lower_sum, upper_sum])
    return Envelope(low, high, lo, hi, upper_sum)


def screen(kind, rows, arrays, menus, parts, producer=True):
    names = roster(menus)
    anchor = names[len(names)//2]
    levels = {a: [] for a in names if a != anchor}
    v = arrays[anchor].shape[1]
    for j, row in enumerate(rows):
        box = envelope(kind, row, v, producer)
        common = arrays[anchor][j].astype(float)
        for a in levels:
            d, offset = r.contrast_with_partitions(arrays[a][j].astype(float), common,
                                                  parts[a][j], parts[anchor][j])
            lo, hi = (float(d.min()), float(d.max())) if box is None else (-box.support(-d), box.support(d))
            levels[a].append([math.nextafter(lo + offset[0], -INF),
                              math.nextafter(hi + offset[1], INF)])
    levels = {a: r.intervals(x) for a, x in levels.items()}
    levels[anchor] = [0., 0.]
    bounds = {a+"/"+b: [math.nextafter(levels[a][0] - levels[b][1], -INF),
                         math.nextafter(levels[a][1] - levels[b][0], INF)] for a, b in pairs(menus)}
    return {"anchor":anchor, "levels":levels, "bounds":bounds, "eligible":eligible(menus, bounds)}


def decide(kind, rows, arrays, menus, parts, producer=True):
    first = screen(kind, rows, arrays, menus, parts, producer)
    unresolved = {k: g for k, g in menus.items() if not first["eligible"][k]}
    bounds = dict(first["bounds"])
    if unresolved:
        full = certify(kind, rows, arrays, unresolved, parts, producer)
        for key, endpoints in full["bounds"].items():
            bounds[key] = reader.intersect(bounds[key], endpoints)
    return dict(bounds=bounds, eligible=eligible(menus, bounds), first=first,
                pairwise_menus=sorted(unresolved), pairwise_comparisons=len(pairs(unresolved)))

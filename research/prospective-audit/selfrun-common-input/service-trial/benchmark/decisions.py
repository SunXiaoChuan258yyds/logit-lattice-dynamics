"""Request-level point and certified actions. No model or teacher files are opened here."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import math

from packets import OffsetHeaderBox, np, physical, point_weights, prepare_pair, r, reader
from market_score import opened_bounds

NAMES = ("IQ4_NL", "IQ4_XS", "Q3_K_M", "Q4_0", "Q4_1", "Q4_K_M", "Q4_K_S")
MATCHED = ("IQ4_NL", "Q3_K_M")
GAMMA = Fraction(1, 10000)


def inventory(names, request):
    names = sorted(names)
    if request == "single":
        triples = [(names[0], names[(len(names)-1)//2], names[-1])]
    else:
        triples = list(combinations(names, 3))
    return {"/".join(menu): menu for menu in triples}


def roster(menus):
    return sorted({n for group in menus.values() for n in group})


def pairs(menus):
    return sorted({p for group in menus.values() for p in combinations(sorted(group), 2)})


def upper(bounds, a, b):
    if a == b:
        return 0.
    return bounds[a+"/"+b][1] if a < b else -bounds[b+"/"+a][0]


def eligible(menus, bounds):
    actions = {}
    for key, group in menus.items():
        regret = {a: max(upper(bounds, a, b) for b in group) for a in group}
        actions[key] = [a for a in sorted(group, key=lambda a: (regret[a], a)) if Fraction(regret[a]) <= GAMMA]
    return actions


def point(kind, rows, arrays, menus, runtime):
    torch, api = runtime
    values = defaultdict(list)
    for i, row in enumerate(rows):
        if kind == "pure":
            ids, lp, tail = row
            head = api["CachedPosition"](*[torch.from_numpy(np.array(x)).unsqueeze(0) for x in (ids, lp, tail)])
            for a, mat in arrays.items():
                q = torch.from_numpy(mat[i].copy()).log_softmax(-1).unsqueeze(0)
                values[a].append(float(api["topk_kl"](head, q)[0].item()))
        else:
            scale, _, codes, head = row
            if kind == "mixed":
                mass = point_weights(scale, codes, *head)
            elif 2**-30 <= scale <= 32/65535:
                lo, hi = r.weight_table(scale, 8)
                mass = lo[codes] + hi[codes]
                mass /= mass.sum()
            else:
                mass = np.full(len(codes), 1/len(codes))
            for a, mat in arrays.items():
                values[a].append(-float(np.dot(mass, r.normalized(mat[i]))))
    means = {a: r.mean(s) for a, s in values.items()}
    return {"scores": means, "rows":dict(values),
            "picks": {key:min(group, key=lambda a:(means[a], a)) for key, group in menus.items()}}


def partitions(arrays):
    return {a: [r.certified_softmax(z)[2] for z in mat] for a, mat in arrays.items()}


def aggregate(old, new, ix=None):
    if ix is None:
        ix = range(len(next(iter(old.values()))))
    bounds = {key:r.intervals([values[i] for i in ix]) for key, values in old.items()}
    for key, values in new.items():
        bounds[key] = reader.intersect(bounds[key], r.intervals([values[i] for i in ix]))
    return bounds


def certify(kind, rows, arrays, menus, parts, producer, ablation=False):
    registered = pairs(menus)
    old, new, off = defaultdict(list), defaultdict(list), defaultdict(list)
    rejected = []
    for i, row in enumerate(rows):
        if kind == "pure":
            box = physical(*row, arrays[next(iter(arrays))].shape[1], "offset")
        elif kind == "mixed":
            box = OffsetHeaderBox(*row, producer)
            if ablation:
                without = OffsetHeaderBox(*row, producer, False)
        else:
            box = reader.HeaderBox("native", *row, producer, True)
            if ablation:
                without = reader.HeaderBox("native", *row, producer, False)
        if kind != "pure" and box.reason:
            rejected.append([i, box.reason])
        for a, b in registered:
            c = prepare_pair(arrays[a][i], arrays[b][i], parts[a][i], parts[b][i])
            key = a + "/" + b
            if kind == "pure":
                old[key].append(box.pair(c))
            elif kind == "mixed":
                base = box.fallback["offset"].pair(c)
                old[key].append(base)
                new[key].append(base if box.reason else box.pair(c)["offset"])
                if ablation:
                    off[key].append(base if without.reason else without.pair(c)["offset"])
            else:
                base = r.pair_from_parts(box.base, c.d, c.offset)
                old[key].append(base)
                new[key].append(base if box.reason else box.pair(c)["native"])
                if ablation:
                    off[key].append(base if without.reason else without.pair(c)["native"])
    bounds = aggregate(old, new)
    result = dict(bounds=bounds, eligible=eligible(menus, bounds), rejected_headers=rejected,
                  row_base=dict(old), row_header=dict(new))
    if ablation and kind != "pure":
        ablated = aggregate(old, off)
        result["single_field"] = dict(bounds=ablated, eligible=eligible(menus, ablated), row_header=dict(off))
    return result


def dense_point(z, arrays, menus):
    means = {}
    logs = r.normalized(z)
    prob = np.exp(logs)
    for a in roster(menus):
        lq = r.normalized(arrays[a])
        means[a] = r.mean([float(np.dot(p, lp-q)) for p, lp, q in zip(prob, logs, lq, strict=True)])
    return dict(scores=means, picks={k:min(m, key=lambda a:(means[a], a)) for k, m in menus.items()})


def dense_certificate(z, arrays, menus, parts):
    names = roster(menus)
    row_scores = defaultdict(list)
    for i, x in enumerate(z):
        teacher = r.certified_softmax(x)
        teacher_logits = x.astype(float)
        for a in names:
            row_scores[a].append(opened_bounds(teacher, arrays[a][i].astype(float),
                                               teacher_logits, parts[a][i], teacher[2]))
    means = {a:r.intervals(values) for a, values in row_scores.items()}
    bounds = {a+"/"+b:[math.nextafter(means[a][0]-means[b][1], -math.inf),
                        math.nextafter(means[a][1]-means[b][0], math.inf)] for a, b in pairs(menus)}
    actions = eligible(menus, bounds)
    r.require(all(actions.values()), "Dense fallback cannot certify this request")
    return dict(bounds=bounds, eligible=actions, row_kl=dict(row_scores))

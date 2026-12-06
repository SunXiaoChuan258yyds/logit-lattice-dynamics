"""Exhaust small finite coordinate oracles with exact integer arithmetic.

Each grid is a separate finite game. The script independently builds the
optimal decision tree depth from complete assignments. It is a regression
check of the stated test cases. The continuum result uses the written proof.
"""

from functools import lru_cache
from itertools import combinations_with_replacement, product


def optimal_depth(domains, shift, margin, promise):
    worlds = list(product(*domains))
    scores = [shift + sum(world) for world in worlds]
    labels = {}
    for name, predicate in (
        ("minus", lambda x: x < 0),
        ("plus", lambda x: x > 0),
        ("negative_material", lambda x: x <= -margin),
        ("positive_material", lambda x: x >= margin),
    ):
        labels[name] = sum(1 << j for j, score in enumerate(scores) if predicate(score))
    material = labels["negative_material"] | labels["positive_material"]
    every_world = (1 << len(scores)) - 1
    blocks = []
    for i, domain in enumerate(domains):
        blocks.append([
            sum(1 << j for j, world in enumerate(worlds) if world[i] == value)
            for value in domain
        ])

    @lru_cache(None)
    def solve(possible):
        if not possible & material:
            return 0
        if not possible & ~labels["minus"] or not possible & ~labels["plus"]:
            return 0
        best = len(domains) + 1
        for column in blocks:
            children = [possible & block for block in column if possible & block]
            if len(children) > 1:
                best = min(best, 1 + max(solve(child) for child in children))
        assert best <= len(domains)
        return best

    return solve(material if promise else every_world)


def width_prediction(widths, shift, margin, promise):
    lower = shift
    upper = shift + sum(widths)
    if promise and (lower > -margin or upper < margin):
        return 0
    if not promise and (lower > 0 or upper < 0):
        return 0
    distance = (2 if promise else 1) * margin
    residual = sum(widths)
    for count, width in enumerate(sorted(widths, reverse=True)):
        if residual < distance:
            return count
        residual -= width
    return len(widths)


def main():
    cases = tests = closed_ties = 0
    for n in range(1, 5):
        for widths in combinations_with_replacement(range(4), n):
            domains = [range(w + 1) for w in widths]
            total = sum(widths)
            for margin in range(1, 4):
                for shift in range(-total - 2, 3):
                    if max(abs(shift), abs(shift + total)) < margin:
                        continue
                    cases += 1
                    for promise in (False, True):
                        observed = optimal_depth(domains, shift, margin, promise)
                        expected = width_prediction(widths, shift, margin, promise)
                        assert observed == expected, (widths, shift, margin, promise, observed, expected)
                        tests += 1
                    if shift <= -margin and shift + total >= margin:
                        remaining = total
                        for width in sorted(widths, reverse=True)[:-1]:
                            remaining -= width
                            if remaining == 2 * margin:
                                closed_ties += 1
                                break

    # In units of 1/4, the second grid includes its upper endpoint for
    # closed_last and omits it for half_open_sample. The latter is a finite
    # subset of the corresponding continuum with an excluded endpoint.
    first = range(-16, 13)
    closed_last = range(0, 9)
    half_open_sample = range(0, 8)
    pair_closed = optimal_depth([first, closed_last], 0, 4, True)
    pair_open_sample = optimal_depth([first, half_open_sample], 0, 4, True)
    sparse_projection = optimal_depth([(-16, 12), closed_last], 0, 4, True)
    assert (pair_closed, pair_open_sample, sparse_projection) == (2, 1, 1)
    print(f"closed integer-grid boxes with an admissible material input: {cases}")
    print(f"independent decision-tree depths checked: {tests}")
    print(f"two-sided cases with 2*margin at a proper positive prefix: {closed_ties}")
    print(f"two-record comparison at the equality boundary: closed={pair_closed}, "
          f"excluded upper sampled on a grid={pair_open_sample}, disconnected={sparse_projection}")


if __name__ == "__main__":
    main()

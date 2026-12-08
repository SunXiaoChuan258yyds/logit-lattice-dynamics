"""Optimal fixed-length code for strict winners of all one-from-each-class menus.

Groups and their IDs use shared public order. encode takes an ascending-loss
permutation. decode returns {menu_tuple: winning_id}; no rankings or bytes from
the experiment are needed to run the self-check.
"""
from collections.abc import Mapping
from functools import lru_cache
from itertools import permutations, product
from math import comb


def _sizes(n):
    n = tuple(n)
    if not n or any(type(k) is not int or k < 0 for k in n):
        raise ValueError("Supply a nonempty list of nonnegative class sizes")
    return n


def _groups(groups):
    classes = tuple(tuple(group) for group in (groups.values() if isinstance(groups, Mapping) else groups))
    _sizes(len(group) for group in classes)
    ids = [item for group in classes for item in group]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be globally unique")
    return classes


def _next(n, i, k):
    return n[:i] + (n[i] - k,) + n[i+1:]


def _options(n, last):
    for i, size in enumerate(n):
        if i != last:
            for k in range(1, size + 1):
                suffix = _count(_next(n, i, k), i)
                if suffix:
                    yield i, k, suffix, comb(size, k) * suffix


@lru_cache(None)
def _count(n, last):
    if 0 in n:
        return 1
    return sum(weight for _, _, _, weight in _options(n, last))


def message_count(sizes):
    return _count(_sizes(sizes), -1)


def _subset_rank(indices, n):
    """Index of a sorted k-subset in lexicographic combination order."""
    low = rank = 0
    for j, index in enumerate(indices):
        k = len(indices) - j
        rank += comb(n-low, k) - comb(n-index, k)
        low = index + 1
    return rank


def _subset_unrank(n, k, rank):
    selected = []
    for index in range(n):
        block = comb(n-index-1, k-1)
        if rank < block:
            selected.append(index)
            k -= 1
            if k == 0:
                break
        else:
            rank -= block
    return selected


def encode(groups, ordered_ids):
    classes = _groups(groups)
    membership = {item: i for i, group in enumerate(classes) for item in group}
    order = tuple(ordered_ids)
    if len(order) != len(membership) or set(order) != set(membership):
        raise ValueError("Expected a strict ordering of every candidate exactly once")
    remaining = list(classes)
    n = tuple(map(len, remaining))
    bits = (message_count(n) - 1).bit_length()
    pos = rank = 0
    last = -1
    while all(n):
        group = membership[order[pos]]
        end = pos + 1
        while end < len(order) and membership[order[end]] == group:
            end += 1
        selected = set(order[pos:end])
        for i, k, suffix, weight in _options(n, last):
            if i == group and k == len(selected):
                indices = [j for j, item in enumerate(remaining[i]) if item in selected]
                rank += _subset_rank(indices, n[i]) * suffix
                break
            rank += weight
        else:
            raise RuntimeError("Inconsistent canonical prefix")
        remaining[i] = tuple(x for x in remaining[i] if x not in selected)
        n, last, pos = _next(n, i, k), i, end
    return rank.to_bytes((bits + 7) // 8, "big")


def decode(groups, payload):
    classes = _groups(groups)
    remaining = list(classes)
    n = tuple(map(len, classes))
    count = message_count(n)
    nbytes = ((count-1).bit_length() + 7) // 8
    if not isinstance(payload, bytes) or len(payload) != nbytes:
        raise ValueError("Incorrect fixed message length")
    rank = int.from_bytes(payload, "big")
    if rank >= count:
        raise ValueError("Unused codeword")
    prefix = []
    last = -1
    while all(n):
        for i, k, suffix, weight in _options(n, last):
            if rank < weight:
                subset_index, rank = divmod(rank, suffix)
                indices = _subset_unrank(n[i], k, subset_index)
                selected = {remaining[i][j] for j in indices}
                prefix.extend(remaining[i][j] for j in indices)
                remaining[i] = tuple(x for x in remaining[i] if x not in selected)
                n, last = _next(n, i, k), i
                break
            rank -= weight
        else:
            raise RuntimeError("Rank does not decode")
    priority = {item: i for i, item in enumerate(prefix)}
    return {menu: min(menu, key=lambda x: priority.get(x, len(prefix))) for menu in product(*classes)}


@lru_cache(None)
def _inc_exc(n):
    if 0 in n:
        return 1
    return sum((-1)**(s-1) * comb(size, s) * _inc_exc(_next(n, i, s))
               for i, size in enumerate(n) for s in range(1, size + 1))


def selfcheck():
    cases = ((0, 3), (4,), (1, 1), (2, 2), (1, 2, 3), (2, 2, 2), (3, 2, 2), (1, 1, 1, 2))
    for n in cases:
        groups = [tuple((g, i) for i in range(k)) for g, k in enumerate(n)]
        codes = {}
        for order in permutations(x for g in groups for x in g):
            truth = tuple(min(menu, key=order.index) for menu in product(*groups))
            code = encode(groups, order)
            if code not in codes:
                decoded = decode(groups, code)
                assert tuple(decoded) == tuple(product(*groups))
                codes[code] = tuple(decoded.values())
            assert codes[code] == truth
        assert len(codes) == len(set(codes.values())) == message_count(n) == _inc_exc(n)
        assert {int.from_bytes(b, "big") for b in codes} == set(range(len(codes)))
    for k, expected in ((5, 40966916583), (7, 475669750908217575)):
        groups = [tuple((g, i) for i in range(k)) for g in range(3)]
        n = (k,) * 3
        assert message_count(n) == _inc_exc(n) == expected
        bits = (expected - 1).bit_length()
        for order in (sum(groups, ()), tuple((g, i) for i in range(k) for g in (2, 1, 0))):
            code = encode(groups, order)
            assert len(code) == (bits+7)//8
            assert decode(groups, code) == {m: min(m, key=order.index) for m in product(*groups)}
        try:
            decode(groups, expected.to_bytes((bits+7)//8, "big"))
        except ValueError:
            pass
        else:
            raise AssertionError("Unused codeword decoded")
        print(f"{n}: {expected} messages, {bits} bits, {(bits+7)//8} bytes")


if __name__ == "__main__":
    selfcheck()

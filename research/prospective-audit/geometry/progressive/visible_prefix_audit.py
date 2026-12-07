"""Check the b13032 witness using an online reader that sees only purchased planes."""

import argparse
import json
import math
import random
import struct
from collections import Counter
from fractions import Fraction
from pathlib import Path


DOCUMENTS = 24
ROWS = 4
WIDTHS = (4, 6, 8, 12, 16)
HEADER = bytes.fromhex("0000003952f214c1")
PUBLIC_CANDIDATES = tuple(
    bytes.fromhex(first + middle * 5 + last)
    for first, middle, last in (
        ("3c2aa4c2", "9e19dfbf", "921505c0"),
        ("384105c0", "2b0ddfbf", "1a6b4ac2"),
    )
)
TAU = Fraction(1, 10_000)
# For a row whose first-code upper endpoint fell by at least 15 ticks,
# eta = theta*(1-exp(-15/8192))/7 exceeds this downward-rounded value.
ETA_LOWER = Fraction(15852, 100_000_000)
INITIAL_UPPER = Fraction(38, 100_000) + Fraction(1, 65536)
REQUIRED_ROWS = next(
    k for k in range(DOCUMENTS * ROWS + 1)
    if INITIAL_UPPER - 80 * ETA_LOWER * k / (DOCUMENTS * ROWS) <= TAU
)


def pack_planes(words, old, new):
    """Pack descending bit planes with token one in the high bit, zero padding."""
    return bytes(
        sum(((word >> (15 - plane)) & 1) << (7 - token)
            for token, word in enumerate(words))
        for plane in range(old, new)
    )


INITIAL_NIBBLES = (14, 14, 14, 14, 14, 0, 15)
INITIAL_ROW = HEADER + pack_planes([n << 12 for n in INITIAL_NIBBLES], 0, 4)


class PrefixVerifier:
    """Sound sufficient test for the public seven-coordinate candidate contrast."""

    def __init__(self, initial_documents, candidates):
        if candidates != PUBLIC_CANDIDATES:
            raise ValueError("This certificate requires the specified candidate logits")
        if len(initial_documents) != DOCUMENTS:
            raise ValueError("This certificate requires 24 documents")
        if any(doc != INITIAL_ROW * ROWS for doc in initial_documents):
            raise ValueError("Unsupported initial row headers or high prefixes")
        self.stage = [0] * DOCUMENTS
        self.first_prefix = [[14] * ROWS for _ in range(DOCUMENTS)]
        self.qualifying = [0] * DOCUMENTS
        self.total = 0

    def consume(self, document, reply):
        """Consume the next paid response for one document, without future data."""
        index = self.stage[document]
        if index + 1 >= len(WIDTHS):
            raise ValueError("Document already exhausted")
        old, new = WIDTHS[index:index + 2]
        delta = new - old
        if len(reply) != delta * ROWS or any(byte & 1 for byte in reply):
            raise ValueError("Invalid reply length or nonzero packing bit")
        qualified = 0
        for row in range(ROWS):
            first = self.first_prefix[document][row]
            for plane in reply[row * delta:(row + 1) * delta]:
                first = (first << 1) | (plane >> 7)
            self.first_prefix[document][row] = first
            max_word = ((first + 1) << (16 - new)) - 1
            qualified += max_word <= 61439 - 15
        self.total += qualified - self.qualifying[document]
        self.qualifying[document] = qualified
        self.stage[document] = index + 1

    def certified(self):
        return self.total >= REQUIRED_ROWS


# Captured from the compiled upstream scalar function. These fixtures belong
# to the responder. The verifier receives only the public fields and paid bytes.
WRITER_ROWS = (
    "0000003952f214c1ffef00e000ec00eff0ef0000ffff",
    "0000003952f214c100e0ffef00ec00eff0ef0000ffff",
    "0000003952f214c100ec00e0ffef00eff0ef0000ffff",
    "0000003952f214c100ef00e000ecffeff0ef0000ffff",
    "0000003952f214c1f0ef00e000ec00efffef0000ffff",
)


def document_responses(row_hex):
    data = bytes.fromhex(row_hex)
    words = struct.unpack("<7H", data[8:])
    initial = (data[:8] + pack_planes(words, 0, WIDTHS[0])) * ROWS
    replies = tuple(pack_planes(words, a, b) * ROWS for a, b in zip(WIDTHS, WIDTHS[1:]))
    return initial, replies


def true_gap(row_hex):
    """Offline scoring of the represented original teacher logits on this fixture."""
    words = struct.unpack("<7H", bytes.fromhex(row_hex)[8:])
    teacher = [(w + (.5 - 1/256 if w == 61439 else 0)) / 8192 for w in words]
    weights = [math.exp(x) for x in teacher]
    a, b = (struct.unpack("<7f", side) for side in PUBLIC_CANDIDATES)
    normalizer = math.log(sum(map(math.exp, a))) - math.log(sum(map(math.exp, b)))
    return sum(p * (y - x + normalizer) for p, x, y in zip(weights, a, b)) / sum(weights)


def play(initial, paid_reply, order):
    verifier = PrefixVerifier(initial, PUBLIC_CANDIDATES)
    cost = 0
    for document in order:
        if verifier.certified():
            break
        reply = paid_reply(document, verifier.stage[document])
        cost += len(reply)
        verifier.consume(document, reply)
    return verifier.certified(), cost


def hindsight(initial, paid_reply):
    """Enumerate prefix choices by number of qualifying rows and minimize bytes."""
    states = {0: 0}
    for doc in range(DOCUMENTS):
        reader = PrefixVerifier(initial, PUBLIC_CANDIDATES)
        choices = [(0, 0)]
        cost = 0
        for stage in range(len(WIDTHS) - 1):
            reply = paid_reply(doc, stage)
            cost += len(reply)
            reader.consume(doc, reply)
            choices.append((reader.total, cost))
        next_states = {}
        for count, paid in states.items():
            for extra, price in choices:
                k = min(REQUIRED_ROWS, count + extra)
                if k not in next_states or paid + price < next_states[k]:
                    next_states[k] = paid + price
        states = next_states
    return states.get(REQUIRED_ROWS)


def order_for(block_ends, permutations):
    start = 0
    order = []
    for end, docs in zip(block_ends, permutations):
        for doc in docs:
            order.extend([doc] * (end - start))
        start = end
    return tuple(order)


def audit():
    fixtures = tuple(map(document_responses, WRITER_ROWS))
    scoring_gaps = {row: true_gap(raw) for row, raw in zip(fixtures, WRITER_ROWS)}
    panels = []
    for doc in range(DOCUMENTS):
        for row in fixtures[1:]:
            panel = [fixtures[0]] * DOCUMENTS
            panel[doc] = row
            panels.append(tuple(panel))
    panels.append((fixtures[0],) * DOCUMENTS)
    random.Random(17017).shuffle(panels)
    partitions = (((4,), 2), ((2, 4), 3), ((1, 2, 3, 4), 18))
    common_initial = tuple(row[0] for row in panels[0])
    # On these panels certification can depend on only one document.
    # A uniform cyclic rotation gives every such document every rank once;
    # rotations integrate its first moment exactly within each block.
    rotations = []
    for ends, weight in partitions:
        for shift in range(DOCUMENTS):
            docs = tuple((shift + j) % DOCUMENTS for j in range(DOCUMENTS))
            rotations.append((order_for(ends, [docs] * len(ends)), weight))
    rng = random.Random(391)
    chosen = rng.choices([p for p, _ in partitions], weights=[w for _, w in partitions])[0]
    sampled_order = order_for(chosen, [rng.sample(range(DOCUMENTS), DOCUMENTS) for _ in chosen])
    cases = []
    finite_costs = Counter()
    for number, panel in enumerate(panels, 1):
        initial = tuple(row[0] for row in panel)
        assert initial == common_initial

        def paid_doc(doc, stage):
            return panel[doc][1][stage]

        minimum = hindsight(initial, paid_doc)
        passes, paid = play(initial, paid_doc, sampled_order)
        weighted_cost = 0
        for order, weight in rotations:
            success, cost = play(initial, paid_doc, order)
            assert success == passes
            weighted_cost += weight * cost
        mean = Fraction(weighted_cost, DOCUMENTS * 23)
        actual_gap = sum(scoring_gaps[row] for row in panel) / DOCUMENTS
        assert passes == (minimum is not None) == (actual_gap <= float(TAU))
        assert actual_gap < -float(TAU) or actual_gap > float(TAU)
        changed = [row for row in panel if row != fixtures[0]]
        assert len(changed) <= 1
        if changed:
            first_difference = next(j for j, reply in enumerate(changed[0][1], 1)
                                    if reply != fixtures[0][1][j - 1])
            assert minimum == ROWS * (WIDTHS[first_difference] - WIDTHS[0])
        else:
            assert minimum is None
        if minimum is None:
            assert paid == mean == DOCUMENTS * ROWS * (WIDTHS[-1] - WIDTHS[0])
        else:
            finite_costs[minimum] += 1
            assert mean == 19 * minimum
        assert mean.denominator == 1
        cases.append(dict(panel=number, certified=passes, hindsight_bytes=minimum,
                          sampled_order_bytes=paid, expected_policy_bytes=mean.numerator,
                          offline_true_signed_kl_gap=actual_gap))
    assert finite_costs == {8: 24, 16: 24, 32: 24, 48: 24}
    assert sum(c["certified"] for c in cases) == 96 and len(cases) == 97
    return dict(
        panels=97, certified=96, uncertified=1, initial_observations_distinct=1,
        positive_acceptance="96/96", negative_rejection="1/1",
        rows_per_document=ROWS, bytes_per_plane=ROWS, required_rows=REQUIRED_ROWS,
        distinct_weighted_orders_replayed=len(rotations), runs=len(cases)*len(rotations),
        stage_costs_bytes=[8, 8, 16, 16], finite_hindsight_counts=dict(sorted(finite_costs.items())),
        positive_expected_ratio=19, negative_exhaustion_bytes=1152,
        comparator="Minimum total bytes over all prefix vectors for the visible-reply checker. Null means no certificate.",
        expected_cost_method="23-weight partition mixture, 24 cyclic ranks per block. Exact first moment on a single-witness panel.",
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the full audit including the 97 per-panel records")
    args = parser.parse_args()
    report = audit()
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))

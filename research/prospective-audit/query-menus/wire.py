"""One-byte serialization of one of the five-file catalogue's 120 strict orders."""
from itertools import combinations, permutations
import json
import sys

NAMES = ("artemis", "importance", "rom", "static", "unsloth")
ORDERS = tuple(permutations(NAMES))


def encode(order):
    return bytes([ORDERS.index(tuple(order))])


def decode(payload):
    if len(payload) != 1 or payload[0] >= len(ORDERS):
        raise ValueError("Invalid catalogue order code")
    return ORDERS[payload[0]]


def all_winners(order):
    return {",".join(menu): min(menu, key=order.index)
            for size in range(1, len(order) + 1) for menu in combinations(NAMES, size)}


if __name__ == "__main__":
    order = decode(sys.stdin.buffer.read())
    print(json.dumps({"order": order, "answers": all_winners(order)}, sort_keys=True))

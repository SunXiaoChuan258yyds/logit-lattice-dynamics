"""Finite-roster lookup after offline calibration. Each output label occupies two bits."""
import argparse
import json
from pathlib import Path

CODE = Path(__file__).with_name("code.json")


def encode(first_native_row, table):
    first_native_row.seek(table["source_field_offset_bytes"])
    octet = first_native_row.read(1).hex()
    labels = {r["observed_first_byte"]:r["two_bit_message"] for r in table["labels"].values()}
    if octet not in labels:
        raise ValueError("Unknown native observation on this fixed roster")
    return labels[octet]


def choose(label, menu, table):
    order = table["decoder_preference_orders"][str(label)]
    offered = set(menu)
    if not offered or not offered.issubset(order):
        raise ValueError("Expected a nonempty menu from the seven-file roster")
    return next(n for n in order if n in offered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("encode").add_argument("first_native_row", type=Path)
    buyer = commands.add_parser("choose")
    buyer.add_argument("label", type=int, choices=range(4))
    buyer.add_argument("menu", nargs="+")
    args = parser.parse_args()
    table = json.loads(CODE.read_bytes())
    if args.command == "encode":
        with args.first_native_row.open("rb") as reader:
            print(encode(reader, table))
    else:
        print(choose(args.label, args.menu, table))

"""Print the main controlled, natural-text and calibration tables from archived measurements."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recompute as controlled


def load_replay(name, relative):
    spec = spec_from_file_location(name, HERE / relative)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


calibration = load_replay("calibration_replay", "census/calibration/replay.py")
natural = load_replay("natural_replay", "natural/replay.py")


def table(title, columns, rows):
    print(f"## {title}\n")
    for cells in (columns, ["---"] * len(columns), *rows):
        print("| " + " | ".join(map(str, cells)) + " |")
    print()


def pick(action):
    return action["pick"] or "abstain"


def natural_menus():
    pos = natural.read(natural.DATA / "position-risks.json", natural.POSITION_SHA)
    natural.require(pos["prediction_commit"] == natural.COMMIT and set(pos["units"]) == set(natural.LOCKS),
                    "Natural-text prediction binding")
    books = natural.validate_books(None)
    rows = []
    for key in (f"{panel}/{family}" for panel in sorted(books) for family in controlled.FAMILIES):
        unit, _ = natural.compute_unit(key, pos["units"][key], books, None)
        main = unit["all"]
        early, late = (main["tiers"][b] for b in ("4", "8"))
        rows.append([key, main["winner"], pick(early["midpoint"]), pick(early["matched_qeval"]),
                     pick(late["midpoint"]), pick(late["matched_qeval"]),
                     " / ".join(pick(late[m]) for m in controlled.CERTS),
                     f'{late["source_winner"]["regret"]:.6f}', main["nll_winner"]])
    return rows


def main():
    rows, contrasts = controlled.read_stats(controlled.STATS)
    controlled.require(controlled.digest(calibration.HERE / "PROTOCOL.md") == calibration.PROTOCOL,
                       "Calibration protocol differs")
    initial, census, free, calibrated = [], [], [], []
    for family in controlled.FAMILIES:
        first = controlled.locked(f"records/{family}-forecast.json", controlled.INITIAL)
        pred = controlled.locked(f"census/records/{family}-forecast.json", controlled.CENSUS)
        drawn = controlled.initial_replay(family, rows[family], contrasts[family], first, controlled.aliases(family), [])
        ledger = []
        summary = controlled.census_replay(family, rows[family], pred, ledger)
        counts = Counter((a["bits"], a["method"]) for a in ledger if a["status"] == "adequate")
        evaluation = calibration.run_family(family, rows[family])
        for bit in ("4", "8"):
            actions = drawn["full"][bit]["actions"]
            scores = drawn["full"][bit]["candidate_KL_NLL"]
            initial.append([family, bit, min(scores, key=lambda n:scores[n][0]),
                            *(pick(actions[m]) for m in ("midpoint", "matched_qeval", *controlled.CERTS))])
            costs = pred["tiers"][bit]
            census.append([family, bit, summary["menus"], costs["native_bytes"], costs["topk_bytes"],
                           *(counts[bit, m] for m in ("midpoint", "matched_qeval", *controlled.CERTS))])
            schedule = {s["files"]:s for s in evaluation["widths"][bit]["fixed_schedule"]}
            calibrated.append([family, bit, summary["menus"],
                               *(schedule[n]["packet_and_calibration"]["certified_menus"] for n in (0,3,6)),
                               " / ".join(str(schedule[n]["calibration_only"]["certified_menus"]) for n in (0,3,6))])
        free.append([family, summary["menus"], *(counts["8", role] for role in controlled.STRATA)])

    table("Designed passages, two initial menus",
          ["Family", "Bits", "KL winner", "Midpoint", "Matched qeval", "Direct", "Anchor", "Separate"], initial)
    table("Designed passages, adequate choices over the complete census",
          ["Family", "Bits", "Menus", "Native bytes", "Qeval bytes", "Midpoint", "Matched qeval",
           "Direct", "Anchor", "Separate"], census)
    table("Zero-byte choices on the same census",
          ["Family", "Menus", "Always early", "Always middle", "Always late"], free)
    table("Natural passages, four primary menus",
          ["Panel/family", "KL winner", "Midpoint 4", "Qeval 4", "Midpoint 8", "Qeval 8",
           "Direct / anchor / separate at 8", "Old winner excess (nat/position)", "NLL winner"], natural_menus())
    table("Certified menus after calibration",
          ["Family", "Bits", "Menus", "Packet + 0 files", "Packet + 3 files", "Packet + 6 files",
           "Only measured, 0 / 3 / 6 files"], calibrated)


if __name__ == "__main__":
    main()

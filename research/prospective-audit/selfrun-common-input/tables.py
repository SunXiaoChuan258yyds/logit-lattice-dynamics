"""Print the main controlled, natural-text and calibration tables from archived measurements."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import fmean
import json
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


def packet_tables():
    sparse = load_replay("matched_sparse_replay", "census/qeval-certificate/replay.py")
    witness = load_replay("physical_witness_report", "census/qeval-certificate/witness-report.py")
    join = load_replay("physical_witness_join", "census/qeval-certificate/witness-crosscheck.py")
    mixed = load_replay("mixed_record_replay", "census/mixed-record/replay.py")
    upper = sparse.HERE / "upper-bounds"
    mix_reports = mixed.all_scopes()
    pure_rows, budget_rows, witness_rows, mixed_rows = [], [], [], []
    doc_totals = Counter()
    for family in controlled.FAMILIES:
        artifact = sparse.HERE / f"witness-{family}.json"
        registered = witness.analyze(artifact, None)[1]["tests"]
        archive = join.read(artifact)
        for panel in ("census", "panel1", "panel2"):
            scope = f"{panel}/{family}"
            pure = sparse.summarize(family, panel, upper)
            menu_bounds = join.read(upper / f"{panel}-{family}.json")
            subpan = "designed" if panel=="census" else panel
            mix = mix_reports[panel,family]
            for bit in ("4","8"):
                s = pure["all",bit]
                r = registered[f"{subpan}/{bit}"]
                pure_rows.append([scope, bit, r["denominator"], s["native"], s["offset"], s["avx2"],
                                  s["ideal"], s["native_only"], s["sparse_only"]])
                prefix = f"{subpan}/{bit}/"
                directions = {tuple(k[len(prefix):].split("/")):v for k,v in archive["directions"].items()
                              if k.startswith(prefix)}
                check = join.scope_checks(family,subpan,bit,directions,menu_bounds,r)
                unknown = check["upper_readers"]["avx2"]["abstained_without_deterministic_witness"]
                witness_rows.append([scope, bit, r["denominator"], r["excluded_actions"], r["all_deterministic"],
                                     r["all_randomized"], unknown])
                if panel=="census":
                    schedule = sparse.calibrated(family,bit,"avx2",upper)
                    budget_rows.append([family,bit,*schedule])
            m = Counter(mix["all"]["counts"])
            mixed_rows.append(mixed_table_row(scope,m))
            for key,record in mix.items():
                if key!="all":
                    doc_totals.update(record["counts"])
    mixed_rows.append(mixed_table_row("Natural document/family scopes",doc_totals))
    table("Pure physical records at matched prices",
          ["Scope","Bits","Menus","Native direct","Sparse offset","Sparse AVX2","Ideal top-K",
           "Only native vs AVX2","Only AVX2 vs native"],pure_rows)
    table("Sparse AVX2 certificates on the fixed calibration schedule",
          ["Family","Bits","0 files","1 file","2 files","3 files","6 files"],budget_rows)
    table("Identical sparse bytes and forward-KL regret",
          ["Scope","Bits","Menus","Excluded actions","All deterministic excluded","All randomized excluded",
           "AVX2 abstentions without a deterministic witness"],witness_rows)
    table("Mixed physical record at the eight-bit ceiling",
          ["Scope","Menus","Point adequate","Offset releases","AVX2 releases","Pure AVX2 releases",
           "Mixed gains vs pure AVX2","Mixed losses vs pure AVX2"],mixed_rows)


def mixed_table_row(scope, counts):
    return [scope,counts["menus"],counts["point_adequate"],counts["offset_release"],counts["avx2_release"],
            counts["pure_avx2_release"],counts["avx2_vs_avx2/mixed_only"],counts["avx2_vs_avx2/pure_only"]]



def paid_header_table():
    bitmap = load_replay("identity_control", "census/mixed-record/bitmap/replay.py")
    native = load_replay("paid_header_control", "census/native-header-control/replay.py")
    rows = []
    for family in controlled.FAMILIES:
        matched = bitmap.collect("census", family)
        decisions, _ = native.collect("census", family)
        methods = native.summarize(decisions)["methods"]
        for mode in ("offset", "avx2"):
            counts = [sum(row[i] <= controlled.GAMMA for row in matched["all", mode]) for i in range(4)]
            rows.append([family, mode, len(decisions), methods["native"]["old"], methods["native"]["new"],
                         counts[0], counts[1], methods["indexed_"+mode]["new"],
                         counts[2], counts[3], methods["bitmap_"+mode]["new"]])
    table("Eight-bit storage with compact token IDs and the paid normalizer",
          ["Family", "Sparse kernel", "Menus", "Native scale", "Native two fields", "Sparse ID64",
           "Mixed ID64 scale", "Mixed ID64 two fields", "Sparse bitmap", "Mixed bitmap scale",
           "Mixed bitmap two fields"], rows)


def heldout_layout_table():
    study = load_replay("heldout_layout", "heldout-layout/header-control/portable.py")
    decisions = study.original_menu_rows()
    keys = ("bitmap.offset", "bitmapmix.offset", "bitmap.avx2", "bitmapmix.avx2", "native8")
    rows = []
    for family in study.FAMILIES:
        for panel in study.PANELS:
            group = [r for r in decisions if (r["family"], r["panel"]) == (family, panel)]
            counts = [sum(bool(r["eligible"][key]) for r in group) for key in keys]
            rows.append([family, panel, len(group), *counts])
    table("Registered transfer to nine feed-forward projection recipes",
          ["Teacher", "Source", "Menus", "Pure offset", "Mixed offset", "Pure AVX2", "Mixed AVX2", "Native"], rows)


def publisher_table():
    records = json.loads((HERE / "publisher-qa/rows-results.json").read_bytes())
    results = json.loads((HERE / "publisher-qa/results.json").read_bytes())
    controlled.require(controlled.digest(HERE / "publisher-qa/rows-results.json") == results["rows_results_sha256"],
                       "Publisher QA row digest differs")
    rows = []
    for family in ("smol360", "lfm350"):
        for publisher in ("bartowski", "mradermacher", "quantfactory"):
            selected = [r for r in records if r["family"] == family and r["model"] == publisher]
            controlled.require(len(selected) == len({r["id"] for r in selected}) == 48,
                               "Publisher QA title coverage differs")
            rows.append([family, publisher, *(f"{fmean(r[key] for r in selected):.6f}"
                         for key in ("kl", "first_nll", "sequence_nll")),
                         *(f"{100*fmean(r[key] for r in selected):.3f}" for key in ("em", "f1"))])
    table("SQuAD, one question per title", ["Family", "Publisher", "KL", "First-token NLL",
          "Full-answer NLL", "EM (%)", "F1 (%)"], rows)


def third_purchase():
    trial = load_replay("gemma_portable", "service-trial/replay.py")
    outcomes = trial.replay()
    rows = []
    for label, panel in outcomes.items():
        rates = trial.rates(panel)
        n = [v for k,v in panel["menus"].items() if k != trial.MATCHED]
        errors = [sum(x["methods"][m]["point_status"] == "wrong" for x in n) for m in trial.KINDS]
        rows.append([label,len(n),*(rates[m] for m in trial.KINDS),*errors])
    table("Prospective publisher purchase on Gemma 3",
          ["Panel","Triples","Native","Pure","Mixed","Native point errors","Pure point errors","Mixed point errors"],rows)

    folder = HERE / "heldout-layout/real-menu-witness"
    witness = load_replay("quantized_menu_bounds", "heldout-layout/real-menu-witness/frontier.py")
    verified = json.loads((folder/"verified.json").read_bytes())["menus"]
    frontier = witness.report()
    if frontier != json.loads((folder/"frontier.json").read_bytes()):
        raise ValueError("Recomputed physical menu frontier differs from archive")
    grouped = {}
    for key, r in verified.items():
        w,=set(r["worlds"])-{"source"}
        a,b=w.split("-")
        f = frontier[key]
        data = (r["worlds"]["source"][1][b][0],r["worlds"][w][1][a][0],
                r["lottery"][0], f["pure"]["bitmap.avx2"]["lottery"][0], f["authentic_mixed_upper"]["bitmapmix.offset"])
        grouped.setdefault(w,[]).append(data)
    table("Finite physical alternatives at the same cost on LFM RFC",
          ["Winner to rival","Triples","Original lead","Alternative lead","Lottery lower, two worlds",
           "Lottery lower, full cell","Mixed upper"],
          [[w,len(vals),*(f"{min(z):.9f}" for z in zip(*vals))] for w,vals in sorted(grouped.items())])

    prices = load_replay("gemma_service_prices", "service-trial/benchmark/prices.py")
    raw = json.loads((HERE/"service-trial/records/timings.json").read_bytes())
    times = prices.summary(raw)["medians"]
    table("Gemma guaranteed services, median wall seconds across three actual repeats",
          ["Panel/request","Service","Candidate forwards (s)","Reader incl fallback (s)","All-in (s)","Teacher calls"],
          [[key,k,f'{r["candidate_live_s"]:.2f}',f'{r["robust_incremental_s"]:.2f}',f'{r["robust_all_s"]:.2f}',
            r["robust_teacher_calls"]] for key,group in times.items() for k,r in group.items()])


def main(*, public_menu=True, public_timing=True, late_numbers=(27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45)):
    late = None
    if late_numbers:
        late = load_replay("late_core_tables","external-demand/late_tables.py")
        late.require_inputs(late_numbers)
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
    packet_tables()
    paid_header_table()
    heldout_layout_table()
    third_purchase()
    publisher_table()
    load_replay("released_result_tables", "released-results.py").show(HERE, table, load_replay)
    load_replay("public_workload_tables", "external-demand/paper_tables.py").show(HERE, table, load_replay, menu=public_menu, timing=public_timing)
    if late is not None:
        late.show(table,late_numbers)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through",type=int,choices=(26,28,30,32,34,36,40,41,42,43,44,45),default=45,
                        help="render version 26, 28, 30, 32, 34, 36, 40, 41, or the full 45-table collection")
    main(late_numbers=range(27,parser.parse_args().through+1))

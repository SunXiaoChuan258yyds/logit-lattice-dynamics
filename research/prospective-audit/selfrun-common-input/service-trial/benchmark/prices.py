"""Standard-library replay of real request-stage wall times and teacher calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

KINDS = ("direct","pure","mixed","native","fp32")


def seconds(stages, *keys):
    return math.fsum(stages[k]["wall_s"] for k in keys)


def service_rows(raw):
    assert raw["complete"] and len(raw["jobs"]) == 12
    seen, rows = set(), []
    for job in raw["jobs"]:
        panel, request, rep = job["panel"], job["request"], job["repeat0"]
        assert panel in ("early","late") and request in ("single","batch") and rep in range(3)
        assert (panel,request,rep) not in seen
        seen.add((panel,request,rep))
        shift = (int(panel=="late")+rep)%4
        assert job["order"] == list(KINDS[shift:4]+KINDS[:shift])
        assert len(job["candidates"]) == (3 if request=="single" else 7)
        assert job["menus"] == (1 if request=="single" else 35)
        candidate = seconds(job["common"],*job["candidates"])
        parts = seconds(job["common"],"candidate_partitions")
        for k in KINDS:
            m = job["methods"][k]
            stages = m["stages"]
            fallback_calls = m["fallback_teacher_calls"]
            assert int("fallback_teacher" in stages) == int("fallback_score" in stages) == fallback_calls
            assert int("teacher" in stages) == m["direct_teacher_calls"] == int(k=="direct")
            if k in ("pure","mixed","native"):
                unresolved = sorted(n for n, values in m["certified"]["eligible"].items() if not values)
                assert sorted(m["unresolved"]) == unresolved and fallback_calls == int(bool(unresolved))
                assert m["fallback_candidates"] == sorted({a for n in unresolved for a in n.split("/")})
                assert set(m["final"]) == set(m["point"]) == set(m["certified"]["eligible"])
                assert all(m["final"][n] == (m["certified"]["eligible"][n] or m["fallback"]["eligible"][n])[0]
                           for n in m["final"])
            calls = m["direct_teacher_calls"]+fallback_calls
            fallback = seconds(stages,"fallback_teacher","fallback_score") if fallback_calls else 0.
            read = seconds(stages,"teacher" if k=="direct" else "read")
            packet = seconds(stages,"certify")
            point = seconds(stages,"point")
            rows.append(dict(panel=panel,request=request,repeat0=rep,method=k,menus=job["menus"],
                        candidate_live_s=candidate,partitions_s=parts,read_or_teacher_s=read,
                        cert_s=packet,point_s=point,
                        fallback_teacher_s=seconds(stages,"fallback_teacher") if fallback_calls else 0.,
                        fallback_score_s=seconds(stages,"fallback_score") if fallback_calls else 0.,
                        unresolved=len(m.get("unresolved",[])),
                        fallback_teacher_calls=fallback_calls,robust_teacher_calls=calls,
                        point_teacher_calls=m["direct_teacher_calls"], point_incremental_s=read+point,
                        robust_incremental_s=read+parts+packet+fallback, point_all_s=candidate+read+point,
                        robust_all_s=candidate+read+parts+packet+fallback))
    return rows


def summary(raw):
    rows = service_rows(raw)
    outputs = {}
    for panel in ("early","late"):
        for request in ("single","batch"):
            group = [r for r in rows if r["panel"] == panel and r["request"] == request]
            out = {}
            for kind in KINDS:
                items = [r for r in group if r["method"]==kind]
                fields = [k for k in items[0] if k.endswith("_s") or k.endswith("_calls") or k=="unresolved"]
                out[kind] = {k:median([it[k] for it in items]) for k in fields}
                if kind != "direct":
                    writer = raw["writer"][panel][kind]
                    assert writer["calls"] == 1
                    out[kind]["writer_teacher_s"] = seconds(writer["stages"],"teacher")
                    out[kind]["writer_packet_s"] = seconds(writer["stages"],"write")
                    out[kind]["bytes"] = sum((r["8"] if kind=="native" else r)["bytes"]
                                             for r in writer["receipts"].values())
            for kind in KINDS[1:]:
                saved = out["direct"]["robust_all_s"] - out[kind]["robust_all_s"]
                setup = out[kind]["writer_teacher_s"] + out[kind]["writer_packet_s"]
                # Actual measured one-off initializers. Already-open logger/native
                # worker and provider model-open costs common to both workloads
                # are shown in raw metadata. Pure needs qeval; native needs scalar.
                init_keys = ({"pure":["qeval_init"],"mixed":["qeval_init","scalar_writer_init"],
                              "native":["scalar_writer_init"],"fp32":[]})[kind]
                fixed = setup + seconds(raw["setup"], *init_keys)
                out[kind]["writer_with_init_s"] = fixed
                out[kind]["first_strict_robust_break_even_reuses"] = math.floor(fixed/saved)+1 if saved>0 else None
                out[kind]["first_strict_robust_break_even_warm_runtime"] = math.floor(setup/saved)+1 if saved>0 else None
            outputs[panel+"/"+request] = out
    return dict(raw_repeats=rows,medians=outputs,setup=raw["setup"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    data = args.timings.read_bytes()
    stats = summary(json.loads(data))
    stats["timings_sha256"] = hashlib.sha256(data).hexdigest()
    if args.json:
        blob = (json.dumps(stats,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        if args.json.exists():
            assert args.json.read_bytes()==blob
        else:
            args.json.write_bytes(blob)
    print("panel/request method  candidates  read/teacher  partitions  certificate  fallback  all-in  point-only  teacher calls")
    for cell, methods in stats["medians"].items():
        for kind,r in methods.items():
            print(cell,kind, *(f"{x:.4f}" for x in (r["candidate_live_s"],r["read_or_teacher_s"],r["partitions_s"],
                    r["cert_s"],r["fallback_teacher_s"]+r["fallback_score_s"],r["robust_all_s"],r["point_all_s"])),
                  r["robust_teacher_calls"])

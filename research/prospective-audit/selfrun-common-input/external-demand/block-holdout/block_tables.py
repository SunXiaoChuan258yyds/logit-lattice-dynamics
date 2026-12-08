"""Compute the registered storage/call accounting and print reproducible decision and service tables."""
from fractions import Fraction as F
from math import ceil
from statistics import mean,median
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_bytes())

def accounting():
    s=read(HERE/"sealed.json");t=read(HERE/"teacher.json");weight=read(HERE/"weight.json")
    plan=read(HERE/"draw.json");timing=read(HERE/"timing.json");reveal=read(HERE/"reveal.json")
    rows=list(s["blocks"].values());A=sum(x["writer_source_bytes"] for x in rows);E=sum(x["bytes"] for x in rows)
    forwards={name:read(HERE/"forwards"/(name+".json")) for name in plan["weights"]}
    charges={}
    for k in (1,4,16,32):
        # Each direct fixed-budget file pays the same literal header, identities and SHA as the framed prefix comparator.
        charges["literal_"+str(k)]=dict(native_source_bytes=16*k*496648,buyer_teacher_bytes=16*(8+48+8*k+k*496648+32),
                                       informative_positions=16*k,context_header_bytes_once=s["external_header_bytes"])
    charges["count"]=dict(native_source_bytes=A,buyer_teacher_bytes=E,informative_positions=512,
                         writer_wall_seconds=sum(x["writer_seconds"] for x in rows),writer_cpu_seconds=sum(x["writer_cpu"] for x in rows))
    charges["exact_same_count_bytes"]=dict(native_source_bytes=sum(x["exact_examined_source_bytes"] for x in rows),
                         buyer_teacher_bytes=sum(x["exact_bytes"] for x in rows),informative_positions=sum(len(x["exact_positions"]) for x in rows),
                         writer_wall_seconds=sum(x["exact_build_seconds"] for x in rows),writer_cpu_seconds=sum(x["exact_build_cpu"] for x in rows))
    candidate={}
    for name,o in forwards.items():
        test=[r for r in o["arrays"] if r["chunk"] in plan["blocks"]]
        pilot=[r for r in o["arrays"] if r["chunk"] not in plan["blocks"]]
        assert len(test)==16 and len(pilot)==int(name=="i1")
        candidate[name]=dict(bytes=o["weight_bytes"],new_download=name=="i1",array_bytes=sum(a["bytes"] for a in test),
                            test_forwards=len(test),model_open_wall=o["opened_seconds"],model_open_cpu=o["opened_cpu"],
                            test_decode_wall=sum(a["decode_wall"] for a in test),test_decode_cpu=sum(a["decode_cpu"] for a in test),
                            pilot_forward=len(pilot),pilot_array_bytes=sum(a["bytes"] for a in pilot),
                            pilot_decode_wall=sum(a["decode_wall"] for a in pilot),pilot_decode_cpu=sum(a["decode_cpu"] for a in pilot))
    exposure={}
    for k in (1,2,3,4,8):
        exposure[k]=dict(literal=k*A,count=A+(k+1)*E,net_payload_saving=k*A-(A+(k+1)*E))
    first=timing["trials"][0]["runs"];real={}
    for m,sessions in first.items():
        real[m]={k:sum(r["charge"][k] for r in sessions) for k in sessions[0]["charge"]}
    return dict(header_bytes_once=s["external_header_bytes"],native_teacher_payload_retrieved=t["successful_response_payload_bytes"],
                teacher_requests=t["successful_http_ranges"],teacher_attempts_with_errors=t["attempts_with_errors"],teacher_wall=t["transfer_seconds"],
                teacher_process_cpu=t["process_cpu_seconds"],pilot=reveal["pilot"]["cost"],
                paid_i1_payload=weight["successful_response_payload_bytes"],weight_requests=weight["successful_http_ranges"],
                weight_attempts_with_errors=weight["attempts_with_errors"],resumed_weight_process_wall=weight["transfer_seconds"],
                resumed_weight_process_cpu=weight["process_cpu_seconds"],
                weight_transfer_scope="The initial 204 downloaded segments were retained after an outage. The process timer covers the resumed segment. Add 128 bytes for four successful endpoint probes; failed partial response payloads were not metered. See TRANSFER.md.",
                candidate=candidate,candidate_total_weight_bytes=sum(x["bytes"] for x in candidate.values()),
                new_target_forward_arrays=sum(x["array_bytes"] for x in candidate.values()),
                new_target_decode_wall=sum(x["test_decode_wall"] for x in candidate.values()),new_target_decode_cpu=sum(x["test_decode_cpu"] for x in candidate.values()),
                candidate_baselines="Public lookup and constant-publisher/file-size policies use no local forward. The fixed-prefix sample can request fewer output vectors in a forward; an independent cheaper restricted-mask forward was not timed.",
                policy_input_accounting=charges,repeated_full_panel_payloads=exposure,break_even=(A+E)//(A-E)+1,
                economics="For K full repeated accesses to an existing literal file, direct K*A versus count A+E+K*E. A common one-time network fetch and token table, candidate generation and file system metadata are outside this differential. The direct native reader can also retain its computed menu answers for identical future requests.",
                measured_service_charge_per_two_sessions=real,measured_wall_difference=timing["paired_differences"]["wall"],
                measured_cpu_difference=timing["paired_differences"]["cpu"])

def tables():
    report=read(HERE/"results.json");cost=accounting()
    print("Policy | eligible menus | native winner | mean excess (nat)")
    for name,s in report["results"]["all"].items():print(f"{name:22} {s['n']:3} {s['correct']:3} {s['mean_excess']:.9f}")
    print("Block | four-menu excess reduction | native-matched prefix | decisions [April 1,2,3; October]")
    for b in report["blocks"]:print(b["chunk"],f"{float(F(b['net'])):+.9f}",b["exact_prefix"]," ".join(m["decision"] for m in b["menus"]))
    print("Primary",report["paired"]);print("Interval coverage",report["pair_interval_counts"])
    print("Measured two-session charges",cost["measured_service_charge_per_two_sessions"])
    print("Paired native minus certified seconds",cost["measured_wall_difference"],cost["measured_cpu_difference"])
if __name__=="__main__":
    destination=HERE/"costs.json";ledger=accounting()
    if destination.exists():
        assert read(destination)==json.loads(json.dumps(ledger))
    else:
        with destination.open("x",encoding="utf8",newline="\n") as fp:
            fp.write(json.dumps(ledger,indent=2,allow_nan=False)+"\n")
    tables()

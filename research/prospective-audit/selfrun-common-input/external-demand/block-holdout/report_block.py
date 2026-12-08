"""Render the measured outcomes, including failures or ties, without changing any comparison rule."""
from fractions import Fraction as F
from statistics import median
from plan import HERE,read

def build():
    result=read(HERE/"results.json");cs=read(HERE/"costs.json");timing=read(HERE/"timing.json")
    p=result["paired"];s=result["results"]["all"];pc=p["positive_fraction"];oc=p["oracle_reversals"]
    e=cs["policy_input_accounting"];b=cs["measured_service_charge_per_two_sessions"]
    panels=["April target/naive","April target-B/Bartowski","April target-U/Unsloth","October three makers"]
    lines=["# Selection on withheld WikiText blocks","",
        f"A simultaneous family of {sum(result['pair_interval_counts'].values())} candidate contrasts covered {result['pair_interval_counts'].get('covered',0)} native differences. Of 64 public-menu replays, the registered buyer issued {result['switches']} switches away from the published corpus winner. {result['improving_switches']} improved the local native decision. It withheld {result['withheld']} proposed switches. The point minimizer passed the strict test on {result['strict']}/64 menus and the tolerance test on {result['gamma']}/64.","",
        f"Across the 16 equally weighted blocks, the operational policy improved {p['public_improvements']}, worsened {p['public_worsenings']} and tied {p['ties']}. Mean reduction in excess KLD was {p['mean']:.9f} nat and the median was {p['median']:.9f}. The leave-one-block-out means range from {min(p['leave_one_out_means']):.9f} to {max(p['leave_one_out_means']):.9f}. The exact 95% finite-population interval for strictly improved blocks is {pc['integer_limits'][0]}–{pc['integer_limits'][1]} of 370 ({pc['fraction_limits'][0]:.2%}–{pc['fraction_limits'][1]:.2%}). At least one true public reversal over 0.0001 nat was possible in {oc['successes']}/16 blocks, with a 95% interval of {oc['integer_limits'][0]}–{oc['integer_limits'][1]} of 370.","",
        "## Competing selection rules","",
        "| Rule | Menus | Local native winner | Mean excess, nat |",
        "|---|---:|---:|---:|"]
    labels={"public":"Public corpus ranking","operational":"Registered certified switch","point":"Unrestricted count point estimate","large_file":"Larger GGUF","old_block_pilot":"Old block 147 pilot",
            "literal_same_bytes":"Literal prefix at actual count size","literal_common_cap":"One literal row at the common cap","exact_same_bytes":"Exact compressed prefix at actual count size",
            "native_4":"Four literal rows","native_16":"Sixteen literal rows","native_full":"All 32 literal rows",
            "targeted_publisher":"Targeted publisher (April)","always_oct-bartowski":"Always Bartowski (October)","always_unsloth":"Always Unsloth (October)","always_i1":"Always mradermacher (October)"}
    for k,label in labels.items():
        d=s[k];lines.append(f"| {label} | {d['n']} | {d['correct']} | {d['mean_excess']:.9f} |")
    lines.extend(["","Each decision uses exactly 32 registered source positions in one window. For each source menu the following counts give the published winner, certified policy, and compressed native prefix that reached the local native minimum.","","| Menu | Public | Certified | Compressed prefix |","|---|---:|---:|---:|"])
    for label,key in zip(panels,("april1","april2","april3","october")):
        d=result["results"][key];lines.append(f"| {label} | {d['public']['correct']}/16 | {d['operational']['correct']}/16 | {d['exact_same_bytes']['correct']}/16 |")
    changes=[(r["chunk"],panels[m["menu"]],m["policies"]["public"],m["policies"]["operational"],float(F(m["public_to_operational"]))) for r in result["blocks"] for m in r["menus"] if m["decision"]=="switch"]
    if changes:
        lines.extend(["","| Block | Menu | Public | Certified | Realized KLD reduction |","|---:|---|---|---|---:|"])
        for c,menu,old,new,gain in changes:lines.append(f"| {c} | {menu} | {old} | {new} | {gain:+.9f} |")
    lines.extend(["","| Block in draw order | Mean gain over four menus, nat | Improved switches | Exact prefix rows |","|---:|---:|---:|---:|"])
    for block in result["blocks"]:
        switches=sum(m["decision"]=="switch" and F(m["public_to_operational"])>0 for m in block["menus"])
        lines.append(f"| {block['chunk']} | {float(F(block['net'])):.9f} | {switches} | {block['exact_prefix']} |")
    wall={mode:median(sum(s["wall"] for s in t["runs"][mode]) for t in timing["trials"]) for mode in ("A","B")}
    cpu={mode:median(sum(s["cpu"] for s in t["runs"][mode]) for t in timing["trials"]) for mode in ("A","B")}
    lines.extend(["","## What was paid","",
        f"The 16 count files total {e['count']['buyer_teacher_bytes']:,} bytes and consumed {e['count']['native_source_bytes']:,} source bytes during the first write. The 16 matched exact files total {e['exact_same_count_bytes']['buyer_teacher_bytes']:,} bytes for {e['exact_same_count_bytes']['informative_positions']} rows, from {e['exact_same_count_bytes']['native_source_bytes']:,} source bytes examined. One literal row fits the prespecified 512-KiB cap in every block. None fits the actual count file's size. The common historical token table is {cs['header_bytes_once']:,} bytes.","",
        f"Retrieving the teacher used {cs['teacher_requests']} successful range requests for {cs['native_teacher_payload_retrieved']:,} bytes. Seven weights were resident. The new i1 object cost {cs['paid_i1_payload']:,} successfully transferred model bytes; an interruption is itemized in [the transfer log](TRANSFER.md). Eight models produced 128 held-out forwards and {cs['new_target_forward_arrays']:,} bytes of candidate arrays. Measured decode time summed to {cs['new_target_decode_wall']:.1f} wall seconds and {cs['new_target_decode_cpu']:.1f} CPU seconds. The separate i1 calibration forward is charged in costs.json. A public lookup required no new local model or teacher access.","",
        f"The actual four-block workload returned choices for three April pairs, followed by a distinct October menu. Both services requested {b['A']['candidate_bytes']:,} candidate-array bytes in {b['A']['candidate_opens']} opens per two sessions. The count service requested {b['A']['teacher_bytes']:,} teacher-cache bytes; the exact service requested {b['B']['teacher_bytes']:,} native bytes. In four counterbalanced warm repetitions, the median exact-minus-certified wall difference was {timing['median_difference']['wall']:+.3f} seconds and the median CPU difference was {timing['median_difference']['cpu']:+.3f} seconds. The four individual wall differences were "+", ".join(f"{x:+.3f}" for x in timing['paired_differences']['wall'])+". Positive differences favor the count service. The source consolidation and warmup are itemized separately in timing.json.","",
        f"From a common existing literal source, one complete comparison costs {cs['repeated_full_panel_payloads']['1']['literal']:,} literal bytes versus {cs['repeated_full_panel_payloads']['1']['count']:,} count-build-and-read bytes. The simple K-complete-read payload calculation first favors preparing a count record at K={cs['break_even']}. This calculation assumes fresh scoring requests. Fixed identical requests can cache the score answers themselves.","",
        "These requests replay historical maker menus on withheld parts of one teacher corpus. The two stages of uncertainty concern the independent writer coins for the prespecified menus, and the sample of eligible WikiText blocks. Neither counts individual positions, menus sharing a block, nor customers as independent draws."])
    lines.extend(["",f"The two-session median wall times were {wall['A']:.3f} s for the certified buyer and {wall['B']:.3f} s for exact native scoring. The corresponding process CPU medians were {cpu['A']:.3f} s and {cpu['B']:.3f} s."])
    return "\n".join(lines)+"\n"
if __name__=="__main__":
    content=build().encode();dest=HERE/"RESULTS.md"
    if dest.exists():assert dest.read_bytes()==content
    else:dest.write_bytes(content)

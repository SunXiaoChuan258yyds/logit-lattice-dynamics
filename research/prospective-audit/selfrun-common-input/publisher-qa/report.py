"""Render compact publisher and QA decision tables from the revealed measurements."""
from inputs import FAMILIES, HERE, PUBS, read


def main():
    data=read(HERE/"results.json")
    forecasts=read(HERE/"forecasts.json")["families"]
    lines=["# Publisher QA outcomes","",
           "The panel contains 48 titles, one question per title, eight evaluated model files and two complete publisher menus. Each teacher and candidate produced a raw greedy answer for every title.",
           "","| Family | Publisher | Mean KL | First-token NLL | Whole-answer NLL | NLL/token | EM (%) | F1 (%) |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for f in FAMILIES:
        fam=data["families"][f]
        for n in ("teacher",*PUBS):
            m=fam["model_metrics"][n]
            v=lambda tag:m[tag]["mean"]
            lines.append(f"| {f} | {n} | {v('kl'):.6f} | {v('first_nll'):.4f} | {v('sequence_nll'):.4f} | {v('token_nll'):.4f} | {100*v('em'):.2f} | {100*v('f1'):.2f} |")
    lines+=["","| Family | Bits | Native / qeval bytes | Midpoint | qeval | Paired native | Separate native | Sparse common offset | Sparse AVX2 |",
            "|---|---:|---:|---|---|---|---|---|---|"]
    for f in FAMILIES:
        fam=data["families"][f]
        for b,o in fam["outcomes"].items():
            t=forecasts[f]["tiers"][b]
            def label(k):
                decision=o[k]
                if decision["pick"] is None:
                    return "abstain"
                return decision["pick"]+(" (qualifies)" if decision["qualifies"] else " (miss)")
            labels=[label(x) for x in ("midpoint","matched_qeval","paired","separate","sparse_offset","sparse_avx2")]
            lines.append(f"| {f} | {b} | {t['native_bytes']:,} / {t['topk_bytes']:,} | "+" | ".join(labels)+" |")
    lines+=["","The registered primary tolerance is 0.0001 nat. Whole-answer NLL averages the unnormalized sequence sums over titles. NLL/token divides total NLL by the total number of first-gold tokens. EM and F1 maximize over all gold answers for each question.",""]
    for f in FAMILIES:
        s=data["families"][f]
        blank=[s["receipts"][n]["blank_answers"] for n in PUBS]
        lines.append(f"- For {f}, the dense KL winner set is {', '.join(s['kl_winners'])} and the greedy F1 winner set is {', '.join(s['f1_winners'])}. The three publishers produced {min(blank)}–{max(blank)} blank answers among the 48 fixed prompts.")
        for k in s["kl_winners"]:
            for z in s["f1_winners"]:
                if k==z:
                    continue
                pair="/".join(sorted((k,z)))
                t=s["contrasts"][pair]["f1"]
                sign=1 if pair.startswith(z+"/") else -1
                lo,hi=sorted([sign*100*x for x in t["percentile95"]])
                lines.append(f"  F1 difference ({z} minus {k}): {sign*100*t['mean']:.2f} percentage points, paired-title 95% interval [{lo:.2f}, {hi:.2f}].")
    ok=sum(data["families"][f]["outcomes"]["8"][m]["qualifies"] is True for f in FAMILIES for m in ("midpoint","matched_qeval"))
    cert=sum(data["families"][f]["outcomes"]["8"]["paired"]["pick"] is not None for f in FAMILIES)
    lines+=["",f"The two eight-bit point rules made {ok}/4 qualifying choices. The paired native rule certified {cert}/2 eight-bit menus.",
            "","The fixed development sample is public. The 10,000 paired-title resamples quantify panel sensitivity. Mean scores, all publisher-pair contrasts and their percentile intervals are in [results.json](results.json). Original answers and individual token losses are in [rows-results.json](rows-results.json)."]
    (HERE/"OUTCOMES.md").write_bytes(("\n".join(lines)+"\n").encode())


if __name__=="__main__":
    main()

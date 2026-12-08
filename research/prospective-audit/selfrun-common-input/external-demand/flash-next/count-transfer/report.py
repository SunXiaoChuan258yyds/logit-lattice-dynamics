"""Render the stored Flash and Qwen comparisons with the Python standard library."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
LABEL={"count":"Stochastic counts","nearest":"Nearest counts",
       "sample_count_budget":"Categorical, count cap","sample_nearest_budget":"Categorical, nearest cap"}


def value(x,key):
    return x[key]["value"]


def tables():
    data=(HERE/"results.json").read_bytes()
    r=json.loads(data)
    check=json.loads((HERE/"verification.json").read_bytes())
    assert hashlib.sha256(data).hexdigest()==check["results_sha256"] and check["identical_physical_contrasts"]==44
    all_rows=r["scopes"]["all"]["methods"]
    lines=["# Count and categorical writers on Flash-Next","","The paired native mean is **+0.009140285655 nat per position** "
           "(turboderp minus XeStrata) on the 40 registered Flash-Next positions. The first stochastic count archive uses "
           "62,336 bytes versus 466,255 bytes for the earlier exact native record. Across 128 count-writer realizations, "
           "the pooled choice and all ten document choices agree with the source. The 18-bit categorical control gives the same pooled "
           "decision in all 128 realizations at either byte cap. On document 9 it selects the wrong file in 37/128 and "
           "43/128 draws. [Preregistered transfer](PROTOCOL.md) · [Existing scoring study](../scorer-transfer/README.md).","",
           "## Physical messages and pooled accuracy","",
           "| Writer | Bytes | Samples per row | Unspent B | First estimate | Mean absolute error | Conditional SD | Expected excess upper |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,x in all_rows.items():
        a=r["archives"][name]
        lines.append(f"| {LABEL[name]} | {a['bytes']:,} | {a.get('k','n/a')} | {a.get('unspent','n/a')} | "
                     f"{value(x,'first_physical'):+.9f} | {x['mean_absolute_error']:.6g} | {x['sd']:.6g} | "
                     f"{value(x,'expected_excess_upper'):.6g} |")
    lines+=["","The randomized estimators have the same pooled expectation, "
            f"{value(all_rows['count'],'expectation'):+.12f}. Its difference from native is "
            f"{value(all_rows['count'],'bias'):+.4g} nat. The nearest record has one outcome. Its expected excess on a "
            "fixed pair is exactly its measured excess. All physical sizes include row identities, vocabulary, source "
            "identity, exact active masses and integrity checks. The categorical allocations charge the complete "
            "directory and every partial byte. The realized count budget can vary on other draws. [Message hashes](archives.json).","",
            "## Document-level conditional risk","",
            "Each of the ten rows uses four positions. The expectation column applies to the three randomized estimators. "
            "The nearest column gives its deterministic estimate. Each randomized cell shows conditional SD, the upper bound "
            "on expected excess in nats, and the count of strictly wrong draws out of 128. Every tied-draw count is zero.","",
            "| Document | True native G | Expected stochastic G | Nearest G | Count SD / upper / wrong | 680 IDs SD / upper / wrong | 483 IDs SD / upper / wrong |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    docs={n:s["methods"] for n,s in r["scopes"].items() if n!="all"}
    for doc,methods in docs.items():
        count=methods["count"]
        cells=[doc,f"{value(count,'native'):+.9f}",f"{value(count,'expectation'):+.9f}",
               f"{value(methods['nearest'],'first_physical'):+.9f}"]
        for name in ("count","sample_count_budget","sample_nearest_budget"):
            x=methods[name]
            cells.append(f"{x['sd']:.3g} / {value(x,'expected_excess_upper'):.3g} / {x['strict_flips']}")
        lines.append("| "+" | ".join(cells)+" |")
    lines+=["","The count-writer bound is below 0.0001 nat on all ten documents. "
            "Each categorical budget meets that bound on one document. The two categorical "
            "budgets give 38 and 48 document-level wrong decisions in total across the 128 common draws. "
            "Averaging the four-position decisions answers a different question from making one pooled choice. "
            "The documents and their pooled mean reuse the same bytes. [Per-scope exact means, variances and all draws](results.json).","",
            "## Existing Qwen3.5-4B comparison","",
            "| Fixed pair | Writer | Native G | Expected G | Conditional SD | Expected excess upper | Measured mean excess | Strict flips / draws |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for pair,methods in r["qwen35_4b_reanalysis"].items():
        for name,x in methods.items():
            lines.append(f"| {pair} | {LABEL[name]} | {value(x,'native'):+.9f} | {value(x,'expectation'):+.9f} | "
                         f"{x['sd']:.5g} | {value(x,'expected_excess_upper'):.5g} | {x['mean_regret']:.5g} | "
                         f"{x['strict_flips']}/{x['draws']} |")
    lines+=["","The Qwen table reuses the registered 64 positions and three fixed menus. In the close target/naive pair, "
            "categorical sampling gives 37 and 38 reversals. The count writer has zero observed reversals; its analytic "
            "expected excess upper bound is 8.773e-8 nat per position. The other two count bounds are smaller. "
            "[Original count study](../../native-sufficiency/random-workload/RESULTS.md) · "
            "[Categorical controls](../../native-sufficiency/sample-workload/PROTOCOL.md).","",
            "## Estimator and verification","",
            "Write G for the mean native KLD contrast. Let m and v be the exact expectation and variance of a guessed "
            "contrast, with the teacher and both complete candidate arrays fixed. If G and m have the same nonzero sign, "
            "the one-sided Cantelli bound gives P(wrong) ≤ v/(v+m²) and expected excess ≤ |G|v/(v+m²). The reader selects "
            "the first file at ties. Deterministic records have their actual risk. These calculations use the complete "
            "offline inputs, and say nothing about model-to-model generalization. For the count method, the probability "
            "law fixes Q. For the categorical method it fixes K after the realized reference cap is set.","",
            "For count rounding, each independent coordinate contributes f(1−f)c²/Q² to the row variance, where f "
            "is the fractional part of Qp and c is the difference of the two midrange-centered candidate logits. "
            "For categorical sampling let M be the exact active mass, p the native teacher weights and u the difference "
            "of candidate logits. The independent K-draw variance per row is "
            "(M Σp u² − (Σp u)²)/K. The mean across n independent row streams has variance Σvᵢ/n². Integer "
            "dot products and fraction arithmetic preserve the dyadic inputs. The realized PCG64 sequences reproduce "
            "the finite experiment. The moment bounds assume ideal independent writer draws.","",
            "All 120 archived source rows were authenticated. Reapplying the pinned b13032 writer to each teacher "
            "reproduced its 40 native byte rows. Both candidates reproduced all 960 native binary64 score fields. "
            "An independent physical reader obtained the same reduced fractions for each of the four messages and "
            "eleven scopes using only candidate logits and the physical count/sample records. [Physical verification](verification.json).","",
            "Reproduce on the pinned Windows x64 UCRT with the existing local Flash source rows. No model forward or download is needed.","",
            "~~~powershell","python -B transfer.py","python -B measure.py","python -B physical_check.py",
            "python -I -S -B report.py","~~~",""]
    return "\n".join(lines)


if __name__=="__main__":
    output=tables()
    (HERE/"README.md").write_bytes(output.encode())


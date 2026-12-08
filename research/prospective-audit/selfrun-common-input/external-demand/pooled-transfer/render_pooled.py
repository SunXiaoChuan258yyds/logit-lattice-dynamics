"""Render the registered single-file transfer and the local counterexamples without editing published outcomes."""
from fractions import Fraction as F
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def build():
    r=json.loads((HERE/"results.json").read_bytes());m=r["overall"];s=r["shared_source"];co=r["cost"]
    d=float(F(m["mean_contrast"]));lo,hi=m["approximate_95"]
    loh,hih=m["exact_hypergeom_total_limits"];freq=[x/354 for x in (loh,hih)]
    gain=[float(F(b["contrast"])) for b in r["blocks"]];jack=[float(F(v)) for v in m["leave_one_out"]]
    worst=min(r["blocks"],key=lambda b:F(b["contrast"]));best=max(r["blocks"],key=lambda b:F(b["contrast"]))
    label={"unsloth":"Unsloth Q4_K_M","oct-bartowski":"October Bartowski Q4_K_M","i1":"mradermacher i1-Q4_K_M"}
    lines=["# One file for 32 previously unvisited WikiText blocks","",
        f"The first panel fixed Unsloth as a single-file choice before this sample. The October public ranking chose Bartowski. The new panel's mean native KLD difference, Bartowski minus Unsloth, was {d:+.9f} nat. Under the registered ±0.0001 margin this is a {m['panel']}. The file with lowest mean among all three was {label[m['single_best']]}.","",
        f"The paired finite-population standard error was {m['finite_population_se']:.9f} nat and the approximate 95% t interval was [{lo:+.9f}, {hi:+.9f}] using 31 degrees of freedom. The full interval "+("cleared +0.0001 nat." if m["broad_positive"] else "did not clear +0.0001 nat.")+f" The median block contrast was {float(F(m['median_contrast'])):+.9f}. Leave-one-block-out means ranged from {min(jack):+.9f} to {max(jack):+.9f}. The endpoints of these textual contrasts were block {worst['chunk']} ({min(gain):+.9f}) and block {best['chunk']} ({max(gain):+.9f}).","",
        f"Unsloth beat Bartowski by more than 0.0001 nat on {m['material_benefit_blocks']}/32 blocks and lost by more than that margin on {m['material_harm_blocks']}/32. Inverting both hypergeometric tails gives {loh}–{hih} of the 354 eligible blocks for the material-benefit count ({freq[0]:.2%}–{freq[1]:.2%}). The mean interval is a survey approximation and remains sensitive to influential blocks. Each observation is one 32-position target inside a nonoverlapping 768-token window.","",
        "| Fixed file | Panel mean native KLD | Regret vs best single file | Block wins | Mean block-local regret | Worst block-local regret |",
        "|---|---:|---:|---:|---:|---:|"]
    for k in ("oct-bartowski","unsloth","i1"):
        lines.append(f"| {label[k]} | {float(F(m['candidate_means'][k])):.9f} | {float(F(m['single_file_excess'][k])):.9f} | {m['local_winner_counts'][k]} | {float(F(m['mean_local_regret'][k])):.9f} | {float(F(m['worst_local_regret'][k])):.9f} |")
    lines+=["","| Prespecified contrast estimate | Predicted, nat | Absolute error, nat |","|---|---:|---:|"]
    for k,v in m["locked_point_errors"].items():lines.append(f"| {k} | {float(F(v['predicted'])):+.9f} | {float(F(v['absolute_error'])):.9f} |")
    lines+=["","| Block | Bartowski minus Unsloth, nat | Lowest-KLD file | Leave-one-out mean, nat |","|---:|---:|---|---:|"]
    for row,x in zip(r["blocks"],jack):lines.append(f"| {row['chunk']} | {float(F(row['contrast'])):+.9f} | {label[row['local_winner']]} | {x:+.9f} |")
    lines+=["","## Acquisitions and computation","",
        f"The complete 256 selected ranges delivered {s['paid_bytes']:,} native bytes. The local lossless segments occupy {s['disk_bytes']:,} bytes. The transfer ledger records {s['failures']} failed requests and {s['observed_failed_bytes']:,} separately observed failed-response bytes. Acquisition took {s['wall']:.1f} wall seconds and {s['cpu']:.1f} process CPU seconds. The historical token header and all three existing weights were reused.","",
        f"The CPU-only b13032 run used at most four model threads and below-normal process priority. It executed 96 new 768-token forwards, totaling {sum(x['test_wall'] for x in co.values()):.1f} wall seconds and {sum(x['test_cpu'] for x in co.values()):.1f} process CPU seconds for decoding. Native scoring, native range reconstruction and row hashing took {sum(x['test_score_wall'] for x in co.values()):.1f} wall seconds. The three prior-block calibration forwards took another {sum(x['old147_wall'] for x in co.values()):.1f} wall seconds. Each reproduced all 32 earlier candidate-vector hashes and native KLD values using its original output mask. An independent sparse native scorer checked all twelve fields on one new row per block/model, totaling 1,152 scalar bit comparisons. The 3,072 new full-vocabulary row hashes and twelve native fields are in the signed per-candidate ledgers. Dense output persisted on disk was zero bytes.","",
        "The initial panel and its local model winners were known when this follow-up was posed. The one-file choices and competing estimates were fixed at d891ed1. The new simple-random sample and frozen coordinate frame were committed at ff6b8d7 before source range access. The reference comes from one public corpus. These replayed comparisons involve no observed external purchase.","",
        "Run `python -I -S pooled_results.py` against the tracked compact receipts to reconstruct every displayed selection and survey estimate. The public source, fixed weight identifiers and sampled ranges appear in sample.json and source.json. The local lossless native range files are independently fingerprinted there."]
    return "\n".join(lines)+"\n"
if __name__=="__main__":
    dest=HERE/"RESULTS.md";data=build().encode()
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)

"""Convert the verified numerical tables to the TeX cells used in the paper."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("brown", "movie_reviews")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render(tables, transformer):
    lines = ["% Rebuild with python experiments/paper_numbers.py"]
    write = lambda key, value: lines.append("\\newcommand{\\"+key+"}{"+value+"}")
    for domain, name in zip(DOMAINS, ("Brown","Movie")):
        verdict = load(tables/domain/"decision.json")
        with (tables/domain/"losses.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        selected = {r["metric"]:r for r in rows if float(r["h"])==16 and int(r["step"])==1024}
        write(name+"Rank", f"{verdict['ordered_gaps_mae'][0]:.4f}")
        write(name+"Oracle", f"{verdict['ordered_gaps_mae'][1]:.4f}")
        write(name+"Gain", f"{100*verdict['improvement']:.1f}\\%")
        for m,key in (("draw","Draw"),("ensemble","Mix"),("clean","Clean")):
            write(name+"Tab"+key, f"{float(selected[m]['mean']):.4f}")
    s=load(transformer)
    for arm,key in (("float-0","Float"),("shared-0.125","Fine"),("shared-12","Coarse"),
                    ("independent-12","Ind"),("fixed-12","Fix")):
        values=[]
        for domain in DOMAINS:
            for m in ("draw","mixture"):
                x=s[arm][domain]["change_0_32"][m]
                a,b=x["joint95"]
                values.append("$"+f"{x['mean']:+.3f}\\;[{a:+.3f},{b:+.3f}]"+"$")
        write(key+"Row"," & ".join(values))
    o=load(tables/"onset.json")
    write("ForecastRoot",f"{o['calibration_crossover']:.3f}")
    for idx,name in ((-2,"Lower"),(-1,"Upper")):
        a,b=o["crossed95"][idx]
        write(name+"Width",f"{o['grid'][idx]:.3f}")
        write(name+"Change","$"+f"{o['mean'][idx]:+.4f}\\;[{a:+.4f},{b:+.4f}]"+"$")
    for m,k in (("curve","Rank"),("fisher","Fisher"),("clean","Clean"),("secant","Secant")):
        write("Onset"+k, f"{o['scores'][m]['mae']:.4f}")
    write("MaxSpan",f"{o['largest_span']:.3f}")
    checkpoint = {(r["h"], r["source"]): r["metrics"]
                  for r in load(ROOT / "results/checkpoint/summary.json")}
    for h, name in ((1, "One"), (8, "Eight"), (32, "ThirtyTwo"), (128, "OneTwentyEight")):
        cells = []
        for domain in ("inaugural", "newsgroups"):
            metrics = checkpoint[h, domain]
            draw = metrics["draw_excess"]
            cells.extend((
                f"{metrics['forecast_excess']['mean']:.3f}",
                f"{draw['mean']:.3f} [{draw['lo']:.3f}, {draw['hi']:.3f}]",
                f"${metrics['ensemble_excess']['mean']:.3f}$",
            ))
        write("Checkpoint" + name, " & ".join(cells))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables",type=Path,default=ROOT/"tables")
    parser.add_argument("--transformer",type=Path,default=ROOT/"results/transformer/summary.json")
    parser.add_argument("--out",type=Path,default=ROOT/"paper/numbers.tex")
    args=parser.parse_args()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_bytes(render(args.tables,args.transformer).encode("utf-8"))

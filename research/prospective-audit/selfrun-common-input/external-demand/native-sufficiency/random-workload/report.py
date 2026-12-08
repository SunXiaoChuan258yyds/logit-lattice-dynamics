"""Render the registered per-pair outcomes directly from the complete JSON receipt."""
from runtime import HERE, load


def write_report(result):
    if result["status"]!="complete" or len(result["pairs"])!=3:
        raise ValueError("A complete matched panel is required")
    lines = [
        "# Random count caches on the 64-position Qwen3.5-4B panel","",
        "Each contrast is the mean KLD of the first file minus the second, in nats per scored position. "
        "A positive contrast selects the second file. The reference averages the archived binary64 scalar row KLDs exactly.","",
        "| Matched pair | Machine contrast | Expected minus machine | Conditional SD | First physical | Nearest physical |",
        "|---|---:|---:|---:|---:|---:|"]
    for x in result["pairs"]:
        pair = " / ".join(x["pair"])
        lines.append(f"| {pair} | {x['machine']['value']:+.9g} | {x['machine_bias']['value']:+.5g} | "
                     f"{x['std']:.5g} | {x['physical_first']['contrast']['value']:+.9g} | "
                     f"{x['physical_nearest']['contrast']['value']:+.9g} |")
    lines += ["","The 128 writer draws reuse the same realization across the six files. Each pair's conditional "
              "standard deviation follows from its exact dyadic rounding probabilities. Tied estimates select the first file.","",
              "| Matched pair | Mean signed error | Mean absolute error | Maximum absolute error | Strict flips | Ties | Regret > 0.0001 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for x in result["pairs"]:
        lines.append(f"| {' / '.join(x['pair'])} | {x['mean_error']:+.5g} | {x['mean_absolute_error']:.5g} | "
                     f"{x['maximum_absolute_error']:.5g} | {x['strict_flips']}/128 | {x['ties']}/128 | "
                     f"{x['regret_over_gamma']}/128 |")
    lines += ["","## Physical records","",
              "| Writer | Bytes | SHA-256 |","|---|---:|---|"]
    for r in result["archives"]:
        lines.append(f"| {r['file']} | {r['bytes']:,} | \u0060{r['sha256']}\u0060 |")
    lines += ["",f"The existing effective native record uses {result['effective_bytes']:,} bytes on these rows and "
              "preserves the reference score. The two count files support approximate fixed-menu comparisons with the recorded scalar arithmetic.",
              "","The panel has 16 fixed chunks and 64 positions. The 128 draws address writer variability conditional on "
              "these logits. They do not add corpus positions. The public identity of the seed makes the replay reproducible. "
              "A private-coin guarantee for a fixed candidate menu assumes that the menu is independent of the coins.",""]
    path = HERE/"RESULTS.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines),encoding="utf8")
    tmp.replace(path)


if __name__=="__main__":
    write_report(load(HERE/"results.json"))


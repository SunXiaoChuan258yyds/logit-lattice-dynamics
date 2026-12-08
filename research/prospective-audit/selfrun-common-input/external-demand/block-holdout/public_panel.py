"""Read the registered full-corpus baseline separately for each historical panel."""
from fractions import Fraction
from plan import HERE,PUBLIC,MENUS,read,freeze

def public_panel():
    plan=read(HERE/"draw.json")
    logs=read(PUBLIC/"sources/native-log-check.json")["records"]
    roster=read(PUBLIC/"sources/maker-menus.json")["groups"]["qwen3.5-4b-q4_k_m"]
    oct_scores={}
    for item in roster:
        name={"unsloth":"unsloth","bartowski":"oct-bartowski","mradermacher":"i1"}[item["quant"]["publisher"]]
        log=logs[item["run_id"]]
        assert log["file_sha256"]==plan["weights"][name]["sha256"]
        oct_scores[name]=log["native_mean"]
    panels=[{k:plan["public_kld"][k] for k in m} for m in MENUS[:3]]+[oct_scores]
    choices=[min(m,key=lambda k:Fraction(scores[k])) for m,scores in zip(MENUS,panels)]
    assert choices==["target","target-B","target-U","oct-bartowski"]
    return dict(panels=panels,choices=choices,explanation="The draw at 5d71471 incorrectly reused Unsloth's April score in October. The original registration d263a65 gave the correct October log and winner. This correction retains the original sampled blocks, positions and rounding coins. No candidate forward had begun.")

if __name__=="__main__":
    freeze(HERE/"public-panel.json",public_panel())

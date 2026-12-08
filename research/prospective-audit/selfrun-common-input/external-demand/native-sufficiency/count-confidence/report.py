"""Render the original fourteen-request reader experiment from its checked receipts."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def endpoint(value,up):
    grid=10**9
    p,q=int(value["numerator"]),int(value["denominator"])
    j=-((-p*grid)//q) if up else p*grid//q
    return f"{j/grid:+.9f}"


def show():
    r=read(HERE/"intervals.json")
    v=read(HERE/"validation.json")
    lines=["# Fixed-menu confidence from physical count messages","",
        "Both physical count messages identified every strict winner in the fourteen registered requests. This includes "
        "a joint 95% family covering the fourteen requests at both centers (28 intervals). Each augmented archive pays "
        "four extra bytes: Qwen3.5-4B uses 243,840 bytes, Flash-Next 62,340. The original count messages are recoverable "
        "byte for byte. The reader opened 188 distinct study inputs comprising those two messages, six Qwen candidate "
        "manifests and 96 forward arrays, two Flash candidate indexes and 80 candidate rows, the Flash frame and the "
        "vocabulary mapping. [Prior registration](PROTOCOL.md) · [Reader computation](intervals.json) · [Physical record hashes](archives.json).","",
        "## Simultaneous intervals","",
        "Contrasts are mean native KLD of A minus B in nats per position. Positive selects B. Both endpoints below are "
        "rounded outward. The table uses the family of 28, allowing either center to be consulted. The true native means "
        "were added only after the intervals were issued.","",
        "| Fixed request | Native A−B | Vocabulary-mean interval | Prior midrange interval | Strict choice |",
        "|---|---:|---:|---:|---|"]
    for name,s in r["requests"].items():
        cells=[name,f"{v['post_issue_truth_checks'][name]['actual_native']:+.9f}"]
        for center in ("vocabulary_mean","midranges"):
            x=s["methods"][center]["intervals"]["28"]
            cells.append(f"[{endpoint(x['lower'],False)}, {endpoint(x['upper'],True)}]")
        cells.append(s["methods"]["vocabulary_mean"]["intervals"]["28"]["strict_winner"] or "abstain")
        lines.append("| "+" | ".join(cells)+" |")
    lines+=["","Each prespecified center released all fourteen requests at the 0.0001-nat threshold. Every release "
        "also identified a strict winner. The individual and one-center simultaneous versions gave the same decisions. "
        "The nearest Qwen comparison, targeted versus naive, illustrates the difference between decision precision and "
        "score precision: the joint mean-centered interval identifies the naive winner while its width exceeds 0.0002 nat. "
        "Two sources and overlapping fixed documents do not provide 28 independent coverage tests.","",
        "## Coverage and inputs","",
        "The sampling guarantee is over ideal independent writer rounding at fixed Q, for candidate files and row "
        "requests fixed independently of those coins. A compressed message can be longer or shorter on another draw. "
        "Conditioning on its observed length or searching subsequently for a particular unregistered candidate "
        "does not follow from this guarantee. The existing seeded first records and their previous scores were public "
        "before this analysis. The 95% statement follows from the concentration inequality; the physical examples "
        "verify the reader and its decisions. [Proof and finite arithmetic guard](proof.tex).","",
        "The augmented flag occupies the old eight-byte magic and the updated 32-byte SHA authenticates the new "
        "payload. The extra FP32 endpoint is the maximum active native log probability, computed from the teacher before "
        "any candidate read. The cutoff supplies the lower endpoint −16. Each native mass was already stored exactly. "
        "The reader uses the actual candidate gauge and full scalar normalizer. It does not receive an active bitmap, "
        "the unrounded teacher probabilities, a variance estimate, previous measured gap or target NLL. All coefficients "
        "in the Hoeffding radius use the entire candidate vocabulary, including entries omitted from the realized file. "
        "A two-coordinate exhaustive example in the validator gives miss probability 3/16 for an improper zero-width "
        "shortcut when both positive weights round to zero. [Separate validation](validation.json).","",
        "## Reproduction","","From this directory on the archived Windows x64 UCRT replay host:","",
        "~~~powershell","python -B publish.py","python -B reader.py","python -I -S -B validate.py",
        "python -B check_reader.py","python -I -S -B report.py","~~~","",
        "The candidate-only reader can also evaluate one future pair from manifest-bound FP32 arrays. Use its individual "
        "interval for a single fixed pair, or supply an appropriate multiplicity guarantee for a larger predeclared family.","",
        "~~~powershell","python -B reader.py --native-pair qwen.qcert A-forward.json A-array-folder B-forward.json B-array-folder","~~~","",
        "The separately registered categorical interval study uses stratified Hoeffding and a sample-variance bound with "
        "all physical rates charged. [Categorical protocol](CATEGORICAL-PROTOCOL.md).",""]
    (HERE/"README.md").write_bytes("\n".join(lines).encode())


if __name__=="__main__":
    show()


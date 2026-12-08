"""Reconstruct each adverse world used by a positive menu and replay all twelve SCQ files."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from released_readers import qeval


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_matrix(path, digest):
    require(sha(path.read_bytes()) == digest, f"Capture differs: {path.name}")
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    require(matrix.dtype.str == "<f4" and matrix.shape[0] == 24, "Unregistered FP32 matrix")
    return matrix


def log_probs(z):
    shifted = np.asarray(z, dtype=np.float64) - float(np.max(z))
    return shifted - math.log(float(np.exp(shifted).sum()))


def replay(work, family, panel, bits, archive, menus, torch, writer):
    bindings = archive["header"]["units"][panel]
    folder = work/family if panel == "designed" else work/"natural"/panel/family
    cdir = work/"census"/family if panel == "designed" else folder
    teacher = read_matrix(folder/"teacher.npy", bindings["teacher_sha256"])
    require(sha((folder/"rows.json").read_bytes()) == bindings["rows_sha256"], "Row identity differs")
    manifest = (folder/"packets"/"packets.json").read_bytes()
    require(sha(manifest) == bindings["manifest_sha256"], "Manifest differs")
    manifest = json.loads(manifest)
    vocab = teacher.shape[1]
    docrows = json.loads((folder/"rows.json").read_bytes())["rows"]
    needs = defaultdict(set)
    for menu, values in menus.items():
        for source in values["supporting_worlds"].values():
            needs[source].update(menu.split("/"))
    candidates = {a:read_matrix(cdir/(a+".npy"), bindings["candidate_sha256"][a])
                  for a in set.union(*needs.values())}
    results = {}
    identities = {}
    changed = 0
    for source, names in sorted(needs.items()):
        record = None if source == "original" else archive["directions"][f"{panel}/{bits}/{source}"]
        recipe = "."*24 if record is None else record["recipe"]
        identity = hashlib.sha256()
        scores = {a:[] for a in names}
        for j in range(12):
            doc = f"doc{j+1:02d}"
            packet = manifest["docs"][doc]["topk"][bits]
            k = packet["k"]
            original = (folder/"packets"/f"{doc}.q{bits}").read_bytes()
            require(sha(original) == packet["sha256"] == bindings["document_sha256"][bits][j],
                    "Document digest differs")
            body = bytearray(struct.pack("<4sII32s", ("SCQ"+bits).encode(), 2, vocab,
                        hashlib.sha256(bytes.fromhex(bindings["rows_sha256"])+b"\0"+doc.encode()).digest()))
            for h in range(2):
                i = 2*j+h
                require(docrows[i]["row"] == i and docrows[i]["doc"] == doc, "Row ordering differs")
                z = teacher[i].copy()
                if recipe[i] != ".":
                    a,b = source.split("/")
                    diff = candidates[b][i].astype(np.float64)-candidates[a][i].astype(np.float64)
                    retained = np.frombuffer(original, dtype="<i8", count=k, offset=44+h*(12*k+4))
                    tail = np.flatnonzero(z < min(z[retained]))
                    ascending = tail[z[tail].argsort(kind="stable")]
                    dest = tail[diff[tail].argsort(kind="stable")]
                    rotated = np.roll(dest, (0,1,16)[int(recipe[i])])
                    z[rotated] = z[ascending]
                    changed += 1
                identity.update(z.tobytes())
                head = writer(torch.tensor(z).log_softmax(dim=0), k)
                for value, encoding in ((head.ids, "<i8"), (head.logprobs, "<f4"), (head.tail, "<f4")):
                    body.extend(value.numpy().astype(encoding).tobytes())
                weights = np.exp(log_probs(z))
                for a in names:
                    scores[a].append(float(np.sum(-weights*log_probs(candidates[a][i]))))
            require(bytes(body) == original, f"Replayed complete file differs: {doc}")
        key = "original" if recipe == "."*24 else identity.hexdigest()
        if record:
            require(identity.hexdigest() == record["world_sha256"], "Teacher world digest differs")
        results[source] = {a:math.fsum(v)/24 for a,v in scores.items()}
        identities[source] = key
    for menu, proof in menus.items():
        actions = menu.split("/")
        priors = {h:Fraction(x) for h,x in proof["common_prior"].items()}
        expected = dict.fromkeys(actions, 0.)
        for world, weight in priors.items():
            # Equal digest means equal rows. All actions in this menu are scored in its support.
            source = next(s for s in proof["supporting_worlds"].values() if identities[s] == world)
            risks = results[source]
            lowest = min(risks[a] for a in actions)
            for a in actions:
                expected[a] += float(weight)*(risks[a]-lowest)
        require(sum(priors.values()) == 1 and min(expected.values()) >= proof["randomized_lower"],
                "Direct common-prior regret below stored lower bound")
        for action, source in proof["supporting_worlds"].items():
            risks = results[source]
            require(risks[action]-min(risks[a] for a in actions) >= proof["action_lower"][action],
                    "Direct adverse-world regret below stored lower bound")
    return dict(positive_menus=len(menus), support_recipes=len(needs),
                distinct_worlds=len(set(identities.values())), documents_rewritten_equal=12*len(needs),
                rows_rewritten=24*len(needs), permuted_rows_replayed=changed,
                source_identity=dict(sorted(identities.items())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--qeval-source", type=Path, required=True)
    p.add_argument("--report", type=Path, default=HERE/"witness-summary.json")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch, api = qeval(args.qeval_source)
    require(torch.__version__ == "2.6.0+cpu" and torch.get_num_threads() == 1, "Unexpected writer runtime")
    summary = json.loads(args.report.read_bytes())
    output = {}
    for family, details in summary["families"].items():
        raw = (HERE/f"witness-{family}.json").read_bytes()
        require(sha(raw) == details["artifact_sha256"], "Witness archive differs")
        archive = json.loads(raw)
        for scope, item in details["tests"].items():
            panel,bits = scope.split("/")
            if item["positive_menus"]:
                output[family+"/"+scope] = replay(args.work, family, panel, bits, archive,
                                                      item["positive_menus"], torch, api["topk_of"])
    blob = (json.dumps(output, indent=2, allow_nan=False) + "\n").encode()
    if args.out:
        if args.out.exists():
            require(args.out.read_bytes() == blob, "Replay differs from existing receipt")
        else:
            with args.out.open("xb") as f:
                f.write(blob)
    print(blob.decode())


if __name__ == "__main__":
    main()


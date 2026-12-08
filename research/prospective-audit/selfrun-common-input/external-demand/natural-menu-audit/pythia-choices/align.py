"""Check actual evaluated tokens, template and continuations before extracting logits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from fetch import ROOT, roster
from ledger import directed_kl


def fields(path):
    cols = ["example", "full_prompt", "choices", "cont_tokens", "input_tokens", "padded", "predictions", "truncated"]
    tab = pq.read_table(path, columns=cols)
    raw = tab["input_tokens"].combine_chunks()
    assert np.all(np.diff(raw.offsets.to_numpy()) == 4)
    offsets = raw.values.offsets.to_numpy()
    tokens = raw.values.values.to_numpy()
    record = []
    for i in range(len(tab)):
        example = tab["example"][i].as_py()
        prompt = tab["full_prompt"][i].as_py()
        assert tab["choices"][i].as_py() == list("ABCD")
        singleton = tab["cont_tokens"][i].as_py() == [[329], [378], [330], [399]]
        pads = tab["padded"][i].as_py()
        prefix = []
        for j in range(4):
            k = 4 * i + j
            token_ids = tokens[offsets[k]:offsets[k + 1]]
            assert 0 <= pads[j] < len(token_ids)
            if pads[j]:
                assert np.all(token_ids[-pads[j]:] == 0)
                token_ids = token_ids[:-pads[j]]
            prefix.append(token_ids)
        same_input = all(np.array_equal(prefix[0], other) for other in prefix[1:])
        token_digest = hashlib.sha256(prefix[0].astype("<i4").tobytes()).hexdigest() if same_input else None
        scores = tab["predictions"][i].as_py()
        assert len(scores) == 4 and np.isfinite(scores).all() and max(scores) <= 0
        record.append((example, prompt, token_digest, scores, max(tab["truncated"][i].as_py()), singleton))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "raw", help="Root of the size/subject.parquet archive.")
    parser.add_argument("--verify-ledger", action="store_true", help="Compare extracted values, IDs and exclusions against the bundle without writing files.")
    args = parser.parse_args()
    records = json.loads((ROOT / "inventory.json").read_text(encoding="utf-8"))
    files = {(row["model"], row["subject"]): row for row in records}
    sizes = list(roster())
    subjects = sorted({row["subject"] for row in records})
    arrays, names, indices = [], [], []
    report = {}
    for subject in subjects:
        model_rows = []
        for size in sizes:
            entry = files[size, subject]
            path = args.raw_root / size / (subject + ".parquet")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
            model_rows.append(fields(path))
        ref = model_rows[0]
        # Keep archive order. Every row identity is checked before forming any KL.
        # An identical repeated question, if encountered, is tied to its occurrence.
        assert all(len(rows) == len(ref) for rows in model_rows)
        assert all([r[0] for r in rows] == [r[0] for r in ref] for rows in model_rows)
        counts = Counter(archive=len(ref))
        for i, group in enumerate(zip(*model_rows)):
            if not all(row[5] for row in group):
                counts["non_singleton_continuation_in_at_least_one_model"] += 1
                continue
            if len({row[1] for row in group}) != 1:
                counts["different_full_prompt"] += 1
                continue
            if group[0][2] is None or len({row[2] for row in group}) != 1:
                counts["different_unpadded_input"] += 1
                continue
            arrays.append([row[3] for row in group])
            names.append(subject)
            indices.append(i)
            counts["aligned"] += 1
            counts["aligned_with_any_truncation"] += int(any(row[4] for row in group))
        report[subject] = dict(counts)
    loss = directed_kl(np.array(arrays, dtype="float64"))
    bundle = dict(loss=loss, subject=np.array(names), row=np.array(indices,dtype="int64"))
    if args.verify_ledger:
        with np.load(ROOT / "losses.npz", allow_pickle=False) as saved:
            assert set(saved.files) == set(bundle)
            for key, data in bundle.items():
                original = saved[key]
                assert original.dtype == data.dtype and original.shape == data.shape
                assert original.tobytes() == data.tobytes(), key
        assert report == json.loads((ROOT / "alignment.json").read_text(encoding="utf-8"))
    else:
        np.savez_compressed(ROOT / "losses.npz", **bundle)
        (ROOT / "alignment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Selected", len(indices), "rows across", len(report), "subjects")


if __name__ == "__main__":
    main()

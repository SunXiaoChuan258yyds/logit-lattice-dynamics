"""Extract the widest full-cell example selected by the locked width rule."""
import hashlib
import json
import pyarrow.parquet as pq

from fetch import ROOT, destination
from verify import full_kl, ends, members


def main():
    report = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    ex = report["levels"]["question"]["all"]["widest"]
    subject, i = ex["unit"]
    records = json.loads((ROOT / "inventory.json").read_text(encoding="utf-8"))
    raw, locations, prompt_hashes = {}, {}, set()
    for entry in records:
        if entry["subject"] != subject:
            continue
        path = destination(entry)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        fields = ["full_prompt", "example", "cont_tokens", "predictions", "truncated"]
        row = pq.read_table(path, columns=fields).slice(i, 1).to_pylist()[0]
        assert row["cont_tokens"] == [[329], [378], [330], [399]]
        prompt_hashes.add(hashlib.sha256(row["full_prompt"].encode("utf-8")).hexdigest())
        raw[entry["model"]] = row["predictions"]
        locations[entry["model"]] = {"url":entry["url"], "file_sha256":entry["sha256"], "truncated":row["truncated"]}
    assert len(prompt_hashes) == 1 and list(raw) == report["sizes"]
    p, f, _ = ends(full_kl(list(raw.values())), ex["mask"], range(8))
    data = {"subject":subject, "archive_row_zero_based":i, "full_prompt_sha256":prompt_hashes.pop(),
            "teacher_rule":"all eight released identities outside the offered set; recompute for each pair",
            "menu":[report["sizes"][a] for a in members(ex["mask"])],
            "recorded_log_likelihoods":raw, "letter_order":["A","B","C","D"], "token_ids":[329,378,330,399],
            "pair_verified":str(p), "full_verified":str(f), "sources":locations}
    (ROOT / "witness.json").write_text(json.dumps(data,indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

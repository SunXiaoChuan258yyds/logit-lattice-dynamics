"""Build a compact, score-blind, checked receipt from the full upstream evidence."""
import itertools
import json

from audit_weights import HERE, canonical, h


def report():
    artifacts = json.loads((HERE/"frozen-assets.json").read_bytes())
    receipt = dict(frozen_sha256=h((HERE/"frozen-assets.json").read_bytes()), families=[])
    for data in artifacts[:2]:
        name = data["base"].split("/")[-1]
        records = json.loads((HERE/(name+"-weights.json")).read_bytes())
        teacher = json.loads((HERE/(name+"-teacher.json")).read_bytes())
        lookup = {a["sha256"]:a for a in records}
        expected = {a["sha256"] for a in data["candidates"]+[data["reference"]]}
        assert set(lookup) == expected
        assert len({h(canonical(x["tokenizer_fields"])) for x in records}) == 1
        assert len({x["graph_config_sha256"] for x in records}) == 1
        assert not teacher["unmapped_gguf"]
        assert set(teacher["converted_weights"]) == set(lookup[data["reference"]["sha256"]]["table"])
        assert all(t["status"]=="match" for t in teacher["converted_weights"].values())
        assert all(t["merge_order_agrees"] and t["token_mismatch_count"]==0 for t in teacher["tokenizer"])
        rows = [lookup[a["sha256"]] for a in data["candidates"]]
        groups = {}
        for r in rows:
            groups.setdefault(r["tensor_sha256"],[]).append(r["repo"])
        pairs = []
        for a,b in itertools.combinations(rows,2):
            table,other=a["table"],b["table"]
            assert set(table)==set(other)
            diff=sum(any(table[k][f]!=other[k][f] for f in ("sha256","shape","dtype")) for k in table)
            pairs.append(dict(releases=[a["repo"],b["repo"]],changed_tensors=diff,total=len(table)))
        receipt["families"].append(dict(base=data["base"],candidate_file_count=len(rows),
            unique_weight_sets=len(groups),weight_sets=groups,pairwise= pairs,
            source=data["base_source"],teacher=data["reference"],all_trainable_tensor_matches=len(teacher["converted_weights"]),
            source_dtype_histogram=teacher["source_dtype_counts"],explicit_source_buffers_omitted=len(teacher["ignore_nonlearned"]),
            tokenizer_vocabulary=teacher["tokenizer"][0]["official_token_count"],native_width=teacher["tokenizer"][0]["native_vocab"],
            gguf_tokenizer_and_graph_fields_equal=True,full_lexical_and_merge_identity=True))
    (HERE/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print([(f["base"],f["unique_weight_sets"],f["all_trainable_tensor_matches"]) for f in receipt["families"]])


if __name__ == "__main__":
    report()

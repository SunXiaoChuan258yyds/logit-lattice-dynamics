"""Validate the ten-column Halocline receipt using compact Git inputs and the standard library."""
from hashlib import sha256
import json
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/"cross-evaluator"


def main():
    assert __debug__
    receipt=json.loads((HERE/"receipt.json").read_bytes())
    frame=json.loads((DATA/"ranges.json").read_bytes())
    raw=json.loads((DATA/"scores/target.json").read_bytes())["rows"]
    hashes=json.loads((DATA/"encoded.json").read_bytes())["selected_rows"]
    actual={x["position"]:x for x in raw if x["chunk"]==147}
    words={x["position"]:x["native_sha256"] for x in hashes if x["chunk"]==147}
    registered=frame["sample"]["147"]
    probe=min(i for i,x in actual.items() if x["same_top"]==0)
    records=receipt["rows"]
    assert len(actual)==len(words)==receipt["scored_positions_in_chunk"]==383
    assert [r["position"] for r in records]==sorted(set(registered)|{probe})
    assert receipt["registered_positions"]==registered and receipt["first_disagreement_diagnostic"]==probe
    assert receipt["fields"]==["chunk","pos","target","nll","nll_base","kld","same_top","top","top_base","dlogp_top_base"]
    for r in records:
        j=r["position"]
        m=r["recorded_fields"]
        assert r["native_row_sha256"]==words[j] and r["changed_bytes"]>0
        assert m["chunk"]==0 and m["pos"]==j and m["same_top"]==int(m["top"]==m["top_base"])
        assert all(m[k]==actual[j][k] for k in ("target","nll","nll_base","kld","same_top"))
        op=r["dlogp_inputs"]
        single=struct.unpack("<f",struct.pack("<f",op["candidate_logit_at_base_top"]-op["candidate_lse_from_independent_sum"]))[0]
        assert abs(single-op["base_max_logp"])==m["dlogp_top_base"]
        row=("{chunk}\t{pos}\t{target}\t{nll:.6f}\t{nll_base:.6f}\t{kld:.7g}\t{same_top}\t{top}\t{top_base}\t{dlogp_top_base:.6f}").format(**m)
        assert row==r["one_chunk_line"] and "147"+row[1:]==r["original_archive_line"]
    def text_hash(rows):
        return sha256("".join(r["one_chunk_line"]+"\n" for r in rows).encode("ascii")).hexdigest()
    assert text_hash(records)==receipt["formatted_tsv_sha256"]=="ba54ea3cdb04a06486da778d0117e86bfa17e0fe7b12b8b5e2814648ff3f5cd7"
    assert text_hash(r for r in records if r["position"] in registered)==receipt["registered_tsv_sha256"]
    print(len(records),"physical rows x",len(receipt["fields"]),"fields, dlogp operands and TSV verified")


if __name__=="__main__":
    main()

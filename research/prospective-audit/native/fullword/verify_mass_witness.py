"""Read-only checks for the physical, nonpermutation Qwen full-word witnesses."""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def verify():
    data = json.loads((HERE/"mass-witness.json").read_bytes())
    prediction = PROJECT/"qwen-stress/predictions/predictions.json"
    locked = json.loads(prediction.read_bytes())
    assert hashlib.sha256(prediction.read_bytes()).hexdigest()==data["input_sha256"]["locked_prediction"]
    assert data["input_sha256"]["packet_manifest"]==locked["inputs_sha256"]["native_manifest"]
    assert data["input_sha256"]["candidate_npy"]==locked["inputs_sha256"]["candidates"]
    native = json.loads((PROJECT/"qwen-stress/predictions/native-packet-manifest.json").read_bytes())
    assert data["input_sha256"]["teacher_npy"]==native["teacher_sha256"]
    cells = native["cells"]["simplewiki"]
    assert data["input_sha256"]["native_packet"]==cells["native_sha256"]
    assert data["cpp_writer"]["upstream_source_sha256"]=="393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24"
    assert data["orientation"]=="Rom minus static" and data["nrows"]==96 and data["vocab"]==248320
    for name,kind in data["constructions"].items():
        rows = kind["rows"]
        assert [r["row"] for r in rows]==list(range(96))
        assert [r["observed_native_row_sha256"] for r in rows]==cells["row_sha256"]
        hs = b"".join(bytes.fromhex(r["teacher_row_sha256"]) for r in rows)
        assert hashlib.sha256(hs).hexdigest()==kind["selected_row_commitment"]
        for r in rows:
            assert r["same_both_bytes"]<=min(r["same_cpp_bytes"],r["same_python_bytes"])<=r["nominal_offset_proposals"]
            assert all(math.isfinite(x) for x in r["signed_gap"]) and r["signed_gap"][0]<=r["signed_gap"][1]
        sums=[sum(Fraction.from_float(r["signed_gap"][i]) for r in rows)/96 for i in (0,1)]
        lo,hi=kind["interval"]
        assert lo<=sums[0]<=sums[1]<=hi
        assert max(abs(float(sums[0])-lo),abs(float(sums[1])-hi))<1e-14
        assert kind["proves_static_can_lose_strictly"]==(hi<0)
        assert kind["proves_static_can_exceed_gamma"]==(hi< -data["gamma"])
        assert kind["rows_matching_all_native_bytes_in_both_writers"]==96
        assert 2*data["vocab"]*96+8*96+44==cells["native_bytes"]
        print(name,"Rom-minus-static",kind["interval"],"96 matching rows")


if __name__=="__main__":
    verify()

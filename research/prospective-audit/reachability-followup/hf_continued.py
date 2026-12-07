"""Run the stock loader on the two additional, fixed continued endpoints and retain their six packets."""
import base64
import json
import zlib

from hf_official import HERE,BASE,run,sha,digest_file


if __name__=="__main__":
    full=run(BASE/"delivery/hf-original-smol",HERE/"continued")
    source=zlib.decompress(base64.b64decode(full["physical_packets"]["data"]))
    raw=bytearray()
    cases={}
    for mode,item in full["cases"].items():
        rows=item["groups"]["fixed_prefix"]
        for r in rows:
            k=r["packet_offset"];block=source[k:k+1540]
            assert sha(block)==r["packet_sha256"]
            r["packet_offset"]=len(raw);raw.extend(block)
        cases[mode]=dict(dtype=item["weight_dtype"],attention=item["attention_class"],pair_equal=item["pair_packet_equal"]["fixed_prefix"],roots=rows)
    out=dict(comparison_implementation_sha256=digest_file(HERE/"hf_official.py"),prior_report_sha256=digest_file(HERE/"hf-official.json"),
        original_sha256=full["safetensors_sha256"],official_code_sha256=full["modeling_llama_sha256"],inputs_sha256=full["inputs_sha256"]["fixed_prefix"],
        prefix_ids_sha256=full["prefix_ids_sha256"],target_sha256=full["group_target_sha256"]["fixed_prefix"],cases=cases,
        physical_packets=dict(bytes=len(raw),record_bytes=1540,sha256=sha(raw),encoding="base64(zlib concatenated raw records)",
                              data=base64.b64encode(zlib.compress(raw,9)).decode()))
    (HERE/"hf-continued.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())

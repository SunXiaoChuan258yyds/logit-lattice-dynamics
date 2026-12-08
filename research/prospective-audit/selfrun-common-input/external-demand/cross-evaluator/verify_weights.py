"""Verify physical tensor layouts against the original evaluator's static loader logs."""
from pathlib import Path
import re
import sys

from acquire import HERE,RAW,ROOT,load,save

sys.path.insert(0,str(ROOT/"experiments"))
from rank_native_gguf import inspect


def audit():
    objects=load(HERE/"objects.json")
    import ctypes as C
    import os
    libdir=(ROOT.parent/"native-cache/bin").resolve()
    dll_directory=os.add_dll_directory(str(libdir))
    ggml=C.CDLL(str(libdir/"ggml-base.dll"))
    ggml.ggml_type_name.argtypes=[C.c_int]
    ggml.ggml_type_name.restype=C.c_char_p
    report={}
    for name,filename in [("target","q4_k"),("naive","q4_k_m"),("target-B","q4_k-b"),
                          ("bartowski","q4_k_m-bartowski"),("target-U","q4_k-u"),("unsloth","q4_k_m-unsloth")]:
        obj=objects["objects"][name]
        file=RAW/"weights"/(obj["sha256"]+".gguf")
        if not file.is_file() or file.stat().st_size!=obj["size"]:
            raise ValueError(f"Weight not ready: {name}")
        inf=inspect(file,header_only=True)
        actual={ggml.ggml_type_name(int(k)).decode("ascii"):v for k,v in inf["tensor_types"].items()}
        log=f"scores/Qwen3.5-4B-{filename}.ppx"
        pub=(RAW/"records"/log).read_text("utf8")
        captured={k:int(v) for k,v in re.findall(r"llama_model_loader: - type\s+(\w+):\s+(\d+) tensors",pub)}
        if actual!=captured:
            raise ValueError(f"Published tensor histogram differs for {name}: {captured} vs {actual}")
        report[name]=dict(weight_sha256=obj["sha256"], original_log_sha256=objects["records"][log]["sha256"],
                          tensor_count=inf["tensors"],type_counts=actual,tokenizer_sha256=inf["tokenizer_sha256"])
    save(HERE/"tensor-audit.json",report)
    print(f"{len(report)} weight histograms match April native logs")


if __name__=="__main__":
    audit()

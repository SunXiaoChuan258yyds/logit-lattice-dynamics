"""Authenticate all seven weights and determine shared tensor payloads and metadata."""
from collections import Counter
from itertools import combinations
import sys
from inputs import HERE, ROOT, NAMES, asset, save, sha

sys.path.insert(0, str(ROOT / "experiments"))
from rank_native_gguf import inspect as fast_header
sys.path.insert(0, str(ROOT / "research/prospective-audit/assets"))
import audit_weights as gguf

# GGML quantized block counts used by the existing publisher-forecast audit.
gguf.BLOCK.update({16:(256,66),17:(256,74),18:(256,98),19:(256,50),
                   20:(32,18),21:(256,110),22:(256,82),23:(256,136),29:(256,56)})
TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",
         11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",
         19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",29:"IQ1_M",30:"BF16"}


def canon(obj):
    return gguf.h(gguf.canonical(obj))


def main():
    models, tables = {}, {}
    for name in NAMES:
        p, _, b = asset(name)
        assert p.stat().st_size == b["gguf_bytes"] and sha(p) == b["gguf_sha256"]
        header = fast_header(p, header_only=True)
        signature, raw, meta = gguf.inspect(p)
        t = {k: {field:v for field,v in item.items() if field != "offset"} for k,item in raw.items()}
        tables[name] = t
        assert canon(t) == signature and len(t) == header["tensors"]
        arch = meta["general.architecture"]
        graph = {k:v for k,v in meta.items() if k.startswith(arch + ".")}
        head = "output.weight" if "output.weight" in t else "token_embd.weight"
        selected = {k:dict(t[k], ggml_type=TYPES[t[k]["dtype"]]) for k in
                    dict.fromkeys((head, "token_embd.weight", "output_norm.weight"))}
        tok = {k:canon(v) for k,v in meta.items() if k.startswith("tokenizer.")}
        models[name] = dict(**b, architecture=arch, config=graph, config_sha256=canon(graph),
            ordered_token_ids_sha256=tok["tokenizer.ggml.tokens"], tokenizer_fields=tok,
            structural_layout_sha256=canon({k:v["shape"] for k,v in t.items()}),
            tensor_types=header["tensor_types"], tensor_count=len(t), named_sha256=signature,
            output_tensor=head, tied_lookup=head == "token_embd.weight", selected_tensors=selected)
        print(name, head, len(t), flush=True)
    common_keys = set.intersection(*(set(t) for t in tables.values()))
    equal = sorted(k for k in common_keys if all(t[k] == tables[NAMES[0]][k] for t in tables.values()))
    pairwise = {}
    for a,b in combinations(NAMES, 2):
        u,v = tables[a],tables[b]
        shared = [k for k in u.keys() & v.keys() if u[k] == v[k]]
        pairwise[a + "/" + b] = dict(shared_payloads=len(shared), names_in_common=len(u.keys() & v.keys()),
            head_equal=u[models[a]["output_tensor"]] == v[models[b]["output_tensor"]],
            output_norm_equal=u["output_norm.weight"] == v["output_norm.weight"],
            token_embedding_equal=u["token_embd.weight"] == v["token_embd.weight"])
    save(HERE / "weights.json", dict(models=models, pairs=pairwise, names_common_to_all=len(common_keys),
         same_payload_all_count=len(equal), same_payload_all_names=equal,
         all_shared_named_sha256=canon({k:tables[NAMES[0]][k] for k in equal})))


if __name__ == "__main__":
    main()

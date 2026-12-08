"""Model-free standard-library verification of all score means and the finite-family result."""
import ast
from fractions import Fraction as F
from functools import lru_cache
import gzip
from hashlib import sha256
import importlib.util
import io
from itertools import combinations
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
FULL = 127


def read(name):
    return json.loads((HERE / name).read_bytes())


def members(m):
    return [i for i in range(7) if 1 << i & m]


def main():
    f, c, measure, weights = map(read, ["finite.json", "code.json", "measurement.json", "weights.json"])
    spec = importlib.util.spec_from_file_location("finite_roster", HERE / "service.py")
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    names = f["names"]
    assert names == measure["names"] and len(set(names)) == 7
    raw = gzip.decompress((HERE / "native-kld.npy.gz").read_bytes())
    assert sha256(raw).hexdigest() == measure["ledger_npy_sha256"]
    assert raw[:8] == b"\x93NUMPY\x01\x00"
    meta_len, = struct.unpack_from("<H", raw, 8)
    header = ast.literal_eval(raw[10:10+meta_len].decode("ascii").strip())
    assert header == {"descr":"<f8", "fortran_order":False, "shape":(383,7,7)}
    payload = raw[10+meta_len:]
    assert len(payload) == 383*49*8
    sums = [[F(0) for _ in names] for _ in names]
    for i,(x,) in enumerate(struct.iter_unpack("<d",payload)):
        q = i % 49
        sums[q//7][q%7] += F.from_float(x)
    score = [[x/383 for x in row] for row in sums]
    unit = f["score_units_per_nat"]
    S = f["score_integer_numerators"]
    assert score == [[F(x, unit) for x in row] for row in S]
    assert len(set(measure["native_word_streams"].values())) == 7
    assert len({m["gguf_sha256"] for m in weights["models"].values()}) == 7
    assert len({measure["bindings"][n]["logits_sha256"] for n in names}) == 7
    assert all(measure["bindings"][n]["gguf_sha256"] == weights["models"][n]["gguf_sha256"] for n in names)
    assert len({weights["models"][n]["ordered_token_ids_sha256"] for n in names}) == 1
    heads = [m["selected_tensors"][m["output_tensor"]] for m in weights["models"].values()]
    assert len({x["sha256"] for x in heads}) == 3 and all(x["shape"] == [248320,2560] for x in heads)
    assert all(m["tied_lookup"] for m in weights["models"].values())
    assert len({m["selected_tensors"]["output_norm.weight"]["sha256"] for m in weights["models"].values()}) == 1
    keys = [c["labels"][n]["first_row_min_log_prob_le"] for n in names]
    assert len(set(keys)) == 7 and all(len(bytes.fromhex(k)) == 4 for k in keys)
    assert len({k[:2] for k in keys}) == 7
    assert all(k[:2] == c["labels"][n]["observed_first_byte"] for n,k in zip(names,keys))
    by_head = {}
    for n,m in weights["models"].items():
        h = m["selected_tensors"][m["output_tensor"]]["sha256"]
        by_head.setdefault(h,set()).add(c["labels"][n]["two_bit_message"])
    assert c["public_head_message_labels"] == {k:sorted(v) for k,v in by_head.items()}
    assert max(map(len,by_head.values())) == 2
    menus = [m for m in range(1,128) if len(members(m)) > 1]
    minimum = {(t,m): min(S[t][a] for a in members(m)) for t in range(7) for m in menus}
    score_checks = 0
    for tid,t in enumerate(names):
        label = c["labels"][t]["two_bit_message"]
        observed = bytes(4) + bytes.fromhex(c["labels"][t]["first_row_min_log_prob_le"])
        assert service.encode(io.BytesIO(observed),c) == label
        assert label in range(4) and t in c["groups"][label]
        order = c["decoder_preference_orders"][str(label)]
        assert sorted(order) == sorted(names)
        for m in menus:
            if m & 1 << tid:
                continue
            a = next(names.index(n) for n in order if m & 1 << names.index(n))
            assert S[tid][a] == minimum[tid,m]
            assert service.choose(label,[names[b] for b in members(m)],c) == names[a]
            score_checks += 1
    assert score_checks == 399

    def optimal(teachers, queries, exclude):
        """Minimax dynamic programming over possible cells containing the least teacher."""
        @lru_cache(None)
        def cell(w):
            return max(min(max((S[t][a]-minimum[t,m] for t in members(w)
                                if not (exclude and m & 1 << t)), default=0) for a in members(m)) for m in queries)
        @lru_cache(None)
        def solve(w,k):
            if k == 1:
                return cell(w)
            if len(members(w)) <= k:
                return 0
            low = w & -w
            parts = [v for v in range(1,w) if (v & low) and v & w == v]
            return min(max(cell(v),solve(w^v,k-1)) for v in parts)
        return [solve(teachers,k) for k in range(1,len(members(teachers))+1)]

    for field, q, ex in (("all_nonself",menus,True),("including_self",menus,False),
            ("binary_nonself",[m for m in menus if len(members(m)) == 2],True)):
        values = optimal(FULL,q,ex)
        assert all(F(v,unit) == F(f[field]["by_messages"][str(i+1)]["deterministic"]["exact"])
                   for i,v in enumerate(values))
    assert len(f["disjoint_splits"]) == 112
    for row in f["disjoint_splits"]:
        t,cands = (sum(1 << names.index(n) for n in row[k]) for k in ("teachers","candidates"))
        assert t ^ cands == FULL and t & cands == 0
        values = optimal(t,[m for m in menus if m & cands == m],False)
        assert row["minimum_messages"] == next(i+1 for i,v in enumerate(values) if 10000*v <= unit)

    hard = set(c["hard_teachers"])
    candidates = set(c["hard_candidates"])
    assert len(hard)==4 and len(candidates)==3 and not hard & candidates
    seen = set()
    distribution = {}
    floor = F(c["normalized_reciprocal"])
    for e in c["edges"]:
        left,right = e["teachers"]
        a,b = e["candidates"]
        assert left != right and {left,right} <= hard and a != b and {a,b} <= candidates
        seen.add(frozenset((left,right)))
        x,y = (score[names.index(t)][names.index(a)]-score[names.index(t)][names.index(b)] for t in (left,right))
        assert [x,y] == list(map(F,e["signed_a_minus_b"])) and x*y < 0 and min(abs(x),abs(y)) > F(1,10000)
        if {left,right} == {"bartowski","unsloth"}:
            h = [weights["models"][n]["selected_tensors"]["token_embd.weight"]["sha256"] for n in (left,right)]
            assert h[0] == h[1] and F(c["same_head_randomized_lower"]) == abs(x*y)/(abs(x)+abs(y)) > F(1,10000)
        for t,g,p in zip((left,right),(x,y),e["teacher_menu_prior_contributions"]):
            p = F(p)
            assert p*abs(g) == floor
            key = (t,frozenset((a,b)))
            distribution[key] = distribution.get(key,F(0)) + p
    assert seen == set(map(frozenset,combinations(hard,2))) and sum(distribution.values()) == 1
    assert floor > F(15176769,10**11) and F(c["binary_failure_probability_lower"]) == F(1,12)
    print("18,767 native row scores, 49 exact means, 399 non-self inputs, 112 disjoint splits;")
    print("4 messages necessary even with shared randomness, sufficient for zero realized regret.")
    print("Given the public teacher output matrix and final norm, 1 extra bit is necessary and sufficient.")


if __name__ == "__main__":
    main()

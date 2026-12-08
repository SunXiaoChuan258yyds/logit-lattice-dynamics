"""Write two-bit labels from a real teacher field and construct a disjoint four-teacher lower bound."""
from fractions import Fraction
from itertools import combinations, permutations
import sys
import numpy as np
from finite import input_scores
from inputs import HERE, NAMES, ROOT, SUFF, asset, read, save

GROUPS = (("bartowski","naive","october-bartowski"), ("target-B",), ("target","target-U"), ("unsloth",))
TEACHERS = ("bartowski","target","target-B","unsloth")
CANDIDATES = ("naive","october-bartowski","target-U")
sys.path.insert(0, str(SUFF))
from native_oracle import SOURCE, ZIG
sys.path.insert(0, str(ROOT / "research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer


def main():
    den, score = input_scores()
    keys, labels = {}, {}
    with compiled_writer(SOURCE,ZIG) as (encode, _):
        for label, group in enumerate(GROUPS):
            for name in group:
                arr = np.load(asset(name)[1], mmap_mode="r", allow_pickle=False)
                word = encode(arr[0])[2:4].tobytes().hex()
                key = word[:2]
                assert key not in keys
                keys[key] = label
                labels[name] = dict(first_row_min_log_prob_le=word, observed_first_byte=key, two_bit_message=label)
    orders = {}
    for j,group in enumerate(GROUPS):
        ids = [NAMES.index(n) for n in group]
        for perm in permutations(range(len(NAMES))):
            if all(score[t][a] <= score[t][b] for t in ids for i,a in enumerate(perm)
                   for b in perm[i+1:] if a != t and b != t):
                orders[str(j)] = [NAMES[i] for i in perm]
                break
        assert str(j) in orders
    edges = []
    for t,u in combinations((NAMES.index(n) for n in TEACHERS),2):
        feasible = []
        for a,b in combinations((NAMES.index(n) for n in CANDIDATES),2):
            x = Fraction(score[t][a]-score[t][b], den)
            y = Fraction(score[u][a]-score[u][b], den)
            if x*y < 0:
                h = abs(x*y)/(abs(x)+abs(y))
                feasible.append((h,a,b,x,y))
        h,a,b,x,y = max(feasible)
        assert min(abs(x),abs(y)) > Fraction(1,10000)
        edges.append(dict(teachers=[NAMES[t],NAMES[u]], candidates=[NAMES[a],NAMES[b]],
                          signed_a_minus_b=[str(x),str(y)], inverse_weight_sum=str(1/h)))
    z = sum(Fraction(e["inverse_weight_sum"]) for e in edges)
    for e in edges:
        e["teacher_menu_prior_contributions"] = [str(1/(abs(Fraction(x))*z)) for x in e["signed_a_minus_b"]]
    assert 1/z > Fraction(1,10000)
    known_heads = {}
    models = read(HERE/"weights.json")["models"]
    for name, rec in models.items():
        head = rec["selected_tensors"][rec["output_tensor"]]["sha256"]
        label = labels[name]["two_bit_message"]
        known_heads.setdefault(head, set()).add(label)
    conditioned = {head:sorted(ls) for head,ls in known_heads.items()}
    assert max(map(len, conditioned.values())) == 2
    edge, = [e for e in edges if set(e["teachers"]) == {"bartowski", "unsloth"}]
    conditioned_lb = 1/Fraction(edge["inverse_weight_sum"])
    assert conditioned_lb > Fraction(1,10000)
    save(HERE/"code.json",dict(first_row_position=384, source_field_offset_bytes=4, source_field_bytes=4,
        first_byte_distinct=len(keys), writer_bytes_read_from_existing_native_block=1,
        groups=[list(g) for g in GROUPS], labels=labels, decoder_preference_orders=orders,
        hard_teachers=list(TEACHERS), hard_candidates=list(CANDIDATES), edges=edges,
        normalized_reciprocal=str(1/z), binary_failure_probability_lower="1/12",
        public_head_message_labels=conditioned, same_head_randomized_lower=str(conditioned_lb)))


if __name__ == "__main__":
    main()

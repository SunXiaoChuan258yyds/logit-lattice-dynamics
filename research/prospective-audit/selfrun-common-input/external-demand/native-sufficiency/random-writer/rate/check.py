"""Exact arithmetic and small exhaustive checks for the archive-length result."""
import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent
V = 248_320
H = V // 2
UNIT = 2**53


def ceiling(number):
    return -(-number.numerator // number.denominator)


def gamma_bound(length):
    def g(k):
        if k >= UNIT:
            raise ValueError("The binary64 bound requires k < 2^53")
        return Fraction(k, UNIT - k)

    return 170 * (g(V) + (1 + g(V)) * g(length + 2))


def costs(n, gamma, strength):
    reduction = gamma_bound(n)
    budget = strength**2 / (768 * gamma**2)
    signs = min(n * H, int(budget))
    assert n <= 300_000_000 and 0 < gamma <= 1 and signs >= 1
    assert n * H < 2**53
    rep = (n * H) // signs
    factor = Fraction(rep * signs, n * H)
    assert factor >= Fraction(1, 2)
    mean_error = 4 * strength / 2**53
    assert 768 * signs * gamma**2 <= strength**2
    assert 768 * n * H * mean_error**2 <= strength**2
    assert 48 * signs * (gamma + mean_error)**2 <= (factor * strength)**2
    samples = ceiling((85 / gamma)**2)
    raw = n * (16 * V + 64)
    wire = 50 * samples
    chosen = min(raw, wire) if reduction <= gamma/4 else raw
    assert chosen * gamma**2 <= 620_000
    # ln 2 < .694 gives an integer lower bound without floating point.
    low = ceiling(Fraction(signs, 24) * Fraction(1000, 694))
    return dict(positions=n, tolerance=str(gamma), reduction_bound=float(reduction),
                source_bits=raw, sampling_meets_risk=(reduction <= gamma/4),
                public_sample_bits=wire, feasible_upper_bits=chosen, lower_bits_conservative=low,
                independent_signs=signs, repeated_pairs_per_sign=rep,
                attained_fraction=str(factor), public_samples=samples)


def paired_slots():
    # Small dimensions, including rows split across assignments and neutral slots.
    checks = 0
    for rows, pairs in [(1, 3), (2, 3), (3, 2)]:
        count = rows * pairs
        for signs in range(1, count + 1):
            repeat = count // signs
            for x in itertools.product((-1, 1), repeat=signs):
                for y in itertools.product((-1, 1), repeat=signs):
                    positions = []
                    for i in range(count):
                        g = i // repeat
                        if g >= signs:
                            positions.append((0, (0, -70), (0, -70)))
                        else:
                            a = (-70, 0) if y[g] == 1 else (0, -70)
                            positions.append((0 if x[g] == 1 else 1, a, a[::-1]))
                    for at in range(0, count, pairs):
                        for which in (1, 2):
                            assert sum(v == 0 for p in positions[at:at+pairs]
                                       for v in p[which]) == pairs
                    delta = sum((a[t] == -70) - (b[t] == -70) for t, a, b in positions)
                    assert delta == repeat * sum(l * r for l, r in zip(x, y))
                    checks += 1
    return checks


def probe_sampling():
    # The row net uses exact rational native-term values; no independence of
    # candidate-dependent terms from their sampling probabilities is assumed.
    rows = [([0, 3, 2], [0, 11, -4], [0, -3, 6]),
            ([1, 0, 5], [4, 0, -8], [-3, 0, 9]),
            ([0, 0, 0], [0, 0, 0], [0, 0, 0])]
    overall = 0
    for weights, a, b in rows:
        mass = sum(weights)
        envelope = 8
        assert mass <= envelope
        expect = sum(Fraction(w, envelope) * envelope * Fraction(l-r, w)
                     for w, l, r in zip(weights, a, b) if w)
        assert expect == sum(a) - sum(b)
        overall += expect
    # Independently enumerate all private seed schedules, with quantized row
    # probabilities and all distinct pairs of sampling indices.
    q, terms = 7, 5
    schedules = [[(a*k+b) % q for k in range(terms)] for a in range(q) for b in range(q)]
    for left, right in itertools.combinations(range(terms), 2):
        assert len({(s[left], s[right]) for s in schedules}) == q*q
    buckets = [(3*u)//q for u in range(q)]
    assert all(abs(Fraction(buckets.count(i), q)-Fraction(1, 3)) <= Fraction(1, q) for i in range(3))
    return {"row_mean_of_contrasts": str(Fraction(overall, len(rows))),
            "private_prime": q, "checked_pairs_of_samples": terms*(terms-1)//2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    native = json.loads((HERE.parent / "random-lower/certificate.json").read_text(encoding="utf8"))
    dyadic = json.loads((HERE / "dyadic/certificate.json").read_text(encoding="utf8"))
    strength = Fraction(dyadic["lambda_exact"])
    assert strength == Fraction(H, 2048)
    assert dyadic["scorer_dll_sha256"] == native["native"]["scorer_dll_sha256"]
    limit = 300_000_000
    fallback_constant = limit*(16*V+64)*(4*gamma_bound(limit))**2
    assert fallback_constant < 620_000
    term = Fraction.from_float(float.fromhex(native["native"]["p_hex"]))
    assert (2**47 * H * term).denominator == 1 and 2**47 * H * term < 2**48
    per_term_error = Fraction(1, 2**17) + Fraction(85, 2**24) + Fraction(1, 2**126)
    assert Fraction(101, 100) * (84 + 2*per_term_error) < 85
    cases = [(n, Fraction(1, 10000)) for n in (1, 147838, 1000000, 100000000)]
    cases.extend([(147838, Fraction(1, 1000)), (1, Fraction(1, 2)), (limit, Fraction(1, 100000000000))])
    result = {"V": V, "bits_per_draw": 50, "lambda": str(strength),
              "maximum_fallback_constant": float(fallback_constant),
              "small_slot_configurations": paired_slots(),
              "sampling_checks": probe_sampling(),
              "examples": [costs(n, g, strength) for n, g in cases]}
    data = (json.dumps(result, indent=2, ensure_ascii=False)+"\n").encode()
    path = HERE / "certificate.json"
    if args.write:
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise SystemExit("Certificate differs")
    print(f"Verified {result['small_slot_configurations']} sign configurations, seven parameter cases and the sampling identities.")


if __name__ == "__main__":
    main()

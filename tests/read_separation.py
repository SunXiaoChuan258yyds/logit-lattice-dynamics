"""Outward-rounded enclosures for all four group64 forward KL values in Proposition read-separation."""
from decimal import Decimal, localcontext


def exact(x):
    value = Decimal(x)
    return value, value


def plus(x, y):
    return (x[0] + y[0]).next_minus(), (x[1] + y[1]).next_plus()


def times(x, y):
    values = [a * b for a in x for b in y]
    return min(values).next_minus(), max(values).next_plus()


def divide(x, y):
    if y[0] <= 0:
        raise ValueError("Positive denominator required")
    return times(x, ((1 / y[1]).next_minus(), (1 / y[0]).next_plus()))


def total(xs):
    result = exact(0)
    for x in xs:
        result = plus(result, x)
    return result


def exp(x):
    return x[0].exp().next_minus(), x[1].exp().next_plus()


def log(x):
    return x[0].ln().next_minus(), x[1].ln().next_plus()


def check():
    # Decimal.exp and ln are correctly rounded to nearest; adjacent decimal
    # endpoints enclose the exact result. All input dyadics are exact decimals.
    with localcontext() as ctx:
        ctx.prec = 50
        logits = [exact(x) for x in ("0", "7.5", "7.125", "7.25")]
        weights = [times(exact(count), exp(z)) for count, z in zip((1, 1, 31, 31), logits)]
        mass = [divide(x, total(weights)) for x in weights]
        mean = total(times(p, z) for p, z in zip(mass, logits))
        assert Decimal(4) < mean[0] < mean[1] < Decimal("7.5")
        # The last clean mass is split into equal halves for all four calculations.
        probs = mass[:3] + [times(exact(".5"), mass[3])] * 2
        specs = (
            ("all low", "-.125", "-.25", "-.25", ".00230", ".00232"),
            ("only B high", "-.125", ".25", ".25", ".01698", ".01700"),
            ("all high", ".375", ".25", ".25", ".00282", ".00284"),
            ("half the B high", "-.125", "-.25", ".25", ".01903", ".01906"),
        )
        for label, a, b1, b2, lower, upper in specs:
            errors = [exact(x) for x in (0, 0, a, b1, b2)]
            weighted_exp = total(times(p, exp(e)) for p, e in zip(probs, errors))
            weighted_error = total(times(p, e) for p, e in zip(probs, errors))
            kl = plus(log(weighted_exp), times(exact(-1), weighted_error))
            assert Decimal(lower) < kl[0] <= kl[1] < Decimal(upper)
            print(f"{label}: [{kl[0]}, {kl[1]}]")


def check_alternation():
    # Independent direct KL of each of the 13 reachable code strings.
    with localcontext() as ctx:
        ctx.prec = 50
        k = 12
        step = exact(".75")
        eta = exact(".0003")
        normalizers = [
            times(exact(".72"), exp(plus(divide(times(exact(j), step), exact(k)),
                                         eta if j % 2 else exact(0))))
            for j in range(k + 1)
        ]
        denominator = plus(exp(step), exact(-1))
        lows = []
        for left, right in zip(normalizers, normalizers[1:]):
            factor = divide(times(exact(k), plus(right, times(exact(-1), left))), denominator)
            lows.append(log(factor))
        assert -step[0] < lows[0][0] and lows[-1][1] < 0
        assert all(left[1] < right[0] for left, right in zip(lows, lows[1:]))
        losses = []
        for j in range(k + 1):
            errors = [plus(low, step) if i < j else low for i, low in enumerate(lows)]
            log_normalizer = log(divide(total(exp(e) for e in errors), exact(k)))
            mean_error = divide(total(errors), exact(k))
            losses.append(plus(log_normalizer, times(exact(-1), mean_error)))
        budget = plus(losses[0], divide(eta, exact(2)))
        verdicts = []
        for j, loss in enumerate(losses):
            if j % 2:
                assert loss[0] > budget[1]
                verdicts.append("R")
            else:
                assert loss[1] < budget[0]
                verdicts.append("A")
        print(f"Alternation at K={k}: {''.join(verdicts)}")


if __name__ == "__main__":
    check()
    check_alternation()


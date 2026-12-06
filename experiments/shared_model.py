"""Shared-head probability, response matrices, predictions and independent integer forwards."""
import numpy as np

K = 7
WIDTHS = (2, 8)
TIMES = (0, 1, 4, 8, 16, 32)
SEEDS = tuple(range(7411, 7419))
TEMPERATURES = (.25, .5, 1., 2., 4., 8., 16.)
RATES = (.125, .25, .5, 1., 2., 4.)


def softmax(z):
    p = np.exp(z - z.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def phase_average(z, h, jacobian=False):
    scaled = z / h
    base = np.floor(scaled)
    frac = scaled - base
    order = np.argsort(-frac, axis=1, kind="stable")
    ranks = np.argsort(order, axis=1)
    # state j is the integer forward after the first j threshold crossings.
    k = z.shape[1]
    states = softmax(h * (base[:, None, :] + (ranks[:, None, :] < np.arange(k + 1)[None, :, None])))
    jump = np.diff(states, axis=1)
    q = states[:, 0] + np.einsum("nr,nrk->nk", np.take_along_axis(frac, order, axis=1), jump)
    if not jacobian:
        return q
    # jump's row is the output coordinate, and its switch identifies the input coordinate.
    jac = np.take_along_axis(jump, ranks[:, :, None], axis=1).transpose(0, 2, 1) / h
    return q, jac


def hard_forward(z, h, rotation):
    # Direct integer outputs at all 64 rotated, equally spaced thresholds.
    scores = np.zeros_like(z)
    for j in range(0, 64, 8):
        u = (rotation[None, :, None] + np.arange(j, j + 8)[:, None, None]) / 64.
        scores += softmax(h * np.floor(z[None] / h + u)).sum(axis=0)
    return scores / 64.


def response_matrix(x, jac):
    return np.einsum("na,nb,nij->aibj", x, x, jac, optimize=True).reshape(x.shape[1]*K, -1) / len(x)


def powers(matrix, direction, eta):
    vector = direction.ravel().copy()
    a = np.eye(len(vector)) - eta * matrix
    result = []
    for t in range(TIMES[-1] + 1):
        if t in TIMES:
            result.append(vector.reshape(direction.shape).copy())
        vector = a @ vector
    return np.stack(result)


def train_and_predict(x, y, h):
    n, d = x.shape
    onehot = np.eye(K)[y]
    gram = x.T @ x / n
    L = np.linalg.eigvalsh(gram)[-1]
    ridge = .04 * L / h
    eta = .6 * h / (L + h * ridge)
    w = np.zeros((d, K))
    for iteration in range(5000):
        p = phase_average(x @ w, h)
        grad = x.T @ (p - onehot) / n + ridge * w
        residual = np.linalg.norm(grad) / ridge
        if residual < 1e-8:
            break
        w -= eta * grad
    else:
        raise ArithmeticError("Stationary point did not converge")
    z = x @ w
    p, jac = phase_average(z, h, True)
    half = n // 2
    domain_difference = x[:half].T @ (p[:half] - onehot[:half]) - x[half:].T @ (p[half:] - onehot[half:])
    D = domain_difference * (.12 * h / (np.linalg.norm(x, axis=1).max() * np.linalg.norm(domain_difference)))
    identity = ridge * np.eye(d * K)
    A = response_matrix(x, jac) + identity
    factor = np.kron(gram, jac.mean(axis=0)) + identity
    full = powers(A, D, eta)
    directions = {"full":full, "factorized":powers(factor, D, eta),
                  "fixed":np.repeat(D[None], len(TIMES), axis=0),
                  "linear":np.stack([D - t * eta * (A @ D.ravel()).reshape(D.shape) for t in TIMES])}
    for index, temp in enumerate(TEMPERATURES):
        p = softmax(z / temp)
        smooth = (p[:, :, None] * np.eye(K) - p[:, :, None] * p[:, None, :]) / temp
        directions[f"temp{index}"] = powers(response_matrix(x, smooth) + identity, D, eta)
    return w, directions, {"L":float(L), "ridge":float(ridge), "eta":float(eta), "iterations":iteration,
        "stationary_error_bound":float(residual), "jacobian_asymmetry":float(np.linalg.norm(A - A.T)),
        "factorization_discrepancy":float(np.linalg.norm(A - factor)),
        "initial_pulse_norm":float(np.linalg.norm(D))}


def paired_run(x, target, w, direction, h, eta, ridge, seed, exact=False):
    rng = np.random.default_rng(seed)
    plus, minus = w + direction, w - direction
    history = []
    for step in range(TIMES[-1] + 1):
        if step in TIMES:
            history.append(np.stack((plus, minus)))
        if step == TIMES[-1]:
            break
        rotation = rng.random(len(x))
        for branch in (plus, minus):
            z = x @ branch
            p = phase_average(z, h) if exact else hard_forward(z, h, rotation)
            branch -= eta * (x.T @ (p - target) / len(x) + ridge * branch)
    return np.stack(history)

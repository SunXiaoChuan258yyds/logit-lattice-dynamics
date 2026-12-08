"""Evaluate registered menus. All dot products, realised contrasts and variances are rational."""
import argparse
from fractions import Fraction as F
import hashlib
import math
import time

from writer import (CROSS, D, FILES, HERE, MASS_UNIT, Q, RAW, V, counts, kernel, levels, load,
                    np, read, save, sha, source, stream)

DRAWS = 128
GAMMA = F(1,10000)


def exact(x):
    return dict(value=float(x),numerator=str(x.numerator),denominator=str(x.denominator))


def ticks(z, d):
    a = np.ldexp(np.asarray(z,np.float64),d)
    if np.max(np.abs(a),initial=0) < 2**61:
        return a.astype(np.int64)
    return np.array([int(v) for v in a],dtype=object)


def dot_counts(a, k):
    """Exact integer dot for many nonnegative count rows, including cancellation."""
    if k.dtype == object:
        return a.astype(object) @ k
    limit = int(np.max(np.abs(k),initial=0))
    bound = int(np.max(a.sum(axis=1),initial=0))
    if limit*bound < 2**62:
        return a @ k
    # Split signed coefficients until every machine dot fits int64.
    hi, lo = np.divmod(k,1<<20)
    return dot_counts(a,hi).astype(object)*(1<<20) + dot_counts(a,lo).astype(object)


def candidate_arrays(manifest, folder):
    arrays = {}
    for index in manifest["arrays"]:
        f = folder/index["file"]
        digest = hashlib.sha256()
        with open(f,"rb") as fp:
            for block in iter(lambda: fp.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != index["sha256"]:
            raise ValueError(f"Wrong candidate array {f}")
        arr = np.load(f,allow_pickle=False,mmap_mode="r")
        if list(arr.shape) != index["shape"]:
            raise ValueError("Wrong candidate shape")
        arrays[index["chunk"]] = (arr,{j:k for k,j in enumerate(index["positions"])})
    return arrays


def candidates(names):
    results = {}
    for name in names:
        manifest = load(CROSS/"forwards"/(name+".json"))
        scored = load(CROSS/"scores"/(name+".json"))
        weight = load(CROSS/"objects.json")["objects"][name]
        if manifest["weight"]["sha256"] != weight["sha256"] or scored["candidate"] != name:
            raise ValueError("Mismatched candidate identity")
        by_key = {(r["chunk"],r["position"]):r for r in scored["rows"]}
        arrays = candidate_arrays(manifest, RAW/"candidate-rows"/name)
        results[name] = (arrays,by_key,weight["sha256"])
    return results


def read_archive(index, receipt):
    data = (HERE/FILES[index]).read_bytes()
    if sha(data) != receipt["archives"][index]["sha256"]:
        raise ValueError("Wrong physical archive")
    style, rows = read(data)
    if style != index:
        raise ValueError("Wrong count rule")
    return rows


def evaluate(partial=False):
    registered = [tuple(pair) for pair in load(CROSS/"objects.json")["pairs"]]
    names = [name for pair in registered for name in pair]
    if partial:
        names = [name for name in names if (CROSS/"scores"/(name+".json")).exists()]
    pairs = [(a,b) for a,b in registered if a in names and b in names]
    if not pairs:
        raise ValueError("No complete matched pair")
    data = candidates(names)
    receipt = load(HERE/"archives.json")
    archives = [read_archive(i,receipt) for i in range(2)]
    native = dict.fromkeys(names,F(0))
    linear = dict.fromkeys(names,F(0))
    # 128 RNG scores and two independently reconstructed archive scores.
    scores = {n:[F(0)]*(DRAWS+2) for n in names}
    variance = dict.fromkeys(pairs,F(0))
    nrows = 0
    max_range = dict.fromkeys(names,0.)
    c_bounds = {n:[math.inf,-math.inf] for n in names}
    masses = []
    with kernel() as (weights, normalizer, meta):
        if meta != receipt["runtime"]:
            raise ValueError("Mismatch with physical writer's native arithmetic")
        for c,j,t,raw,active in source():
            ids, p, mass, base, residual = levels(weights(raw,V))
            if len(ids) != active:
                raise ValueError("Different active support")
            nrows += 1
            masses.append(mass/MASS_UNIT)
            samples = np.empty((DRAWS+2,active),dtype=np.int64)
            rng = stream(c,j)
            for first in range(0,DRAWS,8):
                samples[first:first+8] = counts(rng,base,residual,8)
            for index,archive in enumerate(archives):
                target, digest, m, nonzero, values, _ = archive[c,j]
                offsets = np.searchsorted(ids,nonzero)
                if (target,digest,m) != (t,receipt["source_sha256"],mass) or not np.array_equal(ids[offsets],nonzero):
                    raise ValueError("Different native identity, mass or support")
                samples[DRAWS+index] = 0
                samples[DRAWS+index,offsets] = values
            if not np.array_equal(samples[0],samples[DRAWS]):
                raise ValueError("First seeded draw differs from restored physical archive")
            # Smallest common per-row binary unit sufficient for all FP32 coordinates.
            components = {}
            d = 0
            for name,(arrays,by_key,_) in data.items():
                arr, offsets = arrays[c]
                z = arr[offsets[j]]
                norm = normalizer(z)
                lo,hi = float(z.min()),float(z.max())
                actual = by_key[c,j]
                if actual["target"] != t or float(np.float32(norm-z[t])) != actual["nll"]:
                    raise ValueError("Independent scalar normalizer failed target NLL check")
                native[name] += F(actual["kld"])
                zpart = np.r_[z[ids], np.float32(norm), np.float32(lo), np.float32(hi)]
                nonzero = zpart[zpart!=0]
                if len(nonzero):
                    min_exp = int(np.frexp(nonzero)[1].min())
                    d = max(d,min(149,24-min_exp))
                components[name] = zpart
                max_range[name] = max(max_range[name],hi-lo)
                c_bounds[name] = [min(c_bounds[name][0],norm),max(c_bounds[name][1],norm)]
            centered = {}
            for name, vals in components.items():
                zz = ticks(vals,d)
                z = zz[:-3]
                norm,lo,hi = map(int,zz[-3:])
                center = hi+lo
                if z.dtype != object and abs(center) + 2*int(np.max(np.abs(z),initial=0)) >= 2**62:
                    z = z.astype(object)
                k = 2*z-center
                centered[name] = k
                const = mass*(2*norm-center)
                divisor = MASS_UNIT << (d+1)
                # p and k products can exceed binary64 and int64; Python int accumulates.
                dot = sum(int(a)*int(b) for a,b in zip(p,k))
                linear[name] += F(const-dot,divisor)
                s = dot_counts(samples,k)
                for idx,value in enumerate(s):
                    scores[name][idx] += F(Q*const-MASS_UNIT*int(value),Q*divisor)
            for a,b in pairs:
                coeff = centered[b].astype(object)-centered[a]
                varnum = sum(int(r)*(D-int(r))*int(k)**2 for r,k in zip(residual,coeff))
                variance[a,b] += F(varnum, (D*Q*(1 << (d+1)))**2)
    if nrows != 64 or any(len(archive) != nrows for archive in archives):
        raise ValueError("Incomplete registered row set")
    outputs = []
    for a,b in pairs:
        truth = (native[a]-native[b])/nrows
        mean = (linear[a]-linear[b])/nrows
        bias = mean-truth
        var = variance[a,b]/nrows**2
        diff = [(x-y)/nrows for x,y in zip(scores[a],scores[b])]
        if diff[0] != diff[DRAWS]:
            raise ValueError("Physical and first-seed contrast mismatch")
        deltas = [v-truth for v in diff[:DRAWS]]
        flips = sum(x*truth<0 for x in diff[:DRAWS])
        ties = sum(x==0 for x in diff[:DRAWS])
        def regret(x):
            return abs(truth) if (x>0 and truth<0) or (x<=0 and truth>0) else F(0)
        def physical(x):
            return dict(contrast=exact(x),error=float(x-truth),tie=x==0,strict_flip=x*truth<0,
                        chosen=b if x>0 else a,regret=float(regret(x)),regret_over_gamma=regret(x)>GAMMA)
        outputs.append(dict(pair=[a,b],machine=exact(truth),linear_expectation=exact(mean),
            machine_bias=exact(bias),variance=exact(var),std=math.sqrt(var),
            rmse_to_native=math.sqrt(var+bias*bias),physical_first=physical(diff[DRAWS]),
            physical_nearest=physical(diff[DRAWS+1]),draws=DRAWS,
            estimated_contrasts=[float(x) for x in diff[:DRAWS]],mean_error=float(sum(deltas)/DRAWS),
            mean_absolute_error=float(sum(map(abs,deltas))/DRAWS),maximum_absolute_error=float(max(map(abs,deltas))),
            rms_error=math.sqrt(sum(x*x for x in deltas)/DRAWS),strict_flips=flips,ties=ties,
            mean_regret=float(sum(regret(x) for x in diff[:DRAWS])/DRAWS),
            regret_over_gamma=sum(regret(x)>GAMMA for x in diff[:DRAWS])))
    model = {name:dict(weight_sha256=data[name][2],mean_native_kld=float(native[name]/nrows),
                max_logit_range=max_range[name],normalizer_range=c_bounds[name]) for name in names}
    value = dict(status="partial" if partial else "complete",rows=nrows,Q=Q,V=V,draws=DRAWS,
        active_mass_range=[min(masses),max(masses)],model=model,pairs=outputs,
        archives=receipt["archives"],effective_bytes=receipt["effective_native_bytes"],
        runtime=meta,uniform_bits=40,seed=20261208)
    path = HERE/("partial.json" if partial else "results.json")
    if partial and path.exists() and set(load(path)["model"]) != set(names):
        path = HERE/("partial-" + "-".join(names) + ".json")
    save(path,value)
    if not partial:
        from report import write_report
        write_report(value)
    for v in outputs:
        print(v["pair"], v["machine"]["value"], v["std"], v["strict_flips"], v["regret_over_gamma"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial",action="store_true",help="Check currently completed physical candidates only.")
    mode.add_argument("--wait",action="store_true",help="Wait for all six existing forward/score jobs; never starts a model.")
    args = parser.parse_args()
    if args.wait:
        required = [CROSS/"scores"/(name+".json") for pair in load(CROSS/"objects.json")["pairs"] for name in pair]
        while not all(path.is_file() for path in required):
            time.sleep(45)
    evaluate(args.partial)


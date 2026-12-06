"""One minibatch of genuine next-token SGD from a tied output head.

Run 'predict' using calibration only. After a public Git lock run 'score --lock SHA'.
No texts or checkpoint tensors are saved. The two score implementations sum
over threshold states or, for calibration, integrate sorted logit coefficients.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tarfile
import tempfile

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

from checkpoint import ROOT, MODEL_FILES, REV, CORPORA, digest, git_lock, load_archive, save_csv, save_json


OUT = ROOT / "results/noise"
PRE = ROOT / "forecasts/noise"
ETA = 0.1
BB = (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65)
CB = (1, 2, 4, 16, 64)
PAIRS = ("is/was of/to in/on a/the and/or he/she this/that his/her will/would can/could "
         "we/they from/with for/by at/as it/they has/had be/been more/most their/our "
         "have/has but/so if/when which/that you/we not/only new/old").split()


def generator(*parts):
    key = "|".join(map(str, ("noise-natural-v1", *parts))).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def corpus(role, tokenizer, archive):
    roles = {"calibration": 0, "update": 1, "validation": 2}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
        members = {m.name.removeprefix("./"): m for m in tf.getmembers()
                   if m.isfile() and re.fullmatch(r"(?:\./)?20news-bydate-train/[^/]+/\d+", m.name)}
        key = lambda n: digest(("noise-natural-v1|" + n).encode())
        start = 768 * roles[role]
        names = sorted(members, key=key)[start:start + 768]
        assert len(names) == 768
        docs = []
        for n in names:
            with tf.extractfile(members[n]) as f:
                body = f.read().decode("latin1").replace("\r\n", "\n").replace("\r", "\n").partition("\n\n")[2]
            docs.append(np.asarray(tokenizer.encode(body, add_special_tokens=False).ids[:256], dtype=int))
    return docs, digest("\n".join(key(n) for n in names).encode())


def pair_counts(docs, ids):
    return np.array([[np.count_nonzero(d[1:] == i) for i in ids] for d in docs])


def select_pairs(docs, tokenizer):
    counts = Counter(i for doc in docs for i in doc[1:])
    candidates = []
    for index, name in enumerate(PAIRS):
        words = name.split("/")
        ids = [tokenizer.encode(" " + w, add_special_tokens=False).ids for w in words]
        if any(len(v) != 1 for v in ids):
            continue
        ids = [v[0] for v in ids]
        freq = [counts[i] for i in ids]
        if min(freq) < 100:
            continue
        if freq[0] < freq[1]:
            words.reverse()
            ids.reverse()
            freq.reverse()
        contrast = (freq[0] - freq[1]) / sum(freq)
        candidates.append(dict(words=words, ids=ids, counts=list(map(int, freq)),
                               contrast=contrast, index=index))
    low = min(candidates, key=lambda c: (c["contrast"], c["index"]))
    moderate = min((c for c in candidates if c != low), key=lambda c: (abs(c["contrast"]-.25), c["index"]))
    return {"low": low, "moderate": moderate}


def A(h):
    return (np.logaddexp(h/2, -h/2) - np.log(2)) / h


def binomialLaw(p, b):
    if b == "inf":
        return np.array([2*p-1]), np.array([1.])
    return (2*np.arange(b+1)/b-1,
            np.array([math.comb(b, k)*p**k*(1-p)**(b-k) for k in range(b+1)]))


def binary_predict(p, v, b, h):
    m, w = binomialLaw(p, b)
    u = ETA*m*np.tanh(h/2)/h
    return (float(ETA*(A(h)*np.dot(w, abs(m))-(2*p-1)*(2*v-1)/2)),
            float(np.dot(w, -v*np.log1p(u)-(1-v)*np.log1p(-u))))


def widths_binary(delta):
    p = (1+delta)/2
    roots = []
    for b in (2, "inf"):
        lo, hi = .0001, 512.
        if binary_predict(p, p, b, lo)[0]*binary_predict(p, p, b, hi)[0] >= 0:
            return .5, []
        for _ in range(70):
            mid = (lo+hi)/2
            if binary_predict(p, p, b, mid)[0] > 0:
                hi = mid
            else:
                lo = mid
        roots.append((lo+hi)/2)
    mid = sum(roots)/2
    return (mid if mid >= ETA else .5), roots


def feature_model(model_path, contexts):
    with safe_open(str(model_path / "model.safetensors"), framework="pt", device="cpu") as f:
        table = f.get_slice("gpt_neox.embed_in.weight")
        k = table.get_shape()[0]
        emb = np.stack([table[int(i):int(i)+1].double().numpy()[0] for i in contexts])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    features = np.column_stack([np.ones(len(emb)), emb]) / np.sqrt(2.)
    return k, features, features @ features.T


def events(docs, contexts, k):
    ctx = np.full(k, -1, dtype=int)
    ctx[contexts] = np.arange(len(contexts))
    parts = [np.column_stack([ctx[d[:-1]], d[1:]]) for d in docs]
    pairs = np.concatenate(parts)
    pairs = pairs[pairs[:, 0] >= 0]
    joint = np.bincount(pairs[:, 0]*k+pairs[:, 1], minlength=len(ctx[contexts])*k)
    return pairs, joint.reshape(len(contexts), k)/len(pairs)


def token_strengths(batch, gram):
    ids, inv = np.unique(batch[:, 1], return_inverse=True)
    counts = np.zeros((len(gram), len(ids)))
    np.add.at(counts, (batch[:, 0], inv), 1/len(batch))
    return ids, gram @ counts


def population_strengths(joint, gram):
    ids = np.nonzero(joint.sum(axis=0))[0]
    return ids, gram @ joint[:, ids]


def coefficients(ranks, h, k):
    return np.diff(np.log1p(np.arange(ranks+1) * np.expm1(h)/k))/h


def rank_forecast(ids, strengths, joint_val, widths):
    masses = joint_val.sum(axis=1)
    sorted_average = masses @ np.sort(strengths, axis=1)[:, ::-1]
    align = np.sum(joint_val[:, ids]*strengths)
    return ETA*np.array([sorted_average @ coefficients(len(ids), h, joint_val.shape[1])-align for h in widths])


def direct_threshold_score(ids, strengths, joint_val, widths):
    order = np.argsort(-strengths, axis=1)
    z = ETA*np.take_along_axis(strengths, order, axis=1)
    gaps = z-np.pad(z[:, 1:], ((0, 0), (0, 1)))
    high_mass = np.take_along_axis(joint_val[:, ids], order, axis=1).cumsum(axis=1)
    gaps_mass = joint_val.sum(axis=1) @ gaps
    target = np.sum(high_mass*gaps)
    ranks = np.arange(1, len(ids)+1)
    return np.array([gaps_mass @ np.log1p(ranks*np.expm1(h)/joint_val.shape[1])/h-target for h in widths])


def contextual_samples(pairs, joint_val, gram, widths, b, n, role, scorer):
    rng = generator(role, "context", b)
    batches = pairs[rng.integers(len(pairs), size=(n, b))]
    if scorer == rank_forecast:
        # Average rank and alignment statistics once for a sweep over spacings.
        rank_sum = np.zeros(b)
        align_sum = 0.
        masses = joint_val.sum(axis=1)
        for batch in batches:
            ids, s = token_strengths(batch, gram)
            rank_sum[:len(ids)] += masses @ np.sort(s, axis=1)[:, ::-1]
            align_sum += np.sum(joint_val[:, ids]*s)
        return ETA*np.array([rank_sum @ coefficients(b, h, joint_val.shape[1])-align_sum for h in widths])/n
    return np.vstack([scorer(*token_strengths(batch, gram), joint_val, widths) for batch in batches])


def dense_audit(batch, features, joint_val, widths):
    k, dim = joint_val.shape[1], features.shape[1]
    # Gradient of ordinary softmax CE at zero weights. All K output rows update.
    w = np.broadcast_to(-ETA*features[batch[:, 0]].mean(axis=0)/k, (k, dim)).copy()
    np.add.at(w, batch[:, 1], ETA*features[batch[:, 0]]/len(batch))
    logits = features @ w.T
    logits -= logits.min(axis=1, keepdims=True)
    result = []
    for h in widths:
        change = 0.
        for row, joint in zip(logits, joint_val):
            edges = np.unique(np.clip(np.r_[0., 1.-row/h, 1.], 0., 1.))
            for low, high in zip(edges, edges[1:]):
                rounded = h*np.floor(row/h+(low+high)/2)
                logprob = rounded - np.log(np.exp(rounded).sum())
                change -= (high-low)*(joint @ (logprob+np.log(k)))
        result.append(change)
    return np.array(result)


def predict(model_path, tok, archive):
    docs, key = corpus("calibration", tok, archive)
    pairs = select_pairs(docs, tok)
    mid, roots = widths_binary(pairs["moderate"]["contrast"])
    binary = []
    for name, cfg in pairs.items():
        cfg["widths"] = [1.] if name == "low" else sorted(set([1., mid]))
        p = cfg["counts"][0]/sum(cfg["counts"])
        for h in cfg["widths"]:
            for b in (*BB, "inf"):
                draw, ensemble = binary_predict(p, p, b, h)
                binary.append(dict(pair=name, h=h, B=b, draw=draw, ensemble=ensemble))
    prev = Counter(int(i) for d in docs for i in d[:-1])
    contexts = sorted(prev, key=lambda i: (-prev[i], i))[:4]
    k, _, gram = feature_model(model_path, contexts)
    occ, joint = events(docs, contexts, k)
    all_h = np.arange(.5, 32.5, .5)
    finite = contextual_samples(occ, joint, gram, all_h, 2, 4096, "calibration", rank_forecast)
    pop_inputs = population_strengths(joint, gram)
    pop = rank_forecast(*pop_inputs, joint, all_h)
    h_index = int(np.argmax(np.minimum(finite, -pop)))
    selected = float(all_h[h_index])
    hs = sorted(set([selected, 8., 16.]))
    context_rows = []
    for b in (*CB, "inf"):
        if b == "inf":
            values = rank_forecast(*pop_inputs, joint, hs)
        else:
            values = contextual_samples(occ, joint, gram, hs, b, 4096, "calibration", rank_forecast)
        context_rows += [dict(h=h, B=b, draw=val) for h, val in zip(hs, values)]
    meta = dict(model=REV, model_files=MODEL_FILES, corpus=CORPORA["newsgroups"][1], partition=key,
                docs=len(docs), pairs=pairs, contextual_occurrences=len(occ), contexts=contexts,
                context_labels=[tok.decode([i]) for i in contexts], contexts_counts=[prev[i] for i in contexts],
                K=k, gram=gram.tolist(), moderate_roots=roots, moderate_width=mid, contextual_width=selected)
    PRE.mkdir(parents=True, exist_ok=True)
    save_json(PRE/"selection.json", meta)
    save_csv(PRE/"binary.csv", binary)
    save_csv(PRE/"context.csv", context_rows)
    save_csv(PRE/"widths.csv", [dict(h=h, finite_two=f, population=p) for h,f,p in zip(all_h,finite,pop)])
    print(json.dumps(dict(pairs=pairs, mid=mid, roots=roots, contextual_width=selected,
                          contextual_finite=finite[h_index], contextual_population=pop[h_index],
                          K=k, n=len(occ)), indent=2))


def means(x):
    return float(np.mean(x)), float(np.std(x, ddof=1)/np.sqrt(len(x))) if len(x)>1 else 0.


def binary_scores(m, v, h):
    # Exact rounded rows: uniform, top class 1, or top class 2.
    mass = abs(m)*ETA/h
    first_high = m >= 0
    prob_hi = 1/(1+np.exp(-h))
    p1 = np.where(first_high, prob_hi, 1-prob_hi)
    high_ce = -v*np.log(p1)-(1-v)*np.log1p(-p1)
    draw = mass*(high_ce-np.log(2))
    mean1 = .5 + mass*(p1-.5)
    ensemble = -v*np.log(2*mean1)-(1-v)*np.log(2*(1-mean1))
    return draw, ensemble


def score(model_path, tok, archive, lock):
    for file in (Path(__file__), ROOT/"experiments/checkpoint.py", ROOT/"docs/NOISE_PREREG.md",
                 *(PRE/name for name in ("selection.json","binary.csv","context.csv","widths.csv"))):
        git_lock(lock, file)
    meta = json.loads((PRE/"selection.json").read_text(encoding="utf8"))
    docs_t, hash_t = corpus("update", tok, archive)
    docs_v, hash_v = corpus("validation", tok, archive)
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(lock=lock, update_hash=hash_t, validation_hash=hash_v, binary={}, doc_bootstrap={})
    binary, parity, doc_rows = [], [], []
    for name, cfg in meta["pairs"].items():
        t = pair_counts(docs_t, cfg["ids"])
        v = pair_counts(docs_v, cfg["ids"])
        for role, counts in (("update",t), ("validation",v)):
            doc_rows += [dict(pair=name, role=role, doc=i, first=a, second=b) for i,(a,b) in enumerate(counts)]
        p_t = t[:,0].sum()/t.sum()
        p_v = v[:,0].sum()/v.sum()
        report["binary"][name] = dict(update_counts=t.sum(axis=0).tolist(), validation_counts=v.sum(axis=0).tolist(),
                                      update_contrast=2*p_t-1, validation_contrast=2*p_v-1)
        outcomes = np.concatenate([np.full(int(t[:,0].sum()), 1), np.full(int(t[:,1].sum()), -1)])
        for b in (*BB, "inf"):
            if b == "inf":
                batch_mean = np.array([outcomes.mean()])
            else:
                rng = generator("score", name, b)
                batch_mean = outcomes[rng.integers(len(outcomes), size=(32768, b))].mean(axis=1)
            for h in cfg["widths"]:
                draw, ens = binary_scores(batch_mean, p_v, h)
                dm, ds = means(draw)
                em, es = means(ens)
                binary.append(dict(pair=name,h=h,B=b,draw=dm,draw_mcse=ds,ensemble=em,ensemble_mcse=es))
        for h in cfg["widths"]:
            by_b = {r["B"]:r for r in binary if r["pair"]==name and r["h"]==h}
            for b in (2,4,8,16,32,64):
                a,c=by_b[b],by_b[b+1]
                se=np.hypot(a["draw_mcse"],c["draw_mcse"])
                diff=a["draw"]-c["draw"]
                parity.append(dict(pair=name,h=h,even_B=b,even_minus_odd=diff,mcse=se,z=diff/se))
        if name == "moderate":
            rng = generator("bootstrap", name)
            tb = t[rng.integers(len(t), size=(2000,len(t)))].sum(axis=1)
            vb = v[rng.integers(len(v), size=(2000,len(v)))].sum(axis=1)
            pp, vv = tb[:,0]/tb.sum(axis=1), vb[:,0]/vb.sum(axis=1)
            h = meta["moderate_width"]
            for b, abs_m in (("2",pp**2+(1-pp)**2),("inf",abs(2*pp-1))):
                loss = ETA*(A(h)*abs_m-(2*pp-1)*(2*vv-1)/2)
                report["doc_bootstrap"][b] = np.quantile(loss,[.025,.5,.975]).tolist()
    save_csv(OUT/"binary.csv",binary)
    save_csv(OUT/"parity.csv",parity)
    save_csv(OUT/"binary-documents.csv",doc_rows)
    k,features,gram=feature_model(model_path,meta["contexts"])
    assert np.allclose(gram,meta["gram"],atol=1e-12)
    train,joint_t=events(docs_t,meta["contexts"],k)
    valid,joint_v=events(docs_v,meta["contexts"],k)
    widths=sorted(set([meta["contextual_width"],8.,16.]))
    context=[]
    report["contextual_occurrences"]=[len(train),len(valid)]
    report["dense_max_error"]=0.
    for b in (*CB,"inf"):
        if b=="inf":
            output=direct_threshold_score(*population_strengths(joint_t,gram),joint_v,widths)[None,:]
        else:
            output=contextual_samples(train,joint_v,gram,widths,b,8192,"score",direct_threshold_score)
            rng=generator("audit",b)
            batch=train[rng.integers(len(train),size=b)]
            dense=dense_audit(batch,features,joint_v,widths)
            sparse=direct_threshold_score(*token_strengths(batch,gram),joint_v,widths)
            err=float(np.max(np.abs(dense-sparse)))
            assert err < 1e-11, (b,dense,sparse)
            report["dense_max_error"]=max(report["dense_max_error"],err)
        for h,col in zip(widths,output.T):
            avg,se=means(col)
            context.append(dict(h=h,B=b,draw=avg,mcse=se,lower=avg-1.96*se,upper=avg+1.96*se))
    save_csv(OUT/"context.csv",context)
    save_json(OUT/"report.json",report)
    print(json.dumps(report, indent=2))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("mode", choices=["predict","score"])
    parser.add_argument("--lock")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--cache",type=Path,default=Path(tempfile.gettempdir())/"logit-lattice-corpora")
    args=parser.parse_args()
    if args.mode=="score" and not args.lock:
        parser.error("score requires a published --lock commit")
    path=args.model or Path(tempfile.gettempdir())/"pretrain-renewal-pythia14m-20261205"
    if not path.exists() and not args.model:
        from huggingface_hub import snapshot_download
        path=Path(snapshot_download("EleutherAI/pythia-14m",revision=REV,allow_patterns=list(MODEL_FILES)))
    for name, sha in MODEL_FILES.items():
        if digest((path/name).read_bytes())!=sha:
            raise ValueError(f"Model checksum mismatch: {name}")
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    archive=load_archive("newsgroups",args.cache)
    if args.mode=="predict":
        predict(path,tok,archive)
    else:
        score(path,tok,archive,args.lock)


if __name__=="__main__":
    main()

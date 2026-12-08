"""Cross-score seven fixed, released GGUF outputs through the original native arithmetic."""
import gzip
import hashlib
import io
import sys
import numpy as np
from inputs import CROSS, HERE, NAMES, ROOT, SUFF, asset, save, sha

sys.path.insert(0, str(CROSS))
from encode import load_frame
sys.path.insert(0, str(SUFF))
from native_oracle import SOURCE, ZIG, compiled_oracle, subset
sys.path.insert(0, str(ROOT / "research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer


def main():
    m, tokens = load_frame()
    names = list(NAMES)
    arrays, bindings = [], {}
    for name in names:
        _, p, bind = asset(name)
        assert sha(p) == bind["logits_sha256"]
        arrays.append(np.load(p, mmap_mode="r", allow_pickle=False))
        assert arrays[-1].shape == (383, 248320) and arrays[-1].dtype == np.dtype("<f4")
        bindings[name] = bind
    ledger = np.empty((383, 7, 7), dtype="<f8")
    streams = [hashlib.sha256() for _ in names]
    with compiled_writer(SOURCE, ZIG) as (write, writer), compiled_oracle() as oracle:
        for i in range(383):
            t = int(tokens[147, 385 + i])
            for j, arr in enumerate(arrays):
                words = write(arr[i])
                streams[j].update(words.tobytes())
                for k, candidate in enumerate(arrays):
                    ledger[i, j, k] = oracle.score(candidate[i], words, t)["kld"]
                if i in (0, 191, 382):
                    _, lp, ids = subset(words, 248320)
                    for k, candidate in enumerate(arrays):
                        second = oracle.sparse_score(candidate[i], ids, lp[ids], t, lp[t], int(lp.argmax()))
                        assert second["kld"].hex() == float(ledger[i, j, k]).hex()
            if i % 64 == 0:
                print("Finished position", i, flush=True)
        provenance = {"writer": writer, "scorer": oracle.metadata}
    assert np.isfinite(ledger).all()
    with io.BytesIO() as raw:
        np.save(raw, ledger, allow_pickle=False)
        npy = raw.getvalue()
    data = gzip.compress(npy, compresslevel=9, mtime=0)
    path = HERE / "native-kld.npy.gz"
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == npy
    else:
        path.write_bytes(data)
    save(HERE / "measurement.json", dict(names=names, chunk=147, positions=[384, 766],
        shape=list(ledger.shape), ledger_npy_sha256=hashlib.sha256(npy).hexdigest(),
        original_token_header_sha256=m["header_sha256"],
        token_chunk_i32_sha256=hashlib.sha256(tokens[147].astype("<i4").tobytes()).hexdigest(),
        bindings=bindings, native_word_streams={n:h.hexdigest() for n,h in zip(names,streams)},
        independent_sparse_checks_positions=[384,575,766], **provenance))


if __name__ == "__main__":
    main()

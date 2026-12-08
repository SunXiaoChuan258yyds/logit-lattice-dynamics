"""Independent complete score replay with sorted active teacher IDs and native scalar arithmetic."""
import hashlib
import io
import gzip
import sys
import numpy as np
from inputs import CROSS, HERE, NAMES, ROOT, SUFF, asset, read, save, sha

sys.path.insert(0, str(CROSS))
from encode import load_frame
sys.path.insert(0, str(SUFF))
from native_oracle import SOURCE, ZIG, compiled_oracle, subset
sys.path.insert(0, str(ROOT / "research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer


def main():
    receipt = read(HERE / "measurement.json")
    raw = gzip.decompress((HERE / "native-kld.npy.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == receipt["ledger_npy_sha256"]
    expected = np.load(io.BytesIO(raw), allow_pickle=False)
    _, tokens = load_frame()
    arrays = []
    for n in NAMES:
        _, p, binding = asset(n)
        assert sha(p) == binding["logits_sha256"]
        arrays.append(np.load(p, mmap_mode="r", allow_pickle=False))
    streams = {}
    with compiled_writer(SOURCE,ZIG) as (write, _), compiled_oracle() as oracle:
        for j,n in enumerate(NAMES):
            digest = hashlib.sha256()
            for i in range(383):
                words = write(arrays[j][i])
                digest.update(words.tobytes())
                _, lp, ids = subset(words, 248320)
                target = int(tokens[147, 385+i])
                mx = int(np.argmax(lp))
                for k,arr in enumerate(arrays):
                    got = oracle.sparse_score(arr[i], ids, lp[ids], target, lp[target], mx)["kld"]
                    assert got.hex() == float(expected[i,j,k]).hex()
            streams[n] = digest.hexdigest()
            print("Checked", n, flush=True)
    assert streams == receipt["native_word_streams"]
    save(HERE / "native-check.json", dict(comparison="ordered active-ID scalar vs upstream dense scalar, bit equality",
        candidate_by_teacher_positions=int(expected.size), native_teacher_rows=len(NAMES)*383,
        replayed_word_streams=streams, ledger_npy_sha256=receipt["ledger_npy_sha256"]))


if __name__ == "__main__":
    main()

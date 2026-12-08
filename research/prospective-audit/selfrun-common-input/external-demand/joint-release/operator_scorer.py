"""Compare three public, revision-pinned perplexity.cpp blobs; optionally execute boundary rows."""
import argparse
import base64
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
FILES = {
    "neutral": ("ggml-org/llama.cpp", "a8c9a4e7ccba890d6a2644a235492f836a7371c3",
                "42a39345830f9d0745e6e6da2bb35cc021210d5fd39f2224f6914327fc0088c0"),
    "paper": ("ggml-org/llama.cpp", "845648f8a0a74c018feeb2209df046b16cb7522a",
              "393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24"),
    "fle-tag": ("sirfyyn/FastLocalExperts", "2b5dd26fd659d7dab182310e5486deb6b064e9cc",
                "deebe2c185512c0fb6e459ab9f630b11d4a53110ffecaf5503d7832a58a10b16"),
}


def sources(local):
    data = {}
    for name, (repo, revision, expected) in FILES.items():
        if local:
            blob = (local / (name + ".cpp")).read_bytes()
        else:
            url = f"https://api.github.com/repos/{repo}/contents/tools/perplexity/perplexity.cpp?ref={revision}"
            with urlopen(Request(url, headers={"User-Agent": "public-scorer-comparison"}), timeout=30) as response:
                blob = base64.b64decode(json.load(response)["content"])
        assert sha256(blob).hexdigest() == expected
        data[name] = blob
    lines = data["paper"].splitlines(keepends=True)
    assert b"if (params.n_chunks >= 0)" in lines[1721] and b"std::min(n_chunk, params.n_chunks)" in lines[1722]
    assert b"".join(lines[:1721] + lines[1725:]) == data["neutral"]
    assert data["fle-tag"].splitlines(keepends=True)[71:294] == lines[71:294]
    print("Full upstream diff: four chunk-limit lines. All three match at lines 72-294.")
    return data


def probe(data):
    import numpy as np
    module_path = HERE.parent / "native-sufficiency/native_oracle.py"
    def words(third):
        return struct.pack("<ff4H", 1, -17, 16, 16, third, 0)
    cases = [([1,1,0,-1], 1), ([1,2,0,-1], 1), ([1,1,0,-1], 0), ([1,1,0,-1], 2)]
    outputs = {}
    with TemporaryDirectory() as td, ExitStack() as compiled:
        for name in ("neutral", "paper"):
            spec = importlib.util.spec_from_file_location("oracle_" + name, module_path)
            oracle = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(oracle)
            # Bind this compiler instance to the independently verified full-file hash.
            oracle.SOURCE_SHA = FILES[name][2]
            path = Path(td) / (name + ".cpp")
            path.write_bytes(data[name])
            scorer = compiled.enter_context(oracle.compiled_oracle(source=path))
            rows = [scorer.score(np.array(z, dtype="<f4"), words(code), 2) for z, code in cases]
            outputs[name] = [struct.pack("<12d", *(r[k] for k in oracle.NAMES)) for r in rows]
            assert [r["same_top"] for r in rows] == [1,0,1,1]
            assert rows[0]["kld"] == rows[2]["kld"] and rows[0]["kld"] != rows[3]["kld"]
            print(name, scorer.metadata["dll_sha256"], [r["kld"].hex() for r in rows])
    assert outputs["neutral"] == outputs["paper"]
    print("All twelve native row outputs equal bit-for-bit on all four inputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="directory with neutral.cpp, paper.cpp, fle-tag.cpp")
    parser.add_argument("--probe", action="store_true", help="compile both upstream row scorers on the audit machine")
    args = parser.parse_args()
    files = sources(args.local)
    if args.probe:
        probe(files)

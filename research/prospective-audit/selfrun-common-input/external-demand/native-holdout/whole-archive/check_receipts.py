"""Independently check the public receipts and optional retained physical packet files."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct


HERE = Path(__file__).resolve().parent
OID = "ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641"
NATIVE_BYTES = 12664728820


def load(name):
    return json.loads((HERE / name).read_bytes())


def check_model(report, f, e, a):
    assert (report["full_bytes"], report["effective_bytes"], report["native_bytes"]) == (f, e, a)
    saving = f - e
    assert report["delta"] == saving and report["saved_fraction"] == saving / f
    for label, charge in (("compressed_conversion_threshold", f+e), ("raw_conversion_threshold", a+e)):
        k = report[label]
        assert (k-1)*saving <= charge < k*saving
    for k, line in report["at_K"].items():
        k = int(k)
        assert line == dict(compressed_conversion=k*f - (f+e+k*e),
                            raw_conversion=k*f - (a+e+k*e), both_fresh=(k+1)*f-(k+1)*e)


def check_packet_file(path, mode, archive, chunks, old_prefix):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        prefix = f.read(9)
        assert prefix == b"NKARCH1\0" + (b"L" if mode == "lossless" else b"E")
        native = f.read(204820)
        assert struct.unpack("<8siii", native[:20]) == (b"_logits_",512,248320,100)
        assert old_prefix is None or native == old_prefix
        checksum.update(prefix+native)
        for c in chunks:
            data = f.read(c[mode+"_bytes"])
            assert hashlib.sha256(data).hexdigest() == c[mode+"_packet_sha256"]
            pos = 0
            for _ in range(255):
                length, = struct.unpack_from("<I", data, pos)
                assert 9 <= length <= 496649
                pos += length+4
            assert pos == len(data)
            checksum.update(data)
        footer = f.read(72)
        assert footer == b"NKEND01\0"+bytes.fromhex(OID)+bytes.fromhex(archive["restored_sha256"])
        checksum.update(footer)
        last = f.read(32)
        assert last == checksum.digest() and not f.read(1)
        checksum.update(last)
        assert f.tell() == archive["archive_bytes"] and checksum.hexdigest() == archive["archive_sha256"]
    return native


def check(depot):
    result, zstd, pred, chunks = [load(name) for name in ("result.json","zstd.json","prediction.json","chunks.json")]
    assert OID == result["source_sha256"] == result["archives"]["lossless"]["restored_sha256"]
    assert NATIVE_BYTES == 204820+100*255*496648
    assert [c["chunk"] for c in chunks] == list(range(100))
    manifest = HERE/"rows.csv.gz"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == result["row_manifest_sha256"]
    old = {(r["chunk"], r["position"]): r for r in pred["row_predictions"]}
    unseen_f = unseen_e = seen = 0
    with gzip.open(manifest, "rt", encoding="ascii", newline="") as table:
        records = csv.DictReader(table)
        for c in chunks:
            sf = se = 0
            for pos in range(256,511):
                r = {k:int(x) for k,x in next(records).items()}
                assert (r["chunk"],r["position"]) == (c["chunk"], pos)
                assert r["lossless_ok"] == r["effective_ok_all_three_arithmetics"] == 1
                f,e = r["lossless_bytes"],r["effective_bytes"]
                sf += f
                se += e
                prior = old.get((c["chunk"], pos))
                assert r["previously_seen"] == int(prior is not None)
                if prior:
                    seen += 1
                    assert (f,e,r["target"],r["unfused_active"]) == (prior["f"],prior["e"],prior["target"],prior["active"])
                else:
                    unseen_f += f
                    unseen_e += e
            assert (sf,se,255) == (c["lossless_bytes"],c["effective_bytes"],c["rows"])
        assert next(records,None) is None and seen == len(old) == 16
    overhead = 9+204820+104
    full,effective = [overhead+sum(c[k+"_bytes"] for c in chunks) for k in ("lossless","effective")]
    check_model(result["all"],full,effective,NATIVE_BYTES)
    check_model(result["excluding_prior16"],overhead+unseen_f,overhead+unseen_e,NATIVE_BYTES-16*496648)
    best = []
    native_prefix = None
    for mode, physical in (("lossless",full),("effective",effective)):
        receipt = result["archives"][mode]
        assert receipt["archive_bytes"] == physical
        controls = zstd["options"][mode]["outputs"]
        assert set(controls) == {"native","planes"}
        assert all(c["inverse_sha256"] == receipt["restored_sha256"] for c in controls.values())
        best.append(1+min(physical,*(c["bytes"] for c in controls.values())))
        if depot is not None:
            native_prefix = check_packet_file(depot/(mode+".nka"),mode,receipt,chunks,native_prefix)
    check_model(zstd["best_by_class_accounting"], *best, NATIVE_BYTES)
    print(f"100 chunks, 25,500 ordered rows, {seen} prior row identities, four inverse digests and all charged costs verified.")
    if depot is not None:
        print("Physical files matched all 200 chunk digests, 51,000 packet boundaries, native prefixes and both archive SHA-256 hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depot", type=Path, help="directory containing the retained lossless.nka and effective.nka")
    check(parser.parse_args().depot)

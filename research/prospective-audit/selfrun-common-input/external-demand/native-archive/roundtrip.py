"""Validate both streamed transforms on a locally extracted public chunk."""
import json
from pathlib import Path
import tempfile
from time import perf_counter
from cli import two_cpus
from fixture import ROOT


def main():
    two_cpus()
    from archive import pack, restore
    work = ROOT.parent / "native-archive-validation"
    original = work / "chunk147.native"
    report = {}
    for mode in ("lossless","effective"):
        packet = work / (mode + ".nka")
        t = perf_counter()
        encoded = pack(original,packet,mode)
        encode_s = perf_counter()-t
        t = perf_counter()
        if mode == "lossless":
            with tempfile.TemporaryDirectory(dir=work) as d:
                decoded = restore(packet,Path(d)/"lossless.native")
        else:
            decoded = restore(packet,work/"restored.native")
        decode_s = perf_counter()-t
        assert encoded == decoded and decoded["archive_bytes"]==packet.stat().st_size
        if mode == "lossless":
            assert encoded["native_sha256"] == encoded["restored_sha256"]
        report[mode] = dict(**encoded,encode_wall_s=encode_s,restore_wall_s=decode_s)
        print(mode,report[mode],flush=True)
    (work/"roundtrip.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()

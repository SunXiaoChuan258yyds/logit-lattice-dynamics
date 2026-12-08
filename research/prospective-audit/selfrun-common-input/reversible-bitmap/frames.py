"""Paths and hashes of previously published model-output arrays and pure packets."""
import json
from pathlib import Path

from codec import ROOT, STUDY

RAW = ROOT.parent / "reversible-bitmap-raw"
WORK = ROOT.parent / "selfrun-common-input"
KEYS = ["lfm350", "smol360", "census-smol135", "census-qwen05", "gemma270", "pythia", "smol",
        "panel1-smol135", "panel1-qwen05", "panel2-smol135", "panel2-qwen05", "qa-lfm350", "qa-smol360"]


def read(path):
    return json.loads(path.read_bytes())


def source(key):
    if key.startswith("qa-"):
        folder=ROOT.parent/"publisher-qa"/key[3:]
        packets=RAW/key/"basis"
        seal=read(packets/"seal.json")
        return folder,packets,seal["teacher_sha256"],seal["docs"]
    if key in ("lfm350", "smol360"):
        path = STUDY / "heldout-layout"
        seal = read(path / (key+"-packets.json"))
        folder = WORK / "heldout-layout" / key
        return folder, folder/"packets", seal["teacher_array_sha256"], seal["files"]
    if key == "gemma270":
        seal = read(STUDY/"service-trial/records/seal.json")
        path = ROOT.parent/"selfrun-service-trial"
        return path/"captures", path/"packets", seal["teacher_sha256"], seal["files"]
    if key in ("smol", "pythia"):
        path = STUDY / "publisher-forecast"
        seal = read(path/"prediction.json")["documents"][key]
        folder = ROOT.parent/"publisher-forecast-raw"/key
        return (folder, folder/"packets", read(path/"teacher-capture.json")[key]["teacher"]["sha256"],
                {k:v["seal"] for k,v in seal.items()})
    panel, family = key.split("-")
    arc = read(STUDY/"census/mixed-record/bitmap"/(key+".json"))
    folder = WORK/family if panel == "census" else WORK/"natural"/panel/family
    return folder, WORK/"bitmap-control"/panel/family, arc["teacher_sha256"], arc["packets"]


def scopes(key):
    folder, _, _, _ = source(key)
    if key.startswith("qa-"):
        baseline=read(RAW/key/"basis/baseline.json")
        names=baseline["names"]
        menus={"/".join(names):names}
        def passes(bounds):
            return int(any(all(a==b or (bounds[a+"/"+b][1] if a<b else -bounds[b+"/"+a][0])<=.0001
                               for b in names) for a in names))
        return folder,baseline["candidates"],[(label,g["indices"],menus,g["bounds"]["pure"],
              passes(g["bounds"]["mixed"]),passes(g["bounds"]["strong"])) for label,g in baseline["groups"].items()]
    if key in ("lfm350", "smol360"):
        path = STUDY/"heldout-layout"
        item = read(path/(key+"-forecast.json"))
        header = read(path/"header-control/summary.json")["cells"]
        groups = []
        for name, scope in item["scopes"].items():
            menus = {m:m.split("/") for m in scope["decisions"]}
            base = scope["bounds"]["bitmap.avx2"]
            mix = sum(bool(v["eligible"]["bitmapmix.avx2"]) for v in scope["decisions"].values())
            strongest = header[key+"/"+name]["methods"]["bitmapmix.avx2"]["two_header"]
            groups.append((name,scope["rows"],menus,base,mix,strongest))
        return folder, item["candidates"], groups
    if key == "gemma270":
        item = read(STUDY/"service-trial/records/forecast.json")
        groups = []
        for name, records in item["panels"].items():
            pure = records["pure"]
            mix = sum(bool(v) for v in records["mixed"]["certificate"]["eligible"].values())
            groups.append((name,pure["indices"],item["menus"],pure["certificate"]["bounds"],mix,mix))
        return folder, item["candidates"], groups
    if key in ("pythia", "smol"):
        path = STUDY/"publisher-forecast"
        cap = read(path/"candidates-capture.json")[key]
        item = read(path/"decisions.json")["models"][key]
        groups = []
        for j,(name,methods) in enumerate(sorted(item["documents"].items())):
            mix = sum(bool(v) for v in methods["mixed"]["eligible"].values())
            groups.append((name,[2*j,2*j+1],item["menus"],methods["pure"]["bounds"],mix,mix))
        return folder, {a:v["sha256"] for a,v in cap.items()}, groups
    panel, family = key.split("-")
    item = read(STUDY/"census/mixed-record/bitmap"/(key+".json"))
    groups = []
    for name, methods in item["bounds"].items():
        rows = list(range(24)) if name=="all" else [2*(int(name[3:])-1),2*int(name[3:])-1]
        mix = sum(v["mixed"]["avx2"]<=.0001 for v in item["thresholds"][name].values())
        stronger=mix if mix==len(item["menus"]) else None
        if panel=="census":
            agg=read(STUDY/"census/native-header-control/summary.json")
            stronger=agg["groups"][panel+"/"+family]["methods"]["bitmap_avx2"]["new"]
        groups.append((name,rows,item["menus"],methods["pure"]["avx2"],mix,stronger))
    folder = WORK/"census"/family if panel=="census" else folder
    return folder, item["candidates"], groups

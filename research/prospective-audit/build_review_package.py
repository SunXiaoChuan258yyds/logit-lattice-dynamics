"""Build, replay, or reassemble the small research companion using the Python standard library."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile

BASE = "research/prospective-audit/"
STUDY = BASE + "selfrun-common-input/"
EXTERNAL = STUDY + "external-demand/"
NATIVE = EXTERNAL + "native-sufficiency/"
LIVE = NATIVE + "count-confidence/live/"
BUILDER = BASE + "build_review_package.py"
GUIDE = BASE + "REVIEW-PACKAGE.md"
PAPERS = ("paper/main.pdf", BASE + "中文报告.pdf")
ISSUES = "REVIEW_ISSUES.md"
HISTORY = "RESEARCH_HISTORY.md"
SKILL = "skills/ml-theory-paper/SKILL.md"
INDEX = "PACKAGE-INDEX.json"
CORE = "CORE-TABLES.md"
CORE_RUNNER = "verify_core_tables.py"
NATURAL = EXTERNAL + "natural-menu-audit/"
DATE = (1980, 1, 1, 0, 0, 0)
CHECKS = {
    NATIVE + "sample-workload/replay.py": "Qwen ordered categorical samples",
    NATIVE + "sample-workload/multinomial/replay.py": "Qwen compressed categorical counts",
    EXTERNAL + "flash-next/count-transfer/multinomial/replay.py": "Flash compressed categorical counts",
    NATIVE + "count-confidence/validate.py": "Stochastic rounding reader intervals",
    NATIVE + "count-confidence/categorical_validate.py": "Categorical reader intervals",
    LIVE + "verify.py": "Physical 383-row first message",
    LIVE + "catalogue/verify.py": "Six real quantizations, fifteen pairs and 57 nonsingleton menus",
    NATIVE + "random-writer/rate/catalogue_check.py": "Mathematical catalogue witness, 255 submenus and 225 parameter regimes",
    EXTERNAL + "block-holdout/verify_block.py": "Sixteen previously unvisited WikiText blocks",
    EXTERNAL + "block-holdout/count-control/verify.py": "Independent compressed categorical controls",
    EXTERNAL + "finite-menu-game/game.py": "Rational certificates for seven released quantizations",
    EXTERNAL + "finite-menu-game/matched-size/verify_matched.py": "Old passage at matched sample size",
    EXTERNAL + "joint-release/margins/check.py": "Natural top margins and pooled KL acceptance thresholds",
    EXTERNAL + "joint-release/real-menus/verify.py": "Exact acceptance codes on all seven released weights",
    EXTERNAL + "joint-release/se-sensitivity/check.py": "Public standard-error envelope and endpoints",
    EXTERNAL + "joint-release/public_thresholds.py": "Rounded public quality table and its unresolved comparison",
    EXTERNAL + "joint-release/check_family.py": "Native threshold separation and exact information",
    EXTERNAL + "joint-release/fixed_reference.py": "Physical known-comparator top-ID reconstruction",
    EXTERNAL + "finite-menu-game/cross_lower.py": "All 21 native hidden-identity separations",
    LIVE + "october/verify.py": "October candidate pair and two message instances",
}
NATURAL_CHECKS = {
    NATURAL+'replay.py': (46, 'Exhaustive native menu census for GUM and TinyLlama'),
    NATURAL+'gemma/verify_results.py': (46, 'All Gemma native cells, restricted catalogues and material witnesses'),
    NATURAL+'gum-replica/check_decisions.py': (47, 'Fresh GUM and locked SimpleWiki fixed-role transfer, including mixed decoders'),
    NATURAL+'pythia-choices/witness.py': (48, 'Pythia four-choice public record, all 28 pairs and 246 eligible menus'),
    NATURAL+'named-operator/verify.py': (49, 'FLE printed points and joint rounding, all nonempty submenus of both catalogues'),
}
CHECKS.update({path: label for path, (_,label) in NATURAL_CHECKS.items()})
ROOT_FILES = {CORE_RUNNER, "README.md", ISSUES, HISTORY, "LICENSE"}
EXACT = {STUDY + "census/records/" + n + "-informed.bin" for n in ("qwen05", "smol135")}
EXACT.update({NATURAL+'pythia-choices/losses.npz',NATURAL+'gum-replica/protocol.bundle'})
SCOPES = ("paper/", BASE, "skills/ml-theory-paper/", "figures/", "tables/")
SUFFIXES = {".py", ".md", ".tex", ".bib", ".bst", ".sty", ".cpp", ".yaml", ".json", ".csv",
            ".jsonl", ".gz", ".sha256", ".txt", ".pdf", ".png", ".rwc", ".mwc", ".qsa",
            ".qcert", ".catcert", ".exact", ".pyz", ".topid"}
REQUIRED = {SKILL, ISSUES, HISTORY, CORE_RUNNER, "paper/main.tex", BASE + "chinese.tex",
            BASE + "manuscript.tex", BASE + "研究摘要.md", NATIVE + "count-confidence/proof.tex",
            NATIVE + "random-writer/rate/catalogue.tex", STUDY + "REPORT.md", *PAPERS}
ISOLATED = [sys.executable, "-I", "-S", "-B", "-X", "utf8"]
LAUNCH = ("import runpy,sys;from pathlib import Path;s=Path(sys.argv[1]).resolve();"
          "sys.argv=[str(s)];sys.path.insert(0,str(s.parent));runpy.run_path(str(s),run_name='__main__')")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def member(name):
    path = PurePosixPath(name)
    require(name and str(path) == name and not path.is_absolute() and
            all(part not in (".", "..") and ":" not in part and "\\" not in part
                for part in path.parts), "Invalid member name: " + name)
    return name


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def commit(repo, rev):
    return git(repo, "rev-parse", "--verify", "--end-of-options", rev + "^{commit}").decode().strip()


def tree(repo, rev):
    files = {}
    for line in git(repo, "ls-tree", "-rlz", rev).split(b"\0"):
        if line:
            h, name = line.split(b"\t", 1)
            mode, kind, oid, size = h.split()
            if mode in (b"100644", b"100755") and kind == b"blob":
                files[name.decode()] = (oid.decode(), int(size))
    return files


def eligible(name):
    if name in (BUILDER, GUIDE) or "/prior-art/references/" in name and name.endswith(".pdf"):
        return False
    if name in ROOT_FILES | EXACT or name == "paper/latexmkrc" or name == "research/verification-cost/signature/refs.bib":
        return True
    if "/" not in name and name.startswith("refs") and name.endswith(".bib"):
        return True
    if name.startswith("docs/") and name.endswith(".md"):
        return True
    return name.startswith(SCOPES) and PurePosixPath(name).suffix.lower() in SUFFIXES


def selection(repo, assessed, delivery, reviews):
    a, d = commit(repo, assessed), commit(repo, delivery)
    git(repo, "merge-base", "--is-ancestor", a, d)
    src = tree(repo, a)
    dest = src if a == d else tree(repo, d)
    files = {k: (v, a) for k, v in src.items() if eligible(k)}
    for n in (BUILDER, GUIDE, *reviews):
        require(n in dest, "Missing delivery Git blob: " + n)
        files[member(n)] = (dest[n], d)
    require(len({p.casefold() for p in files}) == len(files), "Case-insensitive path collision")
    if reviews:
        require(len(reviews) == 2 and len(set(reviews)) == 2, "Two distinct original review paths required")
        require(len({dest[n][0] for n in reviews}) == 2, "The two reviews have identical bytes")
        for n in reviews:
            require(PurePosixPath(n).suffix.lower() in {".md",".txt",".pdf"},
                    "Unsupported original review format: " + n)
            require(n not in (BUILDER, GUIDE, *PAPERS, ISSUES, HISTORY), "Invalid original-review path")
    return a, d, files


def canonical(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()


def digest(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def extract_blobs(repo, files, folder):
    meta = {}
    with subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            for name, ((oid, size), source) in sorted(files.items()):
                proc.stdin.write((oid+"\n").encode())
                proc.stdin.flush()
                header = proc.stdout.readline().split()
                require(header == [oid.encode(), b"blob", str(size).encode()], "Git header: " + name)
                data = proc.stdout.read(size)
                require(len(data) == size and proc.stdout.read(1) == b"\n", "Truncated Git blob: " + name)
                target = folder / member(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                meta[name] = {**digest(data), "revision": source, "git_blob": oid}
        finally:
            proc.stdin.close()
        require(proc.wait() == 0, "Git reader failed")
    return meta


def compute(folder, quick=False):
    p = subprocess.run([*ISOLATED, CORE_RUNNER, "--tables", *(["--available"] if quick else [])],
                       cwd=folder, capture_output=True)
    require(p.returncode == 0, p.stderr.decode("utf8", "replace")[-3000:])
    rec = json.loads(p.stderr)
    require(rec["utf8_lf_sha256"] == sha256(p.stdout).hexdigest() and
            rec["utf8_lf_bytes"] == len(p.stdout), "Core table receipt disagrees with emitted bytes")
    if not quick:
        require(rec["planned_tables"] == rec["replayed_tables"] and rec["planned_tables"] >= 32 and not rec["pending_inputs"],
                "Core table set is incomplete")
    outputs = {}
    for path, label in CHECKS.items():
        if path in NATURAL_CHECKS:
            version = NATURAL_CHECKS[path][0]
            if rec['planned_tables'] < version or (quick and f'table_{version}' in rec['pending_inputs']):
                continue
        if quick and (not (folder/path).is_file() or path == LIVE+"october/verify.py" and
                      not (folder/(LIVE+"october/reveal.json")).is_file()):
            continue
        run = subprocess.run([*ISOLATED, "-c", LAUNCH, path], cwd=folder, capture_output=True)
        require(run.returncode == 0, path + "\n" + run.stderr.decode("utf8", "replace")[-2400:])
        outputs[path] = {"description": label, "stdout": run.stdout.decode("utf8").splitlines()}
    return p.stdout, rec, outputs


def index_text(manifest):
    rev, end = manifest["assessed_revision"], manifest["delivery_revision"]
    ra, rb = manifest["original_reviews"]
    n = manifest["core_receipt"]["replayed_tables"]
    catalogue = (f"- [Gemma seven-file witness]({NATURAL}gemma/README.md), "
                 f"[GUM and its SimpleWiki holdout]({NATURAL}gum-replica/README.md), and "
                 f"[Pythia four-choice and known-reference records]({NATURAL}pythia-choices/README.md)\n"
                 if manifest['core_receipt']['planned_tables'] >= 48 else '')
    if manifest['core_receipt']['planned_tables'] >= 49:
        catalogue += f"- [Public FLE known-reference menus and joint rounding]({NATURAL}named-operator/PROTOCOL.md)\n"
    return f"""# Research companion / 阅读入口

[English paper]({PAPERS[0]}) · [中文报告]({PAPERS[1]}) · [一页研究摘要]({BASE}研究摘要.md) · [{n} reproduced tables]({CORE})

The assessed manuscript and its research files come from `{rev}`. The two verbatim reviews
and the packaging tools come from delivery commit `{end}`. Each original path, revision,
Git blob and SHA-256 is recorded in [{INDEX}]({INDEX}).

- [Original review A]({ra}) and [original review B]({rb})
- [Reviewer questions and responses]({ISSUES}), [earlier assessments]({BASE}reviews/) and [research history]({HISTORY})
- [English source](paper/main.tex), [proof of the reader interval]({NATIVE}count-confidence/proof.tex), [catalogue proof]({NATIVE}random-writer/rate/catalogue.tex)
- [Results, including failed forecasts]({STUDY}REPORT.md), [predeclared holdout and misses]({EXTERNAL}native-holdout/RESULTS.md), [original timing and paired crossover]({EXTERNAL}cross-evaluator/ephemeral/crossover/README.md)
- [Sixteen-block local outcomes]({EXTERNAL}block-holdout/RESULTS.md), [same-byte categorical control]({EXTERNAL}block-holdout/count-control/DESIGN.md) and [two optimized services]({EXTERNAL}block-holdout/speed/RESULTS.md)
- [Finite-menu proofs]({EXTERNAL}finite-menu-game/cycles.tex), [randomized decisions]({EXTERNAL}finite-menu-game/mixed.tex) and [held-out cross-teacher scores]({EXTERNAL}finite-menu-game/transfer.json)
- [Physical six-file catalogue]({LIVE}catalogue/README.md) and [finite mathematical witness]({NATIVE}random-writer/rate/catalogue_check.py)
{catalogue}- [Research skill]({SKILL}), [source information]({EXTERNAL}README.md) and [repository licence](LICENSE)

After extraction, run `python {BUILDER} verify` to verify all indexed bytes and independently
rerun the tables and supplementary checks. The checks have separate entries for mathematical
witnesses and measurements on real model outputs. To recreate the ZIP after extraction use
`python {BUILDER} repack --out ../review-package.zip`. [Git export commands and scope]({GUIDE}).
The numerical replay uses the compact receipts and archived messages. The original large model
weights and complete teacher archives can be obtained separately under the terms of their sources.
""".encode()


def verify_members(folder, index):
    for name, expected in index["files"].items():
        data = (folder/member(name)).read_bytes()
        actual = digest(data)
        require(all(actual[k] == expected[k] for k in ("bytes","sha256")), "Changed member: " + name)


def verify(folder, rerun=True):
    index = json.loads((folder/INDEX).read_bytes())
    verify_members(folder, index)
    require((folder/"INDEX.md").read_bytes() == index_text(index), "Navigation differs from receipt")
    if rerun:
        body, core, checks = compute(folder)
        require(body == (folder/CORE).read_bytes() and core == index["core_receipt"] and
                checks == index["supplementary"], "Replayed tables or supplementary checks differ")
    return index


def write_zip(folder, out, names):
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists(), "Output exists, choose a new path: " + str(out))
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="review-zip-") as tmp:
        archive = Path(tmp)/"candidate.zip"
        with zipfile.ZipFile(archive,"x") as z:
            for name in sorted(names):
                info = zipfile.ZipInfo(member(name), DATE)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, (folder/name).read_bytes(), zipfile.ZIP_DEFLATED, 6)
        check = Path(tmp)/"fresh"
        check.mkdir()
        with zipfile.ZipFile(archive) as z:
            require(z.namelist() == sorted(names) and z.testzip() is None, "ZIP membership/CRC")
            z.extractall(check)
        verify(check, rerun=True)
        os.link(archive, out)
    return digest(out.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for cmd in ("plan","build"):
        x = sub.add_parser(cmd)
        x.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
        x.add_argument("--assessed",required=True)
        x.add_argument("--delivery",required=True)
        x.add_argument("--review",action="append",default=[],help="verbatim original review path in the delivery commit")
        if cmd=="plan":
            x.add_argument("--check-available",action="store_true",help="run available checks temporarily, without a ZIP")
        else:
            x.add_argument("--out",type=Path)
    for cmd in ("verify","repack"):
        x=sub.add_parser(cmd)
        x.add_argument("--folder",type=Path,default=Path(__file__).resolve().parents[2])
        if cmd=="repack":
            x.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.action in ("verify","repack"):
        index=verify(args.folder)
        if args.action=="repack":
            result=write_zip(args.folder,args.out,set(index["files"])|{INDEX})
            print(json.dumps(result,sort_keys=True))
        else:
            print(f"Verified {len(index['files'])} files, {index['core_receipt']['replayed_tables']} core tables, "
                  f"{len(index['supplementary'])} supplementary replays.")
        return
    if args.action=="build":
        require(len(args.review)==2,"Supply both peer-review originals with --review")
    a,d,files=selection(args.repo,args.assessed,args.delivery,args.review)
    report={"assessed_revision":a,"delivery_revision":d,"original_reviews":args.review,
            "git_files":len(files),"git_bytes":sum(x[0][1] for x in files.values())}
    missing = sorted(REQUIRED-files.keys())
    if args.action == "build":
        require(not missing, "Missing assessed files: " + repr(missing))
    else:
        report["pending_assessed_files"] = missing
    if args.action=="plan" and not args.check_available:
        print(canonical(report).decode())
        return
    with tempfile.TemporaryDirectory(prefix="research-review-") as temp:
        stage=Path(temp)
        metadata=extract_blobs(args.repo,files,stage)
        require((stage/BUILDER).read_bytes().replace(b"\r\n", b"\n") ==
                Path(__file__).read_bytes().replace(b"\r\n", b"\n"),
                "Run the builder version in the delivery commit")
        body,core,checks=compute(stage,quick=args.action=="plan")
        report.update(core_receipt=core,supplementary=checks)
        if args.action=="plan":
            applicable = {path for path in CHECKS
                          if path not in NATURAL_CHECKS or NATURAL_CHECKS[path][0] <= core['planned_tables']}
            report["supplement_pending"] = sorted(applicable-checks.keys())
            print(canonical(report).decode())
            return
        require(all((stage/k).read_bytes().startswith(b"%PDF-") for k in PAPERS), "Assessed PDFs are invalid")
        for name,value in ((CORE,body),("INDEX.md",index_text(report))):
            (stage/name).write_bytes(value)
            metadata[name]={**digest(value),"generated":True}
        report.update(schema=1,files=metadata)
        (stage/INDEX).write_bytes(canonical(report))
        out=args.out or args.repo/BASE/"review-package.zip"
        require(out.resolve()!=(args.repo/"review-package.zip").resolve(),"Historical root ZIP is reserved")
        result=write_zip(stage,out,set(metadata)|{INDEX})
        print(canonical({"out":str(out),**result}).decode())


if __name__=="__main__":
    main()


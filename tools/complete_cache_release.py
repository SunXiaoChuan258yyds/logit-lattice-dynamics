"""Prepare, finish or verify the offline release. Verification uses only Python's standard library."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BASE_SHA = "7614333785aedb50d310009ef8cd06f1daec18694af0ed628bbea98d70193b17"
CATALOG = "SHA256SUMS"
STAGE = "CACHE-SHA256.txt"
ADVICE = "ADVICE-SHA256.txt"
CHUNK = 4 * 1024**2
MODELS = ("distilgpt2", "opt-125m", "pythia-1b")
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
NEWS_REV = "eb185aade064a813bc0b7f42de02595523103ca4"


def records():
    wiki = "https://huggingface.co/datasets/Salesforce/wikitext/"
    news = "https://huggingface.co/datasets/fancyzhx/ag_news/"
    return [
        dict(path="corpora/wikitext-103-raw-v1/test-00000-of-00001.parquet", included=True,
             sha256="5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
             revision=WIKI_REV, title="WikiText-103 raw test split", attribution="Wikipedia contributors; WikiText by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher",
             source=wiki+"resolve/"+WIKI_REV+"/wikitext-103-raw-v1/test-00000-of-00001.parquet",
             notice=wiki+"blob/"+WIKI_REV+"/README.md", terms="Unmodified original. Distributed under CC BY-SA 3.0; publisher also lists GFDL.",
             license="https://creativecommons.org/licenses/by-sa/3.0/"),
        dict(path="corpora/pg1404.txt", included=True, revision="eBook 1404, supplied text dated 2024-10-29",
             sha256="0b92fadc9d7afd767eefd27805a20e44417ff26d1fb2f964229f39dcc7b2a65d",
             title="The Federalist Papers", attribution="Alexander Hamilton, John Jay and James Madison. Project Gutenberg eBook 1404.",
             source="https://www.gutenberg.org/cache/epub/1404/pg1404.txt", notice="https://www.gutenberg.org/ebooks/1404",
             terms="Unmodified UTF-8 original, including Project Gutenberg notices. Publisher lists public domain in the USA.",
             license="https://www.gutenberg.org/policy/license.html"),
        dict(path="corpora/ag-news/test-00000-of-00001.parquet", included=False, revision=NEWS_REV,
             sha256="71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
             title="AG News test split", attribution="AG News; fancyzhx/ag_news",
             source=news+"resolve/"+NEWS_REV+"/data/test-00000-of-00001.parquet",
             notice=news+"blob/"+NEWS_REV+"/README.md", terms="Publisher lists an unknown license. Fetch from the pinned source under the applicable terms.")]


def digest(stream):
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        result.update(block)
    return result.hexdigest()


def file_digest(path):
    with path.open("rb") as source:
        return digest(source)


def unpack_list(data):
    result = {}
    for line in data.decode().splitlines():
        value, name = line.split("  ", 1)
        if not re.fullmatch("[a-f0-9]{64}", value) or name in result:
            raise ValueError("Invalid hash record: " + name)
        result[name] = value
    return result


def pack_list(hashes):
    return "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())).encode()


def dump(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode()


def check_members(z, hashes, catalog):
    names = z.namelist()
    if len(names) != len(set(names)) or set(names) != set(hashes) | {catalog} or catalog in hashes:
        raise ValueError("Duplicate or unlisted entries in " + catalog)


def verify_content(z, catalog):
    hashes = unpack_list(z.read(catalog))
    check_members(z, hashes, catalog)
    for name, expected in hashes.items():
        with z.open(name) as source:
            if digest(source) != expected:
                raise ValueError("SHA-256 mismatch: " + name)
    return hashes


@contextmanager
def append_archive(path, check=None):
    """Preserve the small original ZIP directory until the append has closed successfully."""
    with zipfile.ZipFile(path) as previous:
        start = previous.start_dir
    journal = path.with_name(path.name + ".append-journal")
    with path.open("rb") as stream, journal.open("xb") as backup:
        stream.seek(start)
        backup.write(start.to_bytes(8, "little"))
        shutil.copyfileobj(stream, backup)
    try:
        with zipfile.ZipFile(path, "a", allowZip64=True) as z:
            yield z
        if check is not None:
            check(path)
    except BaseException:
        restore_directory(path)
        raise
    journal.unlink()


def restore_directory(path):
    journal = path.with_name(path.name + ".append-journal")
    with journal.open("rb") as src, path.open("r+b") as out:
        offset = int.from_bytes(src.read(8), "little")
        out.seek(offset)
        shutil.copyfileobj(src, out)
        out.truncate()
    with zipfile.ZipFile(path) as restored:
        restored.infolist()
    journal.unlink()


def add_data(z, hashes, name, data):
    if name in z.NameToInfo:
        raise ValueError("Duplicate member: " + name)
    z.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
    hashes[name] = hashlib.sha256(data).hexdigest()


def add_path(z, hashes, name, path, compress=False):
    if name in z.NameToInfo:
        raise ValueError("Duplicate member: " + name)
    hashes[name] = file_digest(path)
    z.write(path, name, compress_type=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED,
            compresslevel=3 if compress else None)


def prepare(args):
    if file_digest(args.archive) != BASE_SHA:
        raise ValueError("Expected a disposable copy of the identified research-inputs ZIP")
    inputs = records()
    files = {"papers.zip": ROOT/"build/handoff/papers.zip", "numerical-cache.zip": ROOT/"build/handoff/numerical-cache.zip"}
    for name in MODELS:
        for filename in (f"storage-{name}.npz", f"joint-{name}.npz", f"phase-{name}.bin"):
            files["strong-cache/"+filename] = ROOT/"build/strong-cache"/filename
    for entry, path in zip(inputs[:2], (args.wikitext, args.federalist)):
        if file_digest(path) != entry["sha256"]:
            raise ValueError("Source differs from protocol: " + entry["path"])
        files[entry["path"]] = path
    if any(not path.is_file() for path in files.values()):
        raise FileNotFoundError("Missing release input")
    with append_archive(args.archive) as z:
        base = unpack_list(z.read("MANIFEST.sha256"))
        check_members(z, base, "MANIFEST.sha256")
        hashes = {}
        for name, path in files.items():
            add_path(z, hashes, name, path, compress=name.startswith("strong-cache/"))
        add_data(z, hashes, "STRONG-INPUTS.json", dump(inputs))
        z.writestr(STAGE, pack_list(hashes))


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], cwd=ROOT)


def advice_receipts(read):
    hashes = {}
    for model in MODELS:
        clean = json.loads(read(f"results/advice/{model}-inference.json"))
        packed = json.loads(read(f"results/advice/{model}-payload.json"))
        hashes[f"strong-cache/advice-{model}.npz"] = clean["archive_sha256"]
        hashes[f"strong-cache/advice-packets-{model}.bin"] = packed["sha256"]
    return hashes


def guide(sha):
    return f"""# 论文与实验离线包

直接打开 `paper.pdf` 阅读英文论文，中文概要见 `中文摘要.pdf`。将中文概要与同目录的 `main.pdf` 一起解出，可从摘要直接跳转英文论文。`main.pdf` 和 `paper.pdf` 内容相同。当前提交为 `{sha}`。论文源码、全部原始记录、预注册协议及审稿回复在 `project/`。参考文献见 `papers.zip`、`references/`、项目内的书目文件与索引。

| 阅读内容 | 文档 |
|---|---|
| 主要结果、各项实验的适用条件与预测得失 | [缓存实验结果](project/docs/CACHE_RESULTS.md) |
| 独立核查的证据、方法与裁定 | [独立审查记录](project/docs/INDEPENDENT_CACHE_REVIEW.md) |
| 审稿意见与处理情况 | [审稿报告](project/docs/STRONG_REFEREE.md) |
| 新增实验的独立复核与最终结论 | [最终增量审稿](project/docs/FINAL_CACHE_REVIEW.md) |

## 核验下载

解出包根的 `verify_all.py`，在其所在目录运行 `python verify_all.py verify 完整包.zip`。Python 标准库会逐项读取压缩包，核验 CRC、SHA-256 和两份内层 ZIP 的清单。根目录 `SHA256SUMS` 覆盖除自身外的全部成员。交付方另行提供完整 ZIP 的 SHA-256，用于核对下载。

## 重建论文结果

解出 `project/`，进入其中执行 `python reproduce.py`。此步骤使用 CPU，从随附的观测记录重建，输出在 `reproduced/`。需具备 Python、NumPy 和 Matplotlib。对 Windows x64 的 CPython 3.12，解出根目录的 `wheels/`，可在独立环境运行 `python -m pip install --no-index --find-links ../wheels numpy==2.5.3 matplotlib==3.11.2`。全部成员可在断网环境下校验。

需检查提交历史或运行要求 Git 协议锁的原始实验时，解出 `history.bundle`，执行 `git clone history.bundle research`。所获当前分支和提交列于 `RELEASE.json`。压缩包中的 `project/` 与该提交逐文件对应。根目录的两份论文 PDF 与项目中的版本相同。

## 缓存及第三方输入

把 `strong-cache/` 内十五个文件放到项目的 `build/strong-cache/`。各模型的原始 FP32 行保存在 `storage-*.npz`，联合面板在 `joint-*.npz`，四位读回载荷在 `phase-*.bin`。《联邦党人文集》上的新增探针使用 `advice-*.npz` 的 FP32 子集和 `advice-packets-*.bin` 的物理码包。六项文件的校验值见 `ADVICE-SHA256.txt`。缓存校验与重算命令见 `project/results/storage/README.md`、`project/results/joint/README.md` 及 `project/results/phase-read/README.md`。早期测量另存于 `numerical-cache.zip`。

权重、八个历史检查点、语料、离线 wheel、第三方声明分别位于根目录的 `models/`、`trajectory/`、`corpora/`、`wheels/`、`notices/`。原始固定输入的来源与哈希见 `RESEARCH_INPUTS.json`。新增语料的确切版本、署名、许可与复取链接见 `STRONG-INPUTS.json`。WikiText 与《联邦党人文集》按原始字节随附，AG News 原文由使用者从固定来源获取。原始输入的旧版移交说明在 `使用说明.md`，本版目录以本文件为准。

CPU 重建与缓存核验可以离线进行。从零重新推理还需取得 `RESEARCH_INPUTS.json` 中标记为外部的 OPT-125m、部分旧语料及 CUDA wheel，并按相关面板准备 AG News 和 PyArrow。完整输入位置及每项实验所需的环境、显存、协议锁和命令见 `project/docs/HANDOFF.md` 及各实验的 README。不同第三方材料适用各自的条款。
""".encode()


def finish(args):
    sha = git("rev-parse", "--verify", "--end-of-options", args.rev+"^{commit}").decode().strip()
    ref = git("symbolic-ref", "HEAD").decode().strip()
    if git("rev-parse", ref).decode().strip() != sha:
        raise ValueError("Release commit must be the tip of the current branch")
    final = args.archive.with_name("logit-rounding-complete-" + sha[:12] + ".zip")
    sidecar = final.with_suffix(".zip.sha256")
    for output in (final, sidecar):
        if output.exists():
            raise FileExistsError(output)
    reference_files = sorted(p for p in args.references.rglob("*") if p.is_file())
    if not reference_files:
        raise ValueError("Missing literature update")
    advice_hashes = advice_receipts(lambda name: git("show", sha+":"+name))
    if args.advice_sums and unpack_list(args.advice_sums.read_bytes()) != advice_hashes:
        raise ValueError("Federalist digests differ from the release commit")
    with tempfile.TemporaryDirectory(prefix="complete-release-") as td:
        temp = Path(td)
        archive, hist = temp/"tree.zip", temp/"history.bundle"
        git("archive", "--format=zip", "-o", archive, sha)
        git("bundle", "create", hist, "HEAD", ref)
        if set(git("bundle", "list-heads", hist).decode().splitlines()) != {sha+" HEAD", sha+" "+ref}:
            raise ValueError("History default branch or commit changed during build")
        # Compare every exported member with its Git blob, including binary PDFs and review evidence.
        files = {}
        for line in git("ls-tree", "-rz", sha).split(b"\0"):
            if line:
                meta, name = line.split(b"\t", 1)
                mode, kind, oid = meta.decode().split()
                if kind != "blob" or mode not in ("100644", "100755"):
                    raise ValueError(f"Unsupported Git tree entry: {name!r}")
                files[name.decode()] = oid
        with append_archive(args.archive, verify) as z, zipfile.ZipFile(archive) as src:
            hashes = {}
            for catalog in ("MANIFEST.sha256", STAGE):
                data = z.read(catalog)
                hashes.update(unpack_list(data))
                hashes[catalog] = hashlib.sha256(data).hexdigest()
            if set(hashes) != set(z.namelist()) or len(z.namelist()) != len(hashes):
                raise ValueError("Incomplete staging manifests")
            for name, expected in sorted(advice_hashes.items()):
                add_path(z, hashes, name, ROOT/"build"/name, compress=True)
                if hashes[name] != expected:
                    raise ValueError("Federalist probe differs from the independent receipt: "+name)
            add_data(z, hashes, ADVICE, pack_list(advice_hashes))
            if set(files) != {i.filename for i in src.infolist() if not i.is_dir()}:
                raise ValueError("git archive member set differs from the tree")
            for name, oid in files.items():
                data = src.read(name)
                if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != oid:
                    raise ValueError("Git blob mismatch: "+name)
                add_data(z, hashes, "project/"+name, data)
            for dest, orig in (("paper.pdf","paper/main.pdf"), ("main.pdf","paper/main.pdf"), ("中文摘要.pdf","paper/decision-zh.pdf"),
                               ("verify_all.py","tools/complete_cache_release.py")):
                add_data(z, hashes, dest, src.read(orig))
            for path in reference_files:
                add_path(z, hashes, "references/"+path.relative_to(args.references).as_posix(), path)
            # The new bibliography links its historical index by this relative filename.
            with z.open("papers.zip") as stream, zipfile.ZipFile(stream) as papers:
                historical_index = papers.read("参考文献索引.md")
            add_data(z, hashes, "references/参考文献索引.md", historical_index)
            add_path(z, hashes, "history.bundle", hist)
            meta = dict(commit=sha, default_ref=ref, tracked_files=len(files),
                        commits=int(git("rev-list","--count",sha)), original_inputs_zip_sha256=BASE_SHA)
            add_data(z, hashes, "RELEASE.json", dump(meta))
            add_data(z, hashes, "先读我.md", guide(sha))
            z.writestr(CATALOG, pack_list(hashes))
    args.archive.rename(final)
    full_sha = file_digest(final)
    with sidecar.open("x", encoding="utf-8", newline="\n") as out:
        out.write(f"{full_sha}  {final.name}\n")
    print(final, full_sha, flush=True)


def verify_cache_hashes(z, hashes):
    evidence = json.loads(z.read("project/results/phase-read/summary.json"))["verification"]
    for name, expected in advice_receipts(lambda p: z.read("project/"+p)).items():
        if hashes[name] != expected:
            raise ValueError("Federalist probe differs from its published receipt: "+name)
    for model in MODELS:
        for name, key in ((f"phase-{model}.bin", "packed_payload_sha256"), (f"joint-{model}.npz", "clean_cache_sha256")):
            if hashes["strong-cache/"+name] != evidence[model][key]:
                raise ValueError("Cache differs from the published readback receipt: "+name)
        run = json.loads(z.read(f"project/results/storage/{model}-run.json"))
        for prefix, key in (("storage", "clean_scores_sha256"), ("joint", "joint_scores_sha256")):
            name = f"strong-cache/{prefix}-{model}.npz"
            with z.open(name) as stream, zipfile.ZipFile(stream) as arrays, arrays.open("scores.npy") as scores:
                # NPY has a magic, 2-byte version, and a length-prefixed header before its array bytes.
                if scores.read(8) != b"\x93NUMPY\x01\x00":
                    raise ValueError("Unexpected NPY version: "+name)
                scores.read(int.from_bytes(scores.read(2), "little"))
                if digest(scores) != run[key]:
                    raise ValueError("FP32 array differs from the inference receipt: "+name)


def verify(path):
    with zipfile.ZipFile(path) as z:
        hashes = verify_content(z, CATALOG)
        for name, catalog in (("papers.zip", "MANIFEST.sha256"), ("numerical-cache.zip", "SHA256SUMS")):
            with z.open(name) as raw, zipfile.ZipFile(raw) as nested:
                verify_content(nested, catalog)
        for name in ("MANIFEST.sha256", STAGE, ADVICE):
            for entry, value in unpack_list(z.read(name)).items():
                if hashes.get(entry) != value:
                    raise ValueError("Submanifest differs for " + entry)
        meta = json.loads(z.read("RELEASE.json"))
        if len([k for k in hashes if k.startswith("project/")]) != meta["tracked_files"]:
            raise ValueError("Project coverage differs")
        for a, b in (("paper.pdf", "project/paper/main.pdf"), ("main.pdf", "project/paper/main.pdf"),
                     ("中文摘要.pdf", "project/paper/decision-zh.pdf"),
                     ("verify_all.py", "project/tools/complete_cache_release.py")):
            if hashes[a] != hashes[b]:
                raise ValueError("Release copy differs from project: "+a)
        verify_cache_hashes(z, hashes)
        print(f"Verified {len(hashes)} member hashes, all ZIP CRCs, both nested manifests, nine original cache receipts and six Federalist probe digests; commit {meta['commit']}.",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "finish", "verify", "recover"):
        action = actions.add_parser(name)
        action.add_argument("archive", type=Path)
        if name == "prepare":
            action.add_argument("--wikitext", required=True, type=Path)
            action.add_argument("--federalist", required=True, type=Path)
        if name == "finish":
            action.add_argument("--rev", required=True)
            action.add_argument("--references", type=Path, required=True)
            action.add_argument("--advice-sums", type=Path, help="Optional second receipt for the Federalist caches")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "finish":
        finish(args)
    elif args.action == "recover":
        restore_directory(args.archive)
    else:
        verify(args.archive)


if __name__ == "__main__":
    main()

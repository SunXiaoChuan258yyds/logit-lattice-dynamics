"""Assemble the project, third-party inputs, papers, and saved numerical arrays into one ZIP64."""
import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

from verify_all import verify

CHUNK = 8 * 1024 * 1024


def reading_guide(branch, commit):
    text = f"""# 论文总包

英文论文见同目录的 paper.pdf，中文结论见 中文摘要.pdf。本版已经公开推送并由本地独立复审给出 Theory 投稿建议。审稿记录、正式投稿、会议录用各有各自的证据，本包附本地复审记录。

| 内容 | 文件 |
|---|---|
| 论文源码、正文、证明、反例、实验代码、预注册、预测、原始数值、评审意见与研究技能 | 项目与历史.zip |
| 离线恢复每个预测锁和提交的 Git bundle | 项目与历史.zip 内的 history.bundle |
| 可按原许可传递的权重、语料和 Python 依赖 | 研究输入.zip |
| 论文参考文献、许可和可分发的原文 | 参考文献.zip |
| 已保存的完整 logits 等数值缓存、哈希和使用方式 | 数值缓存.zip |
| 全部实验输入的来源、精确版本、SHA-256 和取得方式 | 项目与历史.zip 内的 project/docs/HANDOFF.md、project/docs/RESEARCH_INPUTS.json |
| 全包完整性检查 | CONTENTS.json 和 verify_all.py |

只阅读论文可直接打开两个 PDF。只复算论文结果可仅解开项目包，从 project/ 运行 python reproduce.py；不需要 GPU 或模型权重。安装 Python 依赖或从原始语料开始重跑的步骤见移交指南。研究输入包含有要求限研究或非商业使用的第三方材料，原始许可随包。11 项输入通过原渠道取得，包括部分语料、OPT 相关文件和 CUDA 安装包。原实验机器另已保留这些文件，移交指南有断网恢复办法。

从同目录取出 verify_all.py 后，执行 python verify_all.py 总包文件名.zip 可重新验证所有成员的大小、CRC 及 SHA-256。独立公开分支为 {branch}，完整提交为 {commit}。各个附件也分别附有校验清单。
"""
    return text.encode("utf8")


def append_file(archive, name, path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source, archive.open(name, "w", force_zip64=True) as dest:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
            dest.write(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def build(project, inputs, papers, cache, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    if out.exists() or partial.exists():
        raise FileExistsError(f"Choose an unused archive path: {out}")

    with zipfile.ZipFile(project) as archive:
        metadata = json.loads(archive.read("RELEASE.json"))
        paper = archive.read("project/paper/main.pdf")
        brief = archive.read("project/paper/decision-zh.pdf")
    commit = metadata["commit"]
    branch = metadata["default_ref"].removeprefix("refs/heads/")
    receipt = {"commit": commit, "branch": branch, "files": {}}
    attachments = {
        "项目与历史.zip": project, "研究输入.zip": inputs,
        "参考文献.zip": papers, "数值缓存.zip": cache,
    }
    direct = {
        "paper.pdf": paper, "中文摘要.pdf": brief, "先读我.md": reading_guide(branch, commit),
        "verify_all.py": Path(__file__).with_name("verify_all.py").read_bytes(),
    }

    with zipfile.ZipFile(partial, "x", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, path in attachments.items():
            receipt["files"][name] = append_file(archive, name, path)
        for name, data in direct.items():
            archive.writestr(name, data)
            receipt["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        archive.writestr("CONTENTS.json", json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    verify(partial)
    os.rename(partial, out)
    digest = hashlib.sha256()
    with out.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    out.with_name(out.name + ".sha256").write_bytes(f"{digest.hexdigest()}  {out.name}\n".encode("utf8"))
    print(out, out.stat().st_size, digest.hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("project", "inputs", "papers", "cache", "out"):
        parser.add_argument("--" + argument, required=True, type=Path)
    args = parser.parse_args()
    build(args.project, args.inputs, args.papers, args.cache, args.out)

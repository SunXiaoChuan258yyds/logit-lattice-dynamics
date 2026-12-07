"""Build the ordinary-size reader ZIP from an exact Git revision."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

ROOT=Path(__file__).resolve().parents[3]
S="research/prospective-audit"
MANUSCRIPT="ed63bafe954c429e98c6fd76b79d31f06a6ecf28"
PAPER="cc9df00ccc01d4b79b42b88e8744b530abb36281bea7ef98097ea3cb6d054f23"
def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)
def sha(x):
    return hashlib.sha256(x).hexdigest()
def data_at(commit,name):
    return git("show",f"{commit}:{name}")
def write(pack,name,data):
    item=ZipInfo(name,date_time=(2026,12,7,0,0,0))
    item.compress_type=ZIP_STORED if name.endswith((".pdf",".zip")) else ZIP_DEFLATED
    item.external_attr=0o100644<<16
    pack.writestr(item,data)

def main(commit,output,preflight):
    commit=git("rev-parse",commit+"^{commit}").decode().strip()
    subprocess.run(["git","merge-base","--is-ancestor",MANUSCRIPT,commit],cwd=ROOT,check=True)
    paths=["paper/main.pdf",f"{S}/中文报告.pdf",f"{S}/README.md",f"{S}/版本复盘.md",
           f"{S}/reachability-followup",f"{S}/reachability-holdout",f"{S}/forward-window",
           f"{S}/head-conditioned/data",f"{S}/head-conditioned/candidate-rows.json",
           f"{S}/head-conditioned/teacher-packets.json","skills/ml-theory-paper"]
    if not preflight:
        paths.extend(f"{S}/reviews/cc9df-{kind}.md" for kind in ("paired","fresh"))
    raw_names=git("ls-tree","-r","-z","--name-only",commit,"--",*paths).decode().split("\0")
    names=sorted(n for n in raw_names if n)
    if not preflight:
        assert all(f"{S}/reviews/cc9df-{kind}.md" in names for kind in ("paired","fresh"))
    table={}
    with ZipFile(output,"w") as pack:
        def put(name,data):
            write(pack,name,data)
            table[name]=sha(data)
        # One Git process streams the selected blobs even on a busy, low-free-space drive.
        # Keep just one compact member in memory at a time.
        with subprocess.Popen(["git","archive","--format=tar",commit,"--",*paths],
                              cwd=ROOT,stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode="r|") as source:
                for member in source:
                    if member.isfile():
                        assert member.name in names
                        put(member.name,source.extractfile(member).read())
            proc.stdout.close()
            if proc.wait()!=0:
                raise RuntimeError("Git archive did not complete")
        assert set(table)==set(names)
        assert table["paper/main.pdf"]==PAPER
        put("verify.py",data_at(commit,f"{S}/reviews/verify_forward_package.py"))
        previous=data_at("11659d0ea95e00eec0f69ba5dae49cab1d77d337","review-package.zip")
        assert sha(previous)=="80e9bbc3e60b88e5b549e4648753f3289b7550bcf490d2b3157c25d5f91ba023"
        put("previous-reviewed-package.zip",previous)
        intro=f"""# 论文与核心结果复核包

英文正文为 paper/main.pdf，中文报告为 {S}/中文报告.pdf。源提交为 {commit}，首次评审稿为 {MANUSCRIPT}。主结果、失败记录、脚本和可复用的研究技能都在本包。

解压后运行 python -B verify.py，核对全部文件，再重算本轮四篇表格以及上版的二十项复核。仅查看本轮核心表可运行 python -B verify.py --current-only。前一个命令还需要 NumPy。完整网络前向使用另外交付的全集中的权重、官方软件版本和数据；这里的快速验算基于冻结的原始记录和留出试验逐次数据。

固定教师、连续输入和后端的核验见 {S}/reachability-followup/README.md。四篇留出和两篇搜索失败见 {S}/reachability-holdout/OUTCOMES.md。第二份试验登记追踪未来发布，观测起点为 2026-12-09 00:00 UTC；基线尚无符合条件的新窗口。前版 ZIP 中的评分对应其自己的 PDF。本稿的评语位于 {S}/reviews/cc9df-*.md。
"""
        put("先读.md",intro.encode())
        write(pack,"MANIFEST.json",(json.dumps(dict(source_commit=commit,manuscript_commit=MANUSCRIPT,paper_sha256=PAPER,
              preflight=preflight,files=table),ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode())
    print(output,output.stat().st_size,sha(output.read_bytes()))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("commit")
    cli.add_argument("output",type=Path)
    cli.add_argument("--preflight",action="store_true")
    args=cli.parse_args()
    main(args.commit,args.output,args.preflight)

"""Build the compact referee archive and replay its bundled verifiers in a fresh directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
AUDIT = STUDY.relative_to(ROOT).as_posix()
PREVIOUS = "2101467b514153026b9909237065ba1f64fd0464"
PAPERS = ("paper/main.pdf", AUDIT+"/中文报告.pdf")
TIMING = "transport-trial/report.py"
CHECKS = (
    ("native/fullword/verify_mass_witness.py",), ("native/fullword/normalizer/verify.py",),
    ("tiny-deployment/verify.py",), ("native/universal_tail/limits.py",), ("external-tasks/verify.py",),
    ("sparse-identification/normalizer_replay.py","normalizer.json","late.json"),
    ("chronological-release/verify.py",), ("chronological-release/sensitivity.py",),
    ("head-conditioned/portable.py",), ("sparse-identification/sparse_replay.py",),
    ("query-menus/menus.py",), ("directory-feedback/compute.py",),
    ("library-information/verify.py",), ("library-information/physical_summary.py",),
    ("publisher-transfer/verify.py",), ("publisher-transfer/sensitivity-after-reveal.py",),
    ("public-head/verify.py",), ("public-head/check.py",), ("public-head/independent_test.py",),
    (TIMING, AUDIT+"/transport-trial/evidence"),
)
READING = (
    "head-conditioned/README.md", "head-conditioned/PROTOCOL.md", "head-conditioned/THEORY.md",
    "head-conditioned/independent_certificate.py", "head-conditioned/search_witness.py",
    "sparse-identification/README.md", "sparse-identification/head_distance.py", "sparse-identification/independent_check.py",
    "sparse-identification/independent.md", "sparse-identification/restore_normalizer.py",
    "sparse-identification/PROTOCOL.md", "sparse-identification/NORMALIZER-TEST.md", "sparse-identification/collisions.py",
    "chronological-release/PROTOCOL.md", "chronological-release/OUTCOMES.md", "chronological-release/sensitivity.json",
    "query-menus/README.md", "query-menus/sender-receipt.json", "query-menus/universal-review.md",
    "directory-feedback/theory.md", "directory-feedback/prior-work.md", "query-menus/wire.py", "query-menus/sender.py",
    "版本复盘.md", "native/fullword/WITNESS.md", "native/fullword/normalizer/README.md",
    "tiny-deployment/AMENDMENT.md", "tiny-deployment/PROTOCOL.md", "native/universal_tail/theorem.tex",
    "native/universal_tail/AUDIT.md", "external-tasks/PROTOCOL.md", "external-tasks/SENSITIVITY.md",
    "external-tasks/README.md", "external-tasks/tail-check.json", "external-tasks/tail-check.py",
    "library-information/theory.md", "library-information/covering.md", "library-information/prior-work.md",
    "library-information/README.md", "library-information/complexity.pdf", "library-information/independent-check.md",
    "library-information/physical-independent.md", "library-information/physical_independent.py",
    "library-information/physical_six_upper.py", "library-information/writer_repair.py",
    "library-information/physical-six-upper.json",
    "publisher-transfer/PROTOCOL.md", "publisher-transfer/OUTCOMES.md", "publisher-transfer/verification.json",
    "publisher-transfer/README.md", "publisher-transfer/sources.json",
    "public-head/README.md", "public-head/PROTOCOL.md", "public-head/theory.md", "public-head/independent-check.md",
    "transport-trial/README.md", "transport-trial/PROTOCOL.md", "transport-trial/trial.py",
    "transport-trial/service.py", "transport-trial/host_load.py",
    "transport-trial/evidence/host-load.jsonl", "transport-trial/evidence/summary.json",
)


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def traced_files(checks):
    # The library verifier launches nine child interpreters. Trace its own declared commands.
    registry=STUDY/"library-information/verify.py"
    children=runpy.run_path(str(registry))["CHECKS"]
    trace=[cmd for cmd in checks if cmd[0]!="library-information/verify.py"]
    trace.extend(("library-information/"+cmd[0],*cmd[1:]) for cmd in children)
    source = """import pathlib, runpy, sys
root, check, dest = map(pathlib.Path, sys.argv[1:4])
seen = set()
def observe(event, args):
    if event == 'open' and isinstance(args[0], str):
        path = pathlib.Path(args[0]).resolve()
        if path.is_relative_to(root) and path.is_file() and path.suffix != '.pyc':
            seen.add(str(path))
sys.addaudithook(observe)
sys.path.insert(0, str(check.parent))
sys.argv = [str(check), *sys.argv[4:]]
try:
    runpy.run_path(str(check), run_name='__main__')
except SystemExit as exc:
    if exc.code not in (0,None): raise
for mod in list(sys.modules.values()):
    name = getattr(mod,'__file__',None)
    if name:
        path = pathlib.Path(name).resolve()
        if path.is_relative_to(root) and path.suffix == '.py' and path.is_file(): seen.add(str(path))
dest.write_text('\\n'.join(sorted(seen)),encoding='utf8')
"""
    files={registry}
    with tempfile.TemporaryDirectory() as temp:
        receipt=Path(temp)/"opened.txt"
        for check,*args in trace:
            print("Collecting",check,*args,flush=True)
            receipt.unlink(missing_ok=True)
            subprocess.run([sys.executable,"-B","-c",source,str(ROOT),str(STUDY/check),str(receipt),*args],
                           check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
            files.add(STUDY/check)
            files.update(Path(s) for s in receipt.read_text(encoding="utf8").splitlines())
    return files


VERIFY = '''"""From the extracted directory, verify archived file identities, manuscripts and numerical replays."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Python assertions must be enabled")
env={k:v for k,v in os.environ.items() if k not in {"PYTHONOPTIMIZE","PYTHONHOME","PYTHONPATH"}}
manifest=json.loads((root/"MANIFEST.json").read_bytes())
for path,expected in manifest["sha256"].items():
    assert hashlib.sha256((root/path).read_bytes()).hexdigest()==expected,path
for row in manifest["manuscripts"]:
    data=(root/row["archive_path"]).read_bytes()
    assert len(data)==row["bytes"] and hashlib.sha256(data).hexdigest()==row["sha256"]
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\\0"+data).hexdigest()==row["git_blob"]
for cmd in manifest["checks"]:
    print("Replaying",*cmd,flush=True)
    out=subprocess.check_output([sys.executable,"-B",str(root/cmd[0]),*cmd[1:]],cwd=root,env=env)
    if cmd[0].endswith("/transport-trial/report.py"):
        assert json.loads(out)==json.loads((root/cmd[1]/"summary.json").read_bytes())
print("Verified",len(manifest["sha256"]),"file digests,",len(manifest["manuscripts"]),"frozen PDFs and",len(manifest["checks"]),"replay entry points.")
'''


SUMMARY = r"""\documentclass[UTF8,fontset=fandol,11pt,a4paper]{ctexart}
\usepackage[margin=24mm]{geometry}
\usepackage{booktabs}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\begin{document}
{\LARGE\bfseries 教师缓存能为量化模型选择提供多少保证？}\par
{\large 稿件复核摘要}\par\smallskip
对于给定文档和候选文件，审核者希望所选模型的平均前向 KL 比最小值至多高 $10^{-4}$ nat。缓存给出的区间同时覆盖所有能产生相同观测的教师。一个经过认证的选择仍可能无法确定严格名次。

\textbf{已知五文件目录。} Qwen 的 96 个预测位置固定，未来查询可指定五份量化文件中的任意一对。在已付原生缓存前缀之外，为每一对都保证容差，最少需要的补充信息如下。四位时，物理可行的教师覆盖全部 $5!=120$ 种严格顺序。\par
\begin{center}
\begin{tabular}{@{}lrrrrr@{}}
\toprule 原生前缀位数 & 4 & 6 & 8 & 12 & 16 \\
\midrule 最少消息数 & 120 & 8 & 2 & 2 & 1 \\
最少定长补充位数 & 7 & 3 & 1 & 1 & 0 \\ \bottomrule
\end{tabular}
\end{center}
\textbf{写方知道目录时。} 零原生字节加一字节排名即能答全部31个非空菜单。六位前缀已能确定全目录冠军，任意两选一仍需区分八种消息。\par
\textbf{跨发行者采购。} 对四个检查点、三家发行者的同名 Q4\_K\_M 文件，在两套语料上各用 48 篇文档作预登记比较。两家发行者各赢四项。最强固定发行者在八项中有三次超容差。渐进认证八次均选中实际最优，qeval 八次也都满足容差。同停止位宽的中点估计同样选中全部八个实际最优。\par
\textbf{同一稀疏缓存能否保证答对。} 固定每行 qeval 的 1,540 字节和全部候选输出。第一轮仅置乱未记录的值，在 4/8 面板排除一切选择。加入微小尾部平移、逐份重写验证后，8/8 面板均不能从这些字节保证达标。任意随机选择的最坏期望超额下界各自超过 0.01848 nat/位置。\par
\textbf{文档与实际成本。} 认证与 qeval 的整词命中分别为 134 与 133（各 384 次），平均真实词 NLL 分别为 4.97268 与 4.96034。按语料分层、文档配对的事后重抽给出二者 NLL 差的描述性 95\% 区间 $[-0.00210,0.02756]$。八项渐进与直接认证分别读取 40.95 与 61.22 MB，在本机累计用时 82.47 与 36.71 秒。另一次回环服务试验在预定主环境的七个配对区组中均测得渐进较慢，中位差为 0.826 秒。\par
\textbf{已知输出矩阵时。} 另一种编码只从原始输出估计系数并附逐行误差界。它在八项中认证六项，另两项保留判断。缓存每行负载均低于原生十六位行的 2\%，冷启动还须取得公共矩阵。\par
\textbf{真实后发文件。} 教师档案早于十份量化文件。37 个不同问题中 qeval 有一次实质错误，十二位认证纠正了它。原生点估计和根据元数据选择较早文件在该例也选对。五个全目录均未出现实质纠错。\par
\textbf{复核入口。} 解压根目录的 \texttt{verify\_package.py} 逐项核对稿件、见证、前瞻预测、计时与文档敏感性材料。完整原始模型前向和跨编译器物理重放的范围见各研究目录说明。
\end{document}
"""


def summary_pdf(tmp):
    source=tmp/"summary.tex"
    source.write_text(SUMMARY,encoding="utf-8")
    env=dict(os.environ,SOURCE_DATE_EPOCH="1796601600",FORCE_SOURCE_DATE="1")
    subprocess.run(["xelatex","-interaction=batchmode","-halt-on-error",source.name],cwd=tmp,
                   env=env,check=True,stdout=subprocess.DEVNULL)
    pdf=tmp/"summary.pdf"
    info=subprocess.check_output(["pdfinfo",str(pdf)])
    if not re.search(rb"(?m)^Pages:\s+1\s*$",info):raise RuntimeError("Expected one-page Chinese abstract")
    return pdf.read_bytes()


def manuscripts(payload):
    rows=[]
    latest=git("log","-1","--format=%H","HEAD","--",*PAPERS).decode().strip()
    if not re.fullmatch("[0-9a-f]{40}",latest):raise ValueError("Cannot locate the frozen manuscripts")
    for label,revision in (("current",latest),("previous",PREVIOUS)):
        for rel in PAPERS:
            where=rel if label=="current" else "previous/"+rel
            data=git("show",revision+":"+rel)
            payload[where]=data
            rows.append(dict(version=label,commit=revision,source_path=rel,archive_path=where,
                             git_blob=git("rev-parse",revision+":"+rel).decode().strip(),
                             sha256=sha(data),bytes=len(data)))
    return rows


def build(output,committed_reviews_only=False):
    output=output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    files=traced_files(CHECKS)
    files.update(STUDY/p for p in READING)
    files.add(ROOT/"REVIEW_ISSUES.md")
    payload={f.relative_to(ROOT).as_posix():f.read_bytes() for f in files}
    # The test archive sees published review blobs only. A final package may include finalized local reviews.
    tracked=git("ls-tree","-rz","--name-only","HEAD","--",HERE.relative_to(ROOT).as_posix()).decode().split("\0")
    for rel in sorted(x for x in tracked if x.endswith(".md")):
        payload[rel]=git("show","HEAD:"+rel)
    if not committed_reviews_only:
        for path in HERE.glob("*.md"):
            payload[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    drafts=manuscripts(payload)
    payload["verify_package.py"]=VERIFY.encode()
    intro="""# 稿件复核包

打开《复核摘要.pdf》可阅读一页中文摘要。受审英文论文在 `paper/main.pdf`，中文报告在 `research/prospective-audit/中文报告.pdf`。上一版中英稿位于 `previous/`。四份 PDF 的 Git 提交、对象号、长度和 SHA-256 均列在 `MANIFEST.json`。

在空目录解压后，从解压根目录运行以下命令。需 Python 3.10 或更新版本及 NumPy 2.2.6；核对已归档数据无需联网或重新下载权重。

```text
python -I -B verify_package.py
```

数值复核包括已知目录的全部子集、证明稀疏字节不足的逐行见证、共享输出矩阵的正负结果、五文件决策曲线和见证、跨发行者八项三选一及其相关对照、公共输出头八项观测及两项数值检查（其中一项由独立实现复算）、HTTP 传输的 140 个计时批次，以及事后配对重抽和逐篇删除。各目录的协议、留存的旧评语和原先的失败记录提供相应背景。逐词元模型输出的独立原始复算与整套模型前向请使用完整资料。每项检查的命令均列在清单的 `checks` 字段。
"""
    payload["README.md"]=intro.encode()
    with tempfile.TemporaryDirectory(dir=output.parent) as name:
        tmp=Path(name)
        payload["复核摘要.pdf"]=summary_pdf(tmp)
        manifest=dict(manuscripts=drafts,checks=[[AUDIT+"/"+cmd[0],*cmd[1:]] for cmd in CHECKS],
                      sha256={p:sha(data) for p,data in sorted(payload.items())})
        payload["MANIFEST.json"]=(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode()
        archive=tmp/"review.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for rel,data in sorted(payload.items()):
                zi=zipfile.ZipInfo(rel,date_time=(2026,12,7,0,0,0))
                z.writestr(zi,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
        extract=tmp/"empty"
        extract.mkdir()
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise RuntimeError("Archive integrity check failed")
            z.extractall(extract)
        subprocess.run([sys.executable,"-I","-B",str(extract/"verify_package.py")],check=True,cwd=extract)
        os.replace(archive,output)
    print(output,output.stat().st_size,"bytes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--committed-reviews-only",action="store_true",help="Use only review texts already present in Git HEAD.")
    a=p.parse_args()
    build(a.output,a.committed_reviews_only)

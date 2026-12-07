"""Build the compact referee package and check its numerical replays in isolation."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
CHECKS = ("native/fullword/verify_mass_witness.py", "native/fullword/normalizer/verify.py",
          "tiny-deployment/verify.py", "native/universal_tail/limits.py", "external-tasks/verify.py")


def traced_files(checks):
    # Run the production verifiers in child processes so their dynamic imports stay separate.
    source = """import pathlib, runpy, sys
root, check, dest = map(pathlib.Path, sys.argv[1:])
seen = set()
def observe(event, args):
    if event == 'open' and isinstance(args[0], str):
        path = pathlib.Path(args[0]).resolve()
        if path.is_relative_to(root) and path.is_file() and path.suffix != '.pyc':
            seen.add(str(path))
sys.addaudithook(observe)
sys.path.insert(0, str(check.parent))
sys.argv = [str(check)]
runpy.run_path(str(check), run_name='__main__')
loaded = [getattr(mod,'__file__',None) for mod in list(sys.modules.values())]
for name in loaded:
    if name and pathlib.Path(name).resolve().is_relative_to(root):
        path = pathlib.Path(name).resolve()
        if path.suffix == '.py' and path.is_file(): seen.add(str(path))
dest.write_text('\\n'.join(sorted(seen)),encoding='utf8')
"""
    files = set()
    with tempfile.TemporaryDirectory() as d:
        receipt = Path(d) / "opened.txt"
        for item in checks:
            subprocess.run([sys.executable, "-B", "-c", source, str(ROOT), str(STUDY/item),
                            str(receipt)], check=True, cwd=ROOT)
            files.update(Path(s) for s in receipt.read_text(encoding="utf8").splitlines())
    return files


def build(output):
    files = traced_files(CHECKS)
    files.update((ROOT/"REVIEW_ISSUES.md", ROOT/"paper/main.pdf", STUDY/"中文报告.pdf", STUDY/"版本复盘.md",
                  STUDY/"native/fullword/WITNESS.md", STUDY/"native/fullword/normalizer/README.md",
                  STUDY/"tiny-deployment/AMENDMENT.md", STUDY/"tiny-deployment/PROTOCOL.md",
                  STUDY/"native/universal_tail/theorem.tex", STUDY/"native/universal_tail/AUDIT.md",
                  STUDY/"external-tasks/PROTOCOL.md", STUDY/"external-tasks/SENSITIVITY.md",
                  STUDY/"external-tasks/README.md", STUDY/"external-tasks/tail-check.json", STUDY/"external-tasks/tail-check.py"))
    files.update(HERE.glob("*.md"))
    intro = """# 稿件复核摘要

两种 Qwen 量化文件在同一批 24 篇文章、96 个位置上进行比较。容差为每个预测位置 0.0001 nat。12 位时，两套逐字节相同的教师缓存能使两个候选分别输过容差；即使随机选择，最坏期望超额仍超过 1.97119 倍容差。在预先规定的 4、6、8、12、16 位中，首次能保证某一候选合格的是 16 位。选择 static 的最坏超额不超过 0.779044 倍容差，但全 16 位仍不能保证严格第一。

对应的双文件候选集合只占 256 字节宽的部署预算带。另用外部确定的 512 MiB 容量检验 TinyLlama。原六文件的原生分词预检失败；保留所有 96 篇文档，用五个共享原生分词的文件进行事先公开修订的比较。八个面板的实际结果可用下列命令逐行复核，详细结论见中文报告和论文。

另有两项可以独立复核。任意未来候选的最小消息定理在三个公开高概率缓存的 480 行上计算下界；两个新架构的四项公开发布决策使用预先选定的 96 篇 LAMBADA 文本，同时保留所有默认、认证和回退结果。主文和中文报告给出适用范围。\n\n从解压根目录执行，需 Python 3 和 NumPy。检查读取本包中的配对数据和见证。逐词元原始 logits、模型及机器函数重跑环境位于全集。

"""
    intro += "\n".join("    python -B research/prospective-audit/"+cmd for cmd in CHECKS) + "\n"
    output = output.resolve()
    stamp = (2026, 12, 7, 0, 0, 0)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        archive = Path(tmp)/"review.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
            def put(name, data):
                zi=zipfile.ZipInfo(name, date_time=stamp)
                zi.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(zi, data)
            put("README.md", intro.encode("utf8"))
            for f in sorted(files):
                put(f.relative_to(ROOT).as_posix(), f.read_bytes())
        extract = Path(tmp)/"cloned"
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(extract)
        for checker in CHECKS:
            subprocess.run([sys.executable, "-B", str(extract/"research/prospective-audit"/checker)],
                           check=True, cwd=extract)
        os.replace(archive, output)
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)

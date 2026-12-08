"""Export the manuscript's tables from the three paired measurements of each request."""
from pathlib import Path
import json
from prices import summary


TRIAL = Path(__file__).resolve().parents[1]
LABELS = {
    "early/single": ("Early, one", "早期，1 个"),
    "early/batch": ("Early, all 35", "早期，35 个"),
    "late/single": ("Late, one", "后期，1 个"),
    "late/batch": ("Late, all 35", "后期，35 个"),
}


def numbers(medians):
    return r"\\".join(" & ".join(row) for row in medians)


def export():
    times = json.loads((TRIAL/"records/timings.json").read_bytes())
    detail = summary(times)
    data = detail["medians"]
    rows = [[],[]]
    for key, labels in LABELS.items():
        for lang, label in enumerate(labels):
            values = [f'{data[key][m]["robust_all_s"]:.1f}' for m in ("direct","pure","mixed","native")]
            rows[lang].append([label,*values])
    no_reuses = all(v["mixed"]["first_strict_robust_break_even_reuses"] is None for v in data.values())
    if not no_reuses:
        raise ValueError("Review prose for a workload with a positive break-even.")
    mixed_calls = [data[key]["mixed"]["robust_teacher_calls"] for key in LABELS]
    native_calls = [data[key]["native"]["robust_teacher_calls"] for key in LABELS]
    assert mixed_calls == [0,0,0,0] and native_calls == [0,1,0,1]
    first = data["early/single"]
    fp = first["fp32"]["bytes"]
    small = first["mixed"]["bytes"]
    assert fp == 12583176 and small == 3146088
    reps = [r["robust_all_s"] for r in detail["raw_repeats"]
            if r["panel"]=="early" and r["request"]=="single" and r["method"]=="mixed"]
    en = r"""\begin{table}[ht]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{Measured time to return guaranteed decisions on Gemma. Each entry is the median of three complete request times in seconds, including all candidate forward passes and any necessary teacher rerun. Within each paired trial, all services reuse the same candidate execution.}
\label{tab:gemma-time}
\begin{tabular}{@{}lrrrr@{}}\toprule
Panel, request & Direct & Pure & Mixed & Native\\\midrule
""" + numbers(rows[0]) + r"""\\\bottomrule
\end{tabular}
\end{table}

The mixed buyer issued zero new teacher calls on all four requests. The pure buyer did so as well. Direct scoring required one per request. Native needed one on each full batch, shared across the unresolved menus. The initial write required a teacher pass for any stored format. Direct scoring was faster in median wall time than the mixed guaranteed service in every workload. Even with the writer cost already paid, repeated identical workloads at those median rates do not recover a time saving for mixed. Thus the registered call-saving and batch-time predictions both held, and the competing pure bitmap matched the reduction in teacher calls. On a machine that retains """ + f"{fp:,}" + r""" bytes rather than """ + f"{small:,}" + r""" bytes per panel, the full-float cache is also available. The supplement reports that comparator, point-only latencies and upfront costs. These are implementation-specific timings on a shared host. For instance the three early single mixed requests ranged from """ + f"{min(reps):.1f}" + " to " + f"{max(reps):.1f}" + r""" seconds.
"""
    zh = r"""\section*{少跑一次教师要付出多少时间？}
对两个 Gemma 面板各做两种请求。单菜单含三个候选，整批含同一目录的全部 35 个菜单。每种请求重复三次，轮换各读者的测量顺序，候选模型用同一轮的实测输出。表中为三次完整服务耗时的中位数（秒），包括实际候选推理、读取、认证和必要的教师回退。
\begin{center}\small\begin{tabular}{@{}lrrrr@{}}\toprule
请求与菜单数 & 直接重跑教师 & 纯位图 & 混合位图 & 原生网格\\\midrule
""" + numbers(rows[1]) + r"""\\\bottomrule\end{tabular}\end{center}
两种位图在四种请求中都没有回退。直接方法每次要跑一次教师。原生方法在两个整批请求各有弃权，无论涉及多少菜单，都只额外调用一次教师。各缓存的初次写入成本另计，均需一次教师。实测混合位图在四种请求的中位时间都长于直接重跑。若教师可用且以本机响应时间为主要目标，这四种负载均以直接重跑更快；若请求到达时已无教师，缓存提供此前写入的可核验证据。用近四倍字节保留全部单精度输出，还可省去压缩读者的求界成本。机器背景负载和实现会影响这些绝对时间。
"""
    for name, text in (("times.tex",en),("times-zh.tex",zh)):
        (TRIAL/name).write_text(text,encoding="utf-8",newline="\n")


if __name__=="__main__":
    export()

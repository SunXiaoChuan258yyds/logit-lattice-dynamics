"""Typeset the complete-source comparison from physical receipts in both manuscripts."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def measured():
    whole = json.loads((HERE / "result.json").read_bytes())
    generic = json.loads((HERE / "zstd.json").read_bytes())
    purchases = json.loads((HERE / "service-costs.json").read_bytes())
    forecast = json.loads((HERE / "prediction.json").read_bytes())["pooled"]["all16"]
    raw = whole["all"]["native_bytes"]
    assert raw == purchases["raw_bytes"] == 12_664_728_820
    assert purchases["observed_completed_sessions"] == 3
    sizes = [(forecast["full_bytes"], forecast["effective_bytes"]),
             tuple(whole["archives"][kind]["archive_bytes"] for kind in ("lossless","effective"))]
    for variant in ("native", "planes"):
        sizes.append(tuple(generic["options"][kind]["outputs"][variant]["bytes"] for kind in ("lossless","effective")))
    sizes.append(tuple(generic["best_by_class_with_one_byte"][kind] for kind in ("lossless","effective")))
    assert all(1 + min(pair[i] for pair in sizes[1:4]) == sizes[4][i] for i in range(2))
    metrics = {}
    for layout in ("row_addressable","best_whole_scan"):
        scenarios = purchases["costs"][layout]
        old = scenarios["starting_precompressed"]
        metrics[layout] = (old["serve_existing_full"]-old["convert_full_in_separate_job_then_serve"],
                           old["serve_existing_full"]-old["serve_first_full_and_convert"])
    return sizes, metrics, whole["all"]


def table(names, sizes):
    return "\n".join(f"{name} & {f/1e6:,.1f} & {e/1e6:,.1f} & {100*(1-e/f):.1f}" + r"\%\\"
                     for name,(f,e) in zip(names,sizes))


def render():
    sizes, costs, actual = measured()
    by_row = costs["row_addressable"]
    by_scan = costs["best_whole_scan"]
    gain4 = actual["at_K"]["4"]["compressed_conversion"]
    raw = actual["native_bytes"]
    f_best, e_best = sizes[-1]
    def signed(v): return f"{v/1e6:+,.1f}"
    en = r"""\paragraph{Sixteen rows to a complete 35B reference.}
We selected the smallest of the six archives by its published file size. Before accessing its remaining 25,484 positions, we projected the physical sizes and a 42.1\% saving from the sixteen previously inspected rows. The forecast overestimated the two absolute sizes by 38.2\% and 43.4\%, respectively. We subsequently retrieved all 12,664,728,820 bytes and verified the publisher's SHA-256. Table~\ref{tab:whole-native} includes every one of its 25,500 positions. All four whole-stream Zstandard frames were decoded and checked against the complete original or canonical digest. These sequential controls were added after seven chunks had been encoded.
\begin{table}[t]
\centering\small
\caption{Complete 35B reference in decimal MB. Full preserves every original word; effective preserves the specified native scores. The last line charges a format byte on each side.}
\label{tab:whole-native}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lrrr@{}}
\toprule
Representation & Full & Effective & Saved\\
\midrule
""" + table(("16-row forecast","Row-addressable archive","Zstd 3, original byte order","Zstd 3, row byte planes","Best complete scan"),sizes) + r"""
\bottomrule
\end{tabular}
\end{table}
""" + f"""Starting from an existing full row-addressable file, the primary four-scan forecast was $+95.3$ MB saved by a separate conversion. The measured figure was ${signed(gain4)}$ MB; the first strictly profitable scan count was {actual["compressed_conversion_threshold"]}. Two public Halocline logs record three complete quality jobs against this exact reference, including a repeated Q6 job. We locked the three-run signs after processing had begun and before the full-file result. For those three scans, a separate conversion and a conversion during the first required scan would save ${signed(by_row[0])}$ and ${signed(by_row[1])}$ MB, respectively, starting from the full row-addressable file. When each side takes its smallest measured complete-scan format, the corresponding savings are ${signed(by_scan[0])}$ and ${signed(by_scan[1])}$ MB. Negative savings mean extra traffic. Starting instead with the literal file, the three raw scans cost {3*raw/1e9:.2f} GB. Encoding during the first required scan gives {((raw+3*f_best)/1e9):.2f} GB with the best lossless format or {((raw+3*e_best)/1e9):.2f} GB with the best effective format. Each byte read or written costs one unit. The logs identify the real requests and literal reference; compact storage, integrated reads and their prices are counterfactual.
"""
    zh = r"""\subsection*{从十六个位置预测一个完整的 35B 档案}
按已公布的文件大小选择六库中最小者。在读取余下的 25,484 个位置以前，依据原先检查的十六行，逐行归档的预报节省率为 42.1\%。原字和保评分文件的绝对大小分别高估了 38.2\% 和 43.4\%。随后取得 12,664,728,820 个原始字节，整档 SHA-256 与发布者一致。下表单位为十进制 MB，覆盖全部 25,500 个位置。两项 Zstandard 对照均采用全文件单帧；四份压缩产物均已逆变换，逐个核对整流摘要。
\begin{center}\small
\begin{tabular}{lrrr}
\toprule
表示 & 保留原字 & 保留原评分 & 节省比例\\
\midrule
""" + table(("由十六行外推","可逐行读取的实物","Zstd 3，原字节顺序","Zstd 3，行内高低字节分开","全扫描取最小实物"),sizes) + r"""
\bottomrule
\end{tabular}
\end{center}
""" + f"""已有完整的逐行压缩文件时，另外转换一次、服务四次读取的预报是节省 95.3 MB，实测为 {signed(gain4)} MB，严格回本需 {actual["compressed_conversion_threshold"]} 次。两份公开日志记录了三次读同一原生参考的完整质量评测，其中 Q6 运行了两次。三次作业的符号预测在整档处理开始后、结果揭晓前登记。按这一请求数，从已有逐行压缩包另行转换，或在第一次必需读取时顺便转换，节省分别为 {signed(by_row[0])} 和 {signed(by_row[1])} MB；若两边均可选全扫描的最小文件，分别为 {signed(by_scan[0])} 和 {signed(by_scan[1])} MB。负值表示额外流量。如果从日志中实际使用的原生文件出发，直接读取三遍共 {3*raw/1e9:.2f} GB。在首次必需读取时转换，用最小的保真文件共 {((raw+3*f_best)/1e9):.2f} GB，用最小的保评分文件共 {((raw+3*e_best)/1e9):.2f} GB。这里对读、写字节等价计费。运营者的物理磁盘流量和账单未公布。
"""
    return {"paper-whole.tex": en, "paper-whole-zh.tex": zh}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    for name, content in render().items():
        path = HERE / name
        data = content.encode()
        if args.record and not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise SystemExit(f"Numerical manuscript fragment disagrees with physical receipts: {name}")
        print(name)

"""Render the manuscript's second complete archive paragraph directly from the sealed decisions and census."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def main():
    ledger=read(HERE/"census.json")
    survey=read(HERE/"policy-results.json")
    tr=next(x for x in survey["cases"] if (x["source"],x["stock"],x["K"],x["method"])==
            ("devvexus","indexed",14,"certificate"))
    assert tr["F"]==ledger["F"] and tr["E"]==ledger["E"] and tr["action"]=="convert"
    assert tr["rows"]==256 and not survey["primary_met"]  # The cap was reached before measuring E.
    assert ledger["full_verify"]["restored_sha256"] == "e5a83ad9a0eb98ae9d7341104faf274ff49133bfcc84b12e9c8a8d2212c66d2d"
    assert ledger["effective_verify"]["restored_sha256"] == ledger["conversion"]["canonical_sha256"]
    for kind, expected, count in (("full", tr["F"], 14), ("effective", tr["E"], 13)):
        scans = ledger["charged_scans"][kind]
        assert len(scans) == count and all(r[1] == expected for r in scans)
    sign="ahead of" if tr["net_over_wait"]>=0 else "behind"
    no=tr["early_saved"]-tr["net_saved"]
    en=(f"The complete reference had {ledger['N']:,} positions and occupied {ledger['A']/1e9:.2f} GB. "
        f"The full and score-preserving files were {tr['F']/1e6:,.2f} and {tr['E']/1e6:,.2f} MB. "
        f"The registered existing-index pilot chose conversion at its 256th row after reading {tr['pilot_bill']/1e6:.2f} MB for the pilot. "
        f"It finished {abs(tr['net_over_wait'])/1e6:.2f} MB {sign} exact waiting over fourteen separate reads, "
        f"and {no/1e6:.2f} MB behind converting immediately without a probe. "
        "The primary forecast required reaching a profitable decision before row 256. It failed. "
        "Both complete files were restored and independently hashed. A local reference reader then scanned the full "
        "file fourteen times and the score-preserving file thirteen times. The operating system could cache these application reads. "
        "Together with the three logged jobs on the first archive, the second case shows why a physical saving "
        "or a correct convert decision alone cannot establish that a paid pilot was useful.\n")
    zh=(f"第二份公开参考含 {ledger['N']:,} 个位置，原文件 {ledger['A']/1e9:.2f} GB，完整压缩和保评分压缩分别为 "
        f"{tr['F']/1e6:,.2f}、{tr['E']/1e6:,.2f} MB。公开表有 14 份与该网页语料直接对应的候选成绩。"
        f"在假定 14 次分开读取的服务中，已有索引时，抽查支出 {tr['pilot_bill']/1e6:.2f} MB，第 256 行才决定转换。"
        f"与第一次必需扫描时测量、第二次再决定是否写入相比，{'节省' if sign=='ahead of' else '多用'} "
        f"{abs(tr['net_over_wait'])/1e6:.2f} MB；与无需抽查就立即转换相比，多用 {no/1e6:.2f} MB。"
        "预报要求在第 256 行之前作出有利决定，实际未达到。两档均完整还原并验证 SHA。"
        "本机程序实际读完了 14 次完整档和 13 次保评分档。对方公布成绩，未记录归档购买的物理流量或费用。\n")
    for name,value in (("measured.tex",en),("measured-zh.tex",zh)):
        f=HERE/name
        if f.exists():
            assert f.read_bytes()==value.encode()
        else:
            f.write_bytes(value.encode())
    print(en)


if __name__=="__main__":
    main()

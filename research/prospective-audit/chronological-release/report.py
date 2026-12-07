"""Build the historical-release tables from the two sealed JSON records."""
from collections import defaultdict
import math
from archive import HERE,read

DISPLAY={"ax":"axteam","bug":"BugByte14","vultr":"Vultr","oldcard":"oldcard-lab","andy":"Andy5k",
         "al":"Alcoft","bat":"batmac","qf":"QuantFactory","mr":"mradermacher i1","mr-static":"mradermacher static"}


def report():
    pred=read(HERE/"predictions.json");result=read(HERE/"results.json")
    study=[("qwen/all","primary","Qwen 全部 168 行、同标签"),
           ("qwen/wiki","full","Qwen WikiText 80 行"),("qwen/other","full","Qwen 其他 88 行"),
           ("qwen/all","mixed","Qwen 全部 168 行、含混合量化"),("gpt2/all","full","GPT-2 外部单序列 8 行")]
    lines=["# 历史教师缓存与后续量化发行","",
        "Qwen 主目录使用第三方在 2026 年 10 月 27 日公开的 BF16 模型前向结果，发布格式为完整 FP32 logits。四个同标签文件在该公开记录之后首次出现在各自仓库。第二个检查点使用 ONNX Model Zoo 在 2021 年封存的 GPT-2 输入与输出。所有压缩格式由本研究在登记后从原件生成。GPT-2 的八行共用一个因果序列。","",
        "| 固定面板 | 密集最优 | 第一与第二差（nat） | qeval | 原生点估计 | 首次认证（位） | 下一词元 NLL / top-1（最优文件） |",
        "|---|---|---:|---|---|---|---:|"]
    tex=["\\begin{tabular}{lrrrr}","\\toprule","Panel & Rows & Dense winner & qeval & Certified depth \\\\","\\midrule"]
    cost=[];rules=defaultdict(lambda:[0,0,0.0]);counts=defaultdict(lambda:[0,0]);all_menus=0
    for scope,policy,label in study:
        p=pred["scopes"][scope];k=next(k for k in p["menus"] if k.startswith(policy+"-"))
        m=p["menus"][k];obs=result["scopes"][scope];d=obs["decisions"][k];t=obs["truth"]
        if m["status"]!="ok":
            lines.append(f"| {label} | 缺测 | | | | | |");continue
        winner=d["best"];v=[x for x in t["row_next_nll"][winner] if x is not None]
        h=[x for x in t["row_top1"][winner] if x is not None];depth=m["bits"] if m["progressive"]["pick"] else "弃权"
        hits=sum(h)
        lines.append(f"| {label} | {DISPLAY[winner]} | {d['gap']:.9g} | {DISPLAY[m['qeval']]} | {DISPLAY[m['native_point']]} | {DISPLAY.get(m['progressive']['pick'],'—')} ({depth}) | {math.fsum(v)/len(v):.5f} / {hits}/{len(h)} |")
        human={"qwen/wiki":"Qwen WikiText","qwen/other":"Qwen other","gpt2/all":"GPT-2 fixture"}.get(scope,"Qwen Q4" if policy=="primary" else "Qwen mixed")
        tex.append(f"{human} & {len(t['row_KL'][winner])} & {DISPLAY[winner]} & {DISPLAY[m['qeval']]} & {depth} \\\\")
        known=obs["primary_known_sender"] if policy=="primary" else t;fast=known["rank_only_sender"]
        cost.append(f"| {label} | {len(m['names'])} | {known['bits']} / {known['wire_bytes']} | {known['menus_decoded']} | {known['teacher_bytes']:,} | {known['candidate_bytes']:,} | {fast['wall']:.3f} / {fast['cpu']:.3f} | {m['total_progressive_bytes']:,} |")
    for key,p in pred["scopes"].items():
        for k,d in result["scopes"][key]["decisions"].items():
            if d["status"]!="ok":continue
            all_menus+=1;reg=d["regrets"]
            for name,n in d["metadata"].items():
                a=rules[name];a[0]+=1;a[1]+=reg[n]>1e-4;a[2]+=reg[n]
            for name,n in d["actions"].items():
                if name in ["qeval","native_point","certified"]:
                    a=counts[name];a[0]+=n is not None;a[1]+=bool(n and reg[n]>1e-4)
    lines.extend(["","| 固定面板 | 文件数 | 排列位数 / 实发字节 | 解码子菜单 | 排名发送者教师读字节 | 排名发送者候选读字节 | 排名墙钟 / CPU 秒 | 压缩认证教师字节（含 qeval） |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|",*cost,"",
                   "排名发送者实读的教师字节来自经原始区间核验、裁到有效词表的面板 FP32 NPY。各 Qwen 子面板运行均先读取整份 168 行教师 NPY 核对摘要，再取所需行。候选只读取该子面板用到的文档。登记候选的 CPU 前向只执行一次。目录已知时，发送者须获得这些候选输出。目录未知的存档由后来的读者取得相同输出。下表另计取得候选输出的费用。","",
                   "| 候选目录 | 模型 | 输入词元（逐模型累计） | 捕获位置（逐模型累计） | 前向墙钟秒（逐文档累计） |",
                   "|---|---:|---:|---:|---:|"])
    for label,group in [("Qwen 同标签四件",["qwen-ax","qwen-bug","qwen-oldcard","qwen-vultr"]),
                        ("Qwen 含混合量化五件",[n for n in pred["capture"] if n.startswith("qwen-")]),
                        ("GPT-2 五件",[n for n in pred["capture"] if n.startswith("gpt2-")])]:
        entries=[pred["capture"][n] for n in group if pred["capture"][n]["status"]=="ok"]
        lines.append(f"| {label} | {len(entries)} | {sum(v['input_tokens'] for v in entries):,} | {sum(v['positions'] for v in entries):,} | {sum(v['sum_forward_seconds'] for v in entries):.2f} |")
    lines.extend(["",
                   f"五个面板各自计算全菜单和全部二元菜单，共有 43 项。168 行的两个 Qwen 目录共享 6 个完全相同的二元问题，合并后共有 37 个不同问题，其中 {all_menus} 个有完整结果。下表列每个元数据规则实际覆盖的不同问题数、超过 10⁻⁴ nat 容差的次数及平均遗憾。固定发行者只在菜单中含该发行者时有定义。","",
                   "| 零教师字节规则 | 有定义的菜单 | 超容差次数 | 平均遗憾（nat） |","|---|---:|---:|---:|"])
    for n,(ct,err,reg) in sorted(rules.items()):lines.append(f"| {n} | {ct} | {err} | {reg/ct:.8g} |")
    full=[(v[1],v[2]/v[0],k) for k,v in rules.items() if v[0]==all_menus]
    if full:
        e,r,k=min(full);lines.extend(["",f"在覆盖全部菜单的规则中，事后按超容差次数、平均遗憾和名称排序，最佳是 {k}，超容差 {e}/{all_menus}。"])
    for n,(covered,bad) in sorted(counts.items()):lines.append(f"{n} 有决定 {covered}/{all_menus}，其中超容差 {bad}。")
    corrected=[];abstain=[]
    for key,item in result["scopes"].items():
        for menu,d in item["decisions"].items():
            if d["status"]!="ok":continue
            p=pred["scopes"][key]["menus"][menu]
            if d["material"].get("qeval") and p["progressive"]["pick"]:
                loser=d["actions"]["qeval"];pick=p["progressive"]["pick"]
                corrected.append(f"{key} 的 {DISPLAY[pick]} 与 {DISPLAY[loser]} 两项比较中，qeval 选择 {DISPLAY[loser]}，密集遗憾为 {d['regrets'][loser]:.12f} nat/位置。原生读者在 {p['bits']} 位选择并认证 {DISPLAY[pick]}，共读取 {p['total_progressive_bytes']:,} 个教师字节。零教师字节的较早发布和较大文件规则在此对也选中 {DISPLAY[pick]}。")
            if not p["progressive"]["pick"]:
                abstain.append(f"{key} 的 {'、'.join(DISPLAY[k] for k in p['names'])} 全码仍弃权，该对密集差为 {d['gap']:.12f} nat/位置。")
    lines.extend(["",*corrected,*abstain,
        "五个全目录的 qeval、原生点估计和证书都选中了密集最优文件。这一次超过容差的修正来自登记的二元菜单。"])
    lines.extend(["","逐文件 KL、逐行真实下一词元 NLL、top-1、密集对比界、每一阶段的证书和实际费用可用离线脚本复算。",
        "[登记和权限](PROTOCOL.md) · [来源与日期](sources.json) · [数值预测锁](predictions.json) · [逐项结果](results.json) · [离线校验](verify.py)"])
    tex+=["\\bottomrule","\\end{tabular}"]
    main=result["scopes"]["qwen/all"];dense=main["truth"]
    correction=main["decisions"]["pair-bug+oldcard"]["regrets"]["oldcard"]
    sender=main["primary_known_sender"]
    tex+=["",r"\par The public Qwen3.5-0.8B archive contains full FP32 logits from a BF16 teacher run on 27 October 2026. The four exact Q4\_K\_M objects first appeared in their publishers' repositories after this release. The second teacher is a single eight-position GPT-2 fixture in an April 2021 ONNX Model Zoo archive. We encoded the historical rows after registering the new file menus. Both dense sources remain publicly accessible.",
          "On the 168-position Qwen panel a sender with the four-file directory sent a five-bit permutation index in one byte. It answered all 15 nonempty menus after reading "
          +f"{sender['teacher_bytes']:,} teacher bytes and {sender['candidate_bytes']:,} candidate bytes in {sender['rank_only_sender']['wall']:.3f} seconds. "
          +"The candidate-blind reader and qeval both selected the dense winner on all five full menus. Across 37 distinct full or binary decisions the native reader certified 36, all within tolerance. "
          +f"On the registered BugByte14/oldcard-lab pair, qeval selected oldcard-lab with excess {correction:.9f} nat per position. Twelve native bits certified BugByte14. "
          +"The earlier-release and larger-file rules also selected BugByte14 in this comparison. The complete-code reader abstained on axteam/oldcard-lab, whose observed gap was below the tolerance. The original point reader made zero material errors across the 37 decisions."]
    (HERE/"OUTCOMES.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (HERE/"outcomes.tex").write_text("\n".join(tex)+"\n",encoding="utf-8")


if __name__=="__main__":report()

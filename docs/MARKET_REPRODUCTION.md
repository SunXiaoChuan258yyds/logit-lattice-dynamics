# 两个 Qwen3.5-0.8B 面板的复算

轻量流程从发表的逐位置分数、物理包、数值界和见证摘要重建结论。原生流程另行生成教师与候选的全词表输出，并从这些数组重写物理包和 FP32 见证。外部基准和 GUM 各有一套输入、教师与汇总表。

## 从新检出开始

以下命令在 Windows x64 的 PowerShell 中逐段运行。轻量流程也可在有 Python 及依赖的其他操作系统下运行。用含本文和结果文件的研究分支版本；四个登记提交仅含各阶段当时存在的内容。记录实际执行的 HEAD，以便重做同一版本。

```powershell
git clone --branch codex/logit-cache-calibration-transfer https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics.git
Set-Location logit-lattice-dynamics
git rev-parse HEAD
python -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r requirements.txt
```

### 轻量复算

```powershell
& $py reproduce.py --market-only --output reproduced-market
& $py experiments/market_score.py --self-test
& $py experiments/market_sensitivity.py --self-test
```

第一条使用 `results/market/` 与 `results/market-corpus/`，在单独目录重算两套模型均值表、21 例的 10,000 次分层配对重采样、24 篇文档的配对区间、顺序开例证书、1,000 个随机顺序、穷举子集读数以及论文中的表和图。逐行核对 168 个见证的包哈希和替代教师下的五个平均损失。两项小尺寸测试检查区间与可行顶点、真实差值的包围方向及置换构造。轻量流程读取公开摘要；从原始 FP32 输出重新编码两个教师并逐字节比较需要下面的原生流程。[独立复算入口](../experiments/market_replay.py) · [逐步证书核验](../experiments/market_verify.py) · [物理缓存格式](MARKET_CACHE.md)

### 原生复算

外部原教师由发布者用 llama.cpp `3f03b17`、HIP、Radeon AI Pro R9700 采集。这里下载已登记的 168 行。本机的五个候选和 BF16 对照用官方 llama.cpp b13032 Windows x64 CPU 库、4 线程、零 GPU 层推理。下载库时校验整个 ZIP，解出所有 DLL 到同一目录。NumPy 和 Matplotlib 随轻量环境安装，读取 HTTPS 范围另需 Requests。[归档元数据](https://huggingface.co/datasets/jyohukuchan/qwen3.5-0.8b-bf16-logits/blob/fd1fcf483ca42de8b25124f8283b7d46cc9d6d1e/reference/manifest.json) · [官方 CPU 发行版](https://github.com/ggml-org/llama.cpp/releases/tag/b13032)

```powershell
& $py -m pip install 'requests>=2.32,<3'
$dll = 'build/native-ranking/llama-bin'
$zip = 'build/native-ranking/llama-b13032-bin-win-cpu-x64.zip'
New-Item -ItemType Directory -Force $dll | Out-Null
Invoke-WebRequest 'https://github.com/ggml-org/llama.cpp/releases/download/b13032/llama-b13032-bin-win-cpu-x64.zip' -OutFile $zip
if ((Get-FileHash $zip).Hash -ne '04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68') { throw 'CPU ZIP SHA-256' }
& $py -c "import pathlib,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); d=pathlib.Path(sys.argv[2]); [(d/pathlib.PurePosixPath(i.filename).name).write_bytes(z.read(i)) for i in z.infolist() if i.filename.endswith('.dll')]" $zip $dll
if ((Get-FileHash "$dll/llama.dll").Hash -ne '003d86c9d40d9fb344d46de8265fd2ad64dbe2dd9e3661e1a0970e4c72675171') { throw 'llama.dll SHA-256' }
```

分别指定原始数组目录和复算输出目录，以保留发表值。下载教师行前会验证根清单及其引用的四个元数据文件；每行必须返回 HTTP 206、正确的 Content-Range、固定源版本、LFS 对象标识和长度。收据同时包含下载片段和本地 NumPy 文件的 SHA-256。完整上游文件的哈希由元数据提供；本次实际读取 166,871,040 字节。已有本地教师缓存可由 `--verify-local` 离线验证。[下载器](../experiments/market_fetch_reference.py) · [登记的行](../results/market/selection.json) · [168 行收据](../results/market/teacher-receipt.json)

```powershell
$market = 'build/q35-market'
$gum = 'build/q35-holdout'
$mout = 'reproduced-native/market'
$gout = 'reproduced-native/market-corpus'
New-Item -ItemType Directory -Force $market,$gum,$mout,$gout | Out-Null
& $py experiments/market_fetch_reference.py --output $market --workers 6
if ($LASTEXITCODE) { throw 'teacher download' }
& $py experiments/market_fetch_reference.py --output $market --verify-local
if ($LASTEXITCODE) { throw 'teacher verification' }
Copy-Item -LiteralPath "$market/selection.json","$market/teacher-receipt.json" -Destination $mout -ErrorAction Stop
```

以下循环适用于同一 NTFS 卷上的两个新目录。六个文件共 4,164,175,168 字节，每次下载当前模型一次，验证完整 SHA-256 后为两批采集共用一个硬链接文件。每次捕获都按文件名写出 NPY 及收据；两个删除选项只释放各脚本的暂存 GGUF。若磁盘不支持硬链接，可分别执行两次捕获并省去 `--fetch-only` 和建链接命令，让脚本各自下载。网络中断时使用同一暂存目录重试；已有的分块标记可复用。网络需要代理时按本机环境设置 HTTPS_PROXY，教师下载器也接受 `--proxy`。全流程不调用模型服务。[原生推理和断点恢复](../experiments/market_capture.py) · [GUM 捕获与计分](../experiments/market_corpus.py)

```powershell
foreach ($name in 'static','importance','rom','unsloth','artemis','control') {
    & $py experiments/market_capture.py $name --root $market --fetch-only
    if ($LASTEXITCODE) { throw "fetch $name" }
    $gguf = (Resolve-Path "$market/$name.gguf").Path
    New-Item -ItemType HardLink -Path "$gum/$name.gguf" -Target $gguf -ErrorAction Stop | Out-Null
    & $py experiments/market_capture.py $name --root $market --dll $dll --context 8192 --drop-model
    if ($LASTEXITCODE) { throw "external capture $name" }
    & $py experiments/market_corpus.py capture $name --root $gum --out $gout --dll $dll --release-file
    if ($LASTEXITCODE) { throw "GUM capture $name" }
}
```

外部每个候选和本地 BF16 各生成一个 `(168,248320)` 小端 FP32 NPY，单个 166,871,168 字节。GUM 六个 `(24,248320)` 的 NPY 共 143,033,088 字节。两批数组、教师行、运行库、暂存模型和磁盘工作空间宜留数 GB 余量。score 使用有效列 0 至 248069。GUM 的 `panel.json` 同时检查文档顺序、前缀词元哈希及旧输入的 32 元片段重合。运行时间和 NPY 哈希保存在主基准的 `*-run.json` 与 GUM 输出的六份模型 JSON；硬件或可用 CPU 内核变化时应同时保存新哈希及数值差异。

```powershell
& $py experiments/market_score.py --root $market --out $mout
if ($LASTEXITCODE) { throw 'per-position scores' }
& $py experiments/market_decision.py --input $mout --out $mout
if ($LASTEXITCODE) { throw 'market decisions' }
& $py experiments/market_fixed_order.py --root $mout --out "$mout/fixed-orders.json"
if ($LASTEXITCODE) { throw 'retrospective fixed case orders' }
& $py experiments/market_verify.py --root $mout --output "$mout/verification.json"
if ($LASTEXITCODE) { throw 'independent certificate verification' }
& $py experiments/market_sensitivity.py --root $market --scores $mout --out $mout
if ($LASTEXITCODE) { throw 'FP32 witnesses' }
& $py experiments/market_seven.py --input $mout --out "$mout/seven.json"
if ($LASTEXITCODE) { throw 'independent lower bound for seven cases' }
& $py experiments/market_corpus.py score --root $gum --out $gout --market-scores "$mout/scores.csv"
if ($LASTEXITCODE) { throw 'GUM decisions' }
```

主基准 `scores.csv` 有 840 条位置–候选记录；`contrasts.csv`、`opened-bounds.csv`、`attainable-bounds.csv` 各有 1,680 条位置–候选对记录。`head512.bin` 为 1,032,192 字节。`score-public.csv` 保存公开 FP32 读法，`fp32-witness.csv` 每位置一条见证。`sensitivity.json` 给出两种教师及子集穷举结果。GUM 有 120 条文档–候选记录、50 条读法–候选对汇总；`summary.json` 的 `external_transfer.earlier_scores_sha256` 绑定本次主表。对比时分别使用各自的行键。CSV、物理包和独立核对方式见[原始外部面板结果](MARKET_RESULTS.md)、[读取约定](MARKET_CACHE.md)、[可实现见证和舍入方向](MARKET_INNER.md)、[GUM 归档](../results/market-corpus/README.md)。

可直接比较本次输出与发行记录。以下检查要求同后端原生 logits 与 GUM 面板逐字节相同，逐位置分数的绝对容差设为 $10^{-10}$ nat。若换用其他 CPU 内核而产生新的 logits，输出哈希会直接指出差异。

```powershell
@'
from pathlib import Path
import csv, hashlib, json, numpy as np

main = Path("reproduced-native/market")
gum = Path("reproduced-native/market-corpus")
old = Path("results/market")
old_gum = Path("results/market-corpus")
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(main / "head512.bin") == digest(old / "head512.bin")
assert digest(gum / "panel.json") == digest(old_gum / "panel.json")
load_json = lambda p: json.loads(p.read_bytes())
for key in ("candidate_sha256", "packet_sha256", "fp32_exact_minimum", "categorical_exact_minimum"):
    assert load_json(main / "sensitivity.json")[key] == load_json(old / "sensitivity.json")[key]
for name in ("artemis", "unsloth", "importance", "rom", "static", "control"):
    assert load_json(gum / (name+".json"))["sha256"] == load_json(old_gum / (name+".json"))["sha256"]
for fresh, published, ids in ((main, old, ("case","position","candidate")),
                              (gum, old_gum, ("document","candidate"))):
    def scores(directory):
        with (directory/"scores.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        return {tuple(row[k] for k in ids): [float(row[m]) for m in
                ("dense","uniform512","grouped512","uniform32768","grouped32768")] for row in rows}
    got, want = scores(fresh), scores(published)
    assert got.keys() == want.keys()
    for key in want:
        np.testing.assert_allclose(got[key], want[key], rtol=0, atol=1e-10)
print("Both native panels match the reference files.")
'@ | & $py -
if ($LASTEXITCODE) { throw 'native comparison' }
```

## 权重与语料来源

官方后训练权重是 `Qwen/Qwen3.5-0.8B` 的 `2fc06364715b967f1860aea9cf38778875588b17`。六个原生 GGUF 的文件名、字节数、发行版本和完整 SHA-256 均由采集脚本强制核验。Unsloth 同一版本提供量化文件和本地 BF16。要在另一个卷完整保存六个文件，可执行 `python tools/restore_external_inputs.py --group qwen35 --out D:/market-inputs`，用 `--group qwen35 --list` 单独查看清单。[官方原权重](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [六个完整 SHA](../experiments/market_sources.json) · [mradermacher static](https://huggingface.co/mradermacher/Qwen3.5-0.8B-GGUF/tree/78fc4c891ff7dee2e8286c3f4cdc8a26f7544a07) · [mradermacher i1](https://huggingface.co/mradermacher/Qwen3.5-0.8B-i1-GGUF/tree/f71c3f0f5cb66f9fe783521e600c7cb2cfc6c15c) · [Romarchive](https://huggingface.co/Romarchive/Qwen3.5-0.8B-GGUF/tree/f43f017c6b5534d2ac450062ec5e2cc07cec71a0) · [Unsloth](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) · [TurinTech Artemis](https://huggingface.co/turintech/Qwen3.5-0.8B-Artemis-GGUF/tree/f54960d4620b338f8f83e61dad7c7b0badb23b33)

外部 21 例的完整 token IDs 和有效位置来自固定的第三方仓库。GUM 使用 Universal Dependencies r2.15 测试文件，2,401,409 字节，SHA-256 为 `99deb5746618d8ab83e5cafc2d07851e76389b2c8babf5ad9e5ef176a4619114`。树库采用 CC BY-NC-SA 4.0 并说明原始来源的额外条件；归档提供文档标识、署名和哈希，原文由脚本从固定提交取得。[外部基准与元数据](https://huggingface.co/datasets/jyohukuchan/qwen3.5-0.8b-bf16-logits/tree/fd1fcf483ca42de8b25124f8283b7d46cc9d6d1e) · [GUM 固定测试集](https://github.com/UniversalDependencies/UD_English-GUM/blob/34d01cb603867d0c085896e8286a0fe01229fa37/en_gum-ud-test.conllu) · [GUM 许可](https://github.com/UniversalDependencies/UD_English-GUM/blob/34d01cb603867d0c085896e8286a0fe01229fa37/LICENSE.txt)

## 已归档 LFM2 全词表输出

核心入口同时重建回读成本。用私有全集的历史子包 `transfer-research.zip` 重新从 17 个 FP32 数组计算所有界，可以运行 `python experiments/market_cross_family.py --archive "transfer-research.zip" --out rebuilt-lfm`。输出文档顺序、720 项逐文章·对手区间及见证、两个信息界和全部随机顺序的停止读数。外部 Qwen 的单一物理包初始排名可用 `python experiments/market_packet_reader.py --capture build/q35-market --records results/market` 从候选数组重建。[独立模型族复核](../results/market_cross_family/README.md)

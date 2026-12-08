# 名册、同输入捕获与失败回执

以下命令从仓库根运行。每次扫描、资格材料、失败尝试和输出文件均使用不同路径。第一次观察和截止日期由原协议固定。资格审查、后续扫描及捕获按真实到达情况进行。合成测试中的网址、日期和模型全部虚构，计入新发行的数量为零。[原协议](PROTOCOL.md)

## 封存与随后的核对

沿用 `watch.py qualify` 的候选事件键、身份回执和发行者字段。给每条 `independent` 或 `exclude` 证据增加 `source_sha256`，把各个来源 URL 对应到实际保存的原始资料字节的 SHA-256；在下例的 `source-blobs` 中以该摘要为文件名保存原件。独立发行者的资料须有至少两份不同原件。入组主体、许可证、上游修订及独立来源的人工判定仍由资格审查人负责。程序核对归属字段、原件哈希及冻结的数值身份，不会从两个网址推断控制主体不同。

```powershell
$d = 'research/prospective-audit/forward-window'
$polls = @("$d/observation-000.json") + @(Get-ChildItem "$d/observations/*/observation.json" | Sort-Object FullName | ForEach-Object FullName)
python -B "$d/enrollment.py" seal --poll @polls scan-001.json scan-002.json --identities identities --evidence producers.json --source-dir source-blobs --out "$d/records/roster.json"
```

实际使用时按原始时间传入**全部完整扫描**。示例里的 `scan-001.json` 等指另行取得、尚未归档的后续扫描；已归档的文件只传一次。归档目录名使用 UTC 开始时间，若合并其他来源，按回执内的开始时间排序。封存与补查核对工作区已有的完整回执，重放公开名册时使用名册提交中已有的回执。更晚才归档的扫描进入补查记录。开始一次新的揭晓时，若工作区已有名册之后的完整扫描，传入覆盖这些扫描的 `--reconciliation`，再读取稠密教师输出。名册必须先在先前扫描达到两组各六名非重复控制主体，再由更晚 UTC 日期的独立完整扫描确认同样的前六名。扫描时的全部候选、排除理由、资格原件、数值身份和逐件摘要一并进入名册，可以在另一台机器复判。连续的 1–3、4–6 槽组成固定三元菜单。将该名册发布在激活提交之后的公开 Git 提交中，取得其完整 Git SHA。

后来发现更早的遗漏对象时，将原来的全部扫描加上新扫描再次传入。已有名册保留原件，新的核对记录单独保存。若首批六人发生变化，或先前一种生产者归属、上游版本发生实质更改，记录受影响家族并撤销相应主分析。未决事件阻塞其后的入组；同一槽不会交给替代候选。[资格与补查代码](enrollment.py)

```powershell
python -B "$d/enrollment.py" reconcile --roster-commit $rosterSHA --poll @polls scan-001.json scan-002.json scan-003.json --identities identities --evidence producers-later.json --source-dir source-blobs --out "$d/records/reconciliation-001.json"
```

## 捕获公开名单中的一个候选

```powershell
python "$d/enrollment.py" capture --roster-commit $rosterSHA --key $eventKey --gguf $localGGUF --dll-dir $cpuRuntime --capture-root $captures
```

生产入口重新读取公开 Git 名册，复判资格和确认扫描；`--roster-path` 可指定同研究目录内的其他已发布 JSON 路径。GGUF 留在本地。检查完整文件 SHA、Q4_K_M 类型、几何形状、归一化锚、词表次序和解码权重指纹。b13032 Windows CPU x64 发行包的 SHA-256 为 `04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68`，执行时检查其中 19 个 CPU 运行或后端 DLL 的文件名与摘要。用与旧捕获相同的原始 token、位置和因果前缀调用四线程 GGML，关闭嵌入读出。Qwen 每文件为 21 个序列、168 个位置，GPT-2 为同一序列的 8 个位置。输出保留原始有效词表次序的 FP32 logits，并检查有限性。

可选的 `--acquisition-receipt acquisition.json` 接收外部获取记录。必填 `file_sha256`。可选的 `download_bytes`、`download_seconds`、`source_authentication_seconds` 使用实测值或 JSON 的 `null`。输出记录文件名、原件 SHA-256 与这些字段。未提供的值保持未知。现场另计完整 GGUF 哈希所读字节、身份核查时间、运行时校验、模型载入、各文档的真实前向时间及输出文件大小。系统物理磁盘读取量和未测网络开销保持未知。已完成阶段的计量在失败时也会保留。

每个 SHA 独有一个子目录。其中 `started.json` 先于实际模型计算落盘，逐文档保存 `.npy` 与回执，最终 `capture.json` 标明 `complete` 或 `failed`。硬中断后，如只有开始记录且该进程已释放独占锁，可显式结案：

```powershell
python "$d/enrollment.py" close-interrupted --roster-commit $rosterSHA --key $eventKey --capture-root $captures
python -B -m unittest discover -s $d -p test_enrollment.py -v
```

未尝试的缺文件不会记为技术失败；已封存失败的槽位保留并进入后续覆盖率分母。已存在的成功、失败和中断尝试都不能被一次新捕获覆盖。测试只验证登记、封存、失效、因果输入、原生接口和回执约束，真实新候选的数值结果须等相应事件发生后另行获取。[针对性测试](test_enrollment.py)

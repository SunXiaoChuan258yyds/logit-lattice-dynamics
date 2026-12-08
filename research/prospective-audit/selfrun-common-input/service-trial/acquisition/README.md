# Gemma 3 270M IT acquisition

Google trained the checkpoint. Bartowski published the BF16 GGUF and quantized alternatives with llama.cpp b6139 and an importance matrix. This was the first Gemma forward in the series. An earlier feasibility search had recorded the checkpoint name, and earlier experiments had evaluated other Bartowski releases. All seven actions here come from one external publisher. [Publisher card](https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/blob/d127a4e2c6ed47fdf409a956867b604c040432f9/README.md) · [Earlier search](../../../assets/README.md)

The pinned repository revision is `d127a4e2c6ed47fdf409a956867b604c040432f9`. The table gives complete GGUF lengths and file SHA-256 prefixes. The machine-readable manifest gives every full SHA-256 and immutable download URL. The four-bit Q4_K_L and Q4_K_M filenames resolve to the same bytes. Q3_K_M entered because its full length equals IQ4_NL; their tensor data differ. [Source manifest](sources.json) · [GGUF and tokenizer checks](tokenizer-audit.json)

| Publisher format | File bytes | SHA-256 prefix |
|---|---:|---|
| BF16 teacher | 542,835,200 | `12431770d3b3f56e` |
| IQ4_XS | 240,857,888 | `15839ef3bc3955fb` |
| Q4_0 | 241,574,688 | `54e0b1fa1ea1e741` |
| IQ4_NL | 241,963,808 | `2933877d6d04b7ae` |
| Q3_K_M | 241,963,808 | `7ea83938f262937b` |
| Q4_1 | 247,677,728 | `7aaf22d09ffdb386` |
| Q4_K_S | 249,889,568 | `51c2976fbe4eef7b` |
| Q4_K_M | 253,115,168 | `c866c9f113f2e9aa` |

The first panel contains the addresses of 1789, 1793, 1797, 1801, 1805 and 1809. The second contains those of 1861, 1865, 1869, 1873, 1877 and 1881. We normalized the first 64 whitespace-delimited words in each file to single ASCII spaces. All 12 decoded with UTF-8-SIG. The zip SHA-256 is `b3b2cb7bd82697b58ff79c75af20ab963810d191a8c3d1f7c240f98e5d27a895`. Native vocabulary-only loading matched all 262,144 entries, the 12 token sequences, and the two zero-based logit positions `n-4,n-2` across all eight GGUFs. Each forward used the 418-token context configuration, four CPU threads and zero GPU layers. The 24 rows per model are little-endian FP32. [Pinned NLTK corpus](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/inaugural.zip) · [Token IDs and positions](rows.json)

## Rebuilding the original arrays and forecasts

Run from the repository root in a Windows x64 checkout containing the original Git locks and a clean sibling raw directory. Keep the archived LF bytes for digest comparisons (`git -c core.autocrlf=false clone …`). Use Python 3.10.10, NumPy 2.2.6, Requests 2.32.3 and the b13032 CPU DLLs in `../native-cache/bin`. Packet production uses Torch 2.6.0+cpu, Zig 0.13.0, the frozen upstream perplexity writer and qeval source. Their hashes are in the packet seal. To regenerate the overlap check on a fresh machine, rebuild the previous 12-document input with the command below. Other comparison texts are tracked. [Runtime and dependency setup](../../README.md) · [Packet seal](../records/seal.json)

```powershell
$trial = "research/prospective-audit/selfrun-common-input/service-trial"
$acq = "$trial/acquisition"
$raw = "../selfrun-service-trial"
$qpy = "../qeval-env/Scripts/python.exe"
$inputLock = "07161a326355887144650ea2334e252b661a3a96"
$packetLock = "26e7558277c4e3a110bf99a24574202fa8812343"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
if (-not (Test-Path "../selfrun-common-input/heldout-layout/documents.json")) {
    python -B "$trial/../heldout-layout/inputs.py"
}
python -B "$acq/sources.py" sources
python -B "$acq/sources.py" weights
python -B "$acq/capture_panel.py" tokenize
```

The downloader accepts `--proxy <HTTPS-proxy-URL>` for either source command. One direct Hub metadata request timed out during this acquisition. The existing system proxy delivered the pinned index and every byte range. An initial timing-wrapper import of the optional package psutil failed before the writer ran. The successful writer used the Python process CPU timer and an outer wall clock. Hash verification and the registered inputs were identical throughout.

In the original run, the teacher and candidates used `capture_panel.py teacher --input-lock $inputLock` and `capture_panel.py candidates --input-lock $inputLock --packet-lock $packetLock`. New runs have new elapsed-time receipts. The following replay calls the same forward implementation, writes those receipts to the sibling raw directory, and checks each regenerated array against its historical digest. It preserves the original Git receipts.

```powershell
$forward = @'
import sys
sys.path.insert(0, sys.argv[1])
import capture_panel as c
input_lock, packet_lock, stage = sys.argv[2:]
if stage == "teacher":
    expected = {"teacher": c.read(c.HERE/"teacher-capture.json")["sha256"]}
else:
    expected = c.read(c.HERE/"candidates-capture.json")["array_sha256"]
for alias, digest in expected.items():
    receipt = c.perform(alias, input_lock, None if alias == "teacher" else packet_lock)
    if receipt["sha256"] != digest:
        raise ValueError("Array differs for " + alias)
'@
python -B -c $forward $acq $inputLock $packetLock teacher
& $qpy -B "$trial/benchmark/forecast.py" seal --work $raw --out "$raw/replay-seal.json"
if ((Get-FileHash "$raw/replay-seal.json").Hash -ne (Get-FileHash "$trial/records/seal.json").Hash) {
    throw "Packet seal differs"
}
python -B -c $forward $acq $inputLock $packetLock candidates
& $qpy -B "$trial/benchmark/forecast.py" forecast --work $raw --seal "$trial/records/seal.json" --packet-lock $packetLock --out "$raw/replay-forecast.json"
if ((Get-FileHash "$raw/replay-forecast.json").Hash -ne (Get-FileHash "$trial/records/forecast.json").Hash) {
    throw "Blind forecast differs"
}
```

The local Git sequence was registration `ab04696`, inputs and code `07161a3`, sealed teacher packets `26e7558`, then blind predictions `91ce2e3`. The raw acquisition footprint through the blind forecast was 74 files and 2,481,770,860 logical bytes, including 2,259,877,856 bytes of weights and 18,876,528 bytes for 36 packets. All three representations used 6,292,176 bytes each. The inventory lists individual lengths, available source hashes and the separate shared-runtime boundary. [Disk inventory](disk-inventory.json) · [Dense and service replay](../benchmark/README.md)

**Weight distribution.** The public artifact provides code, hashes, and download references. The eight local GGUF files remain outside it. The pinned publisher tree lists no separate license or Notice file. The Google model card identifies the Gemma license. Anyone separately distributing weights should consult the distribution conditions in §3.1, including the agreement, use restrictions and notices for the relevant form of distribution. [Publisher file tree](https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/tree/d127a4e2c6ed47fdf409a956867b604c040432f9) · [Upstream model](https://huggingface.co/google/gemma-3-270m-it) · [Gemma Terms of Use](https://gemma.ai/resources/terms/)

# Public checkpoint identity and earlier evaluation

## Which files share the teacher

The external reference names the post-trained Qwen3.5-0.8B checkpoint at `2fc0636`. Its archived next-token rows contain 248320 little-endian FP32 values. Its tokenizer admits the first 248070 IDs. The last 250 output coordinates are excluded before any distribution is normalized. The Flash-Next archive uses the same tokenized inputs and a different valid-vocabulary size, 248077. [External teacher](https://huggingface.co/datasets/jyohukuchan/qwen3.5-0.8b-bf16-logits/blob/fd1fcf483ca42de8b25124f8283b7d46cc9d6d1e/README.md) · [Post-trained checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [Base checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68)

All five marketed files and the local BF16 control contain 320 tensors. Four complete F32 normalization vectors, including the output normalization and three layers, agree coordinate for coordinate with the post-trained checkpoint after converting its BF16 values to F32 and adding one. Every vector differs from the corresponding converted Base vector. In the order output, layer 0 input, layer 3 post-attention and layer 23 input, the maximum absolute differences from Base are 0.00390625, 0.00390625, 0.002685546875 and 0.00390625. This identifies these four anchors in each file. The full GGUF SHA-256 values identify the deployment artifacts. [Official file and tensor map](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors.index.json) · [Revisions, byte ranges and digests](../results/market/source-identities.json)

| File | GGUF bytes before tensor data | Tensor data bytes including alignment | Full GGUF bytes |
|---|---:|---:|---:|
| mradermacher static | 10,961,984 | 516,541,696 | 527,503,680 |
| mradermacher i1 | 10,962,240 | 516,541,696 | 527,503,936 |
| Romarchive | 10,961,504 | 516,541,696 | 527,503,200 |
| Unsloth | 10,961,920 | 521,555,200 | 532,517,120 |
| TurinTech Artemis | 10,961,984 | 521,440,512 | 532,402,496 |

The static, i1 and Romarchive files have identical lists of tensor names, dimensions, GGML types and data-relative offsets. The i1 file differs from static at five of six sampled tensor ranges, including FFN and attention weights. Romarchive differs from each at all six. The screened LM Studio Q4_K_M agrees with static at all six sampled ranges and was excluded before scoring. The Unsloth and Artemis files also allocate different types. For example, the indicated layer-0 SSM output has type Q4_K in the static file, Q5_K in Unsloth and Q8_0 in Artemis. Each comparison reads 2,048 bytes starting 2,048 bytes into the named tensor. [Candidate manifest](../experiments/market_sources.json) · [Individual tensor measurements](../results/market/source-identities.json)

### Reproduce the byte checks

Run this Python snippet from the repository root. Each range response must have HTTP status 206. The checks read four complete normalization vectors from each source and six selected payload ranges from each GGUF. The JSON also records tensor names, shapes, types and layout digests from parsed GGUF headers. `HF_ENDPOINT` can be set to a Hugging Face mirror that preserves byte ranges.

```python
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

records = json.loads(Path("results/market/source-identities.json").read_text())
hub = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

def read_slice(repo, revision, filename, item):
    start = item["absolute_offset"]
    stop = start + item["byte_count"] - 1
    url = f"{hub}/{repo}/resolve/{revision}/{quote(filename)}?range={start}-{stop}"
    with requests.get(url, headers={"Range": f"bytes={start}-{stop}"},
                      stream=True, timeout=30) as response:
        assert response.status_code == 206
        assert response.headers["Content-Range"].startswith(f"bytes {start}-{stop}/")
        raw = response.content
    assert len(raw) == item["byte_count"]
    assert hashlib.sha256(raw).hexdigest() == item["sha256"]
    return raw

official = []
for checkpoint in records["official_reference_anchors"]:
    vectors = {}
    for row in checkpoint["anchors"]:
        raw = read_slice(checkpoint["repo"], checkpoint["rev"], checkpoint["file"], row)
        words = np.frombuffer(raw, "<u2").astype("<u4") << 16
        vector = words.view("<f4") + np.float32(1)
        assert hashlib.sha256(vector.tobytes()).hexdigest() == row["f32_plus_one_sha256"]
        vectors[row["gguf_name"]] = vector
    official.append(vectors)
for model in records["public_gguf_files"]:
    artifact = model["repo"], model["rev"], model["filename"]
    for row in model["fingerprints"]:
        vector = np.frombuffer(read_slice(*artifact, row), "<f4")
        for known, field in zip(official, ["instruct_max_abs", "base_max_abs"]):
            assert float(abs(vector - known[row["gguf_name"]]).max()) == row[field]
    for row in model["tensor_slices"]:
        read_slice(*artifact, row)
```

## Overlap with TurinTech's study

TurinTech already compared its Q4_K_M with published Unsloth and bartowski quantizations of the same Qwen model. Their CPU replay used llama.cpp b11617 and the public Unsloth BF16 GGUF. For each of WikiText-2 test and OASST1 validation they scored sixty 512-token chunks. Mean forward KL for Artemis versus Unsloth Q4_K_M was 0.017288 versus 0.033473 on WikiText and 0.017126 versus 0.033248 on conversations. Their report also evaluates downstream tasks and reports resource costs. The Q4_K_M calibration used WikiText-2 training data. The pinned report is 38,986 bytes with SHA-256 `d2084a0103197ce9a1686fbdebe3bee7288ad0c175a5da0b38194f1ca375ac08`. [Original evaluation and CPU tables](https://huggingface.co/turintech/Qwen3.5-0.8B-Artemis-GGUF/blob/f54960d4620b338f8f83e61dad7c7b0badb23b33/RESULTS.md#separate-cpu-replay-of-the-original-panels)

The shared objects include the Artemis and Unsloth Q4_K_M offerings, BF16-relative evaluation, CPU execution and WikiText-2 test text. The prior study established an ordering for these two offerings on its own panels. The present protocol uses the external teacher's 21 cases and 168 fixed positions, adds mradermacher's static/i1 and Romarchive files under a common byte cap, and compares the decisions reached by four compressed-teacher readers. Its certificate bounds the dense pairwise gaps using a physical 512-entry packet and asks how many eight-row cases require replay. The shared WikiText-2 split prevents treating the two studies as independent corpora. No common position count between their different context constructions has been established. [Market protocol](MARKET_PROTOCOL.md) · [Third-party evaluation inputs](https://huggingface.co/datasets/jyohukuchan/qwen3.5-0.8b-bf16-logits/blob/fd1fcf483ca42de8b25124f8283b7d46cc9d6d1e/README.md)

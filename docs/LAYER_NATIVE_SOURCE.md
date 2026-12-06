# Equal-byte block intervention and compact logit replay

Each candidate quantizes exactly one of the 30 SmolLM2 transformer blocks, with the other 29 blocks and the tied input/output matrix retained. The WikiText panel, candidate list, endpoints and resampling procedure were frozen at commit `1caead80d6dcc0700e8b6dd06fcd44f2309d2b40`. [Decision protocol](LAYER_SELECTION_PROTOCOL.md) · [Reference model and native executable](RANK_NATIVE_SOURCE.md)

The official b13032 quantizer starts with the Q8_0 preset, matches the selected block first and then applies BF16 to all remaining two-dimensional weights. The one-dimensional norms retain their original FP32 storage. With `L` set to the zero-based block number, the command used was equivalent to the following PowerShell command. [Pinned quantizer implementation](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/src/llama-quant.cpp#L784-L826)

```powershell
$L = 0
.\llama-bin\llama-quantize.exe --token-embedding-type bf16 --output-tensor-type bf16 --tensor-type "^blk\.$L\.=q8_0" --tensor-type '.*=bf16' SmolLM2-135M-BF16.gguf candidate.gguf Q8_0 4
```

Every candidate file occupies 267,567,680 bytes, saving 3,317,760 bytes relative to the teacher. Seven BF16 matrices change to Q8_0: the query, key, value and output attention projections, and the gate, up and down MLP projections. The collector hashes every tensor separately and checks the name, shape, type and SHA-256 of each of the other 265 tensors against the source. It also checks the tokenizer metadata hash, the tied output matrix and the total file length. The supplied manifest lists the seven changed tensor hashes, the hash of the complete GGUF and the exact command for every layer. [Manifest](../results/layer-selection/manifest.json) · [Tensor reader](../experiments/rank_native_gguf.py)

The source is the WikiText-103 raw test Parquet at Salesforce revision `b08601e04326c79dfdd32d625aee71d232d685c3`, SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`. Existing parsing produces 60 top-level title groups. The collector takes the first 59 eligible articles in SHA-256 title order and uses prefix lengths 8, 16, 24 and 32 under the teacher tokenizer. It does not add a BOS token. Only title hashes, token IDs and numerical model outputs enter the compact release. [Corpus](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) · [Article parser](../experiments/storage_logits.py) · [Panel](../results/layer-selection/panel.json)

The original `llama_decode` run produces all 49,152 native FP32 logits and the final 576-dimensional hidden state at each prefix. For each candidate and the teacher, the collector stores 236 hidden rows as BF16 bit patterns in a little-endian uint16 `.npy` file. A standalone GGML output-layer graph reconstructs the full FP32 logit stream using the original head and the machine's pinned Alder Lake CPU kernel. Before scoring, the collector compares SHA-256 over the native and reconstructed streams, in row-major order with no file header, and requires exact equality. The kernel is run in batches of 32 with zero padding in the rightmost incomplete batch. This equality applies to this build and panel; a different backend may round or reduce differently. [Collector](../experiments/rank_layer_collect.py) · [Kernel implementation and controls](RANK_HIDDEN_CONTROL.md)

`measurements.csv` has 7,080 rows, indexed by article hash, prefix length and layer. `true_kl` is the full-teacher forward KL in binary64. Columns `k512`, `k8192` and `k32768` hold the nonnegative-clipped top-K scores; `raw*` preserves the corresponding pre-clip scores and `floor*` gives the clipped teacher self-score. Each floor is common across the 30 candidate models at a given prefix. [Paired measurements](../results/layer-selection/measurements.csv) · [Scorer specification](RANK_CONSUMER.md)

The first command below fetches the public teacher and binary release. The second verifies all raw logit digests and measurements using the shared native head and the compact released hidden arrays. The third command independently reconstructs and runs all 30 candidates from the original GGUF and the pinned corpus. It also requires `pyarrow` to read the public Parquet. Provide a fresh destination for that third command. No model API or GPU is needed.

```powershell
python experiments/rank_native_fetch.py --output build/native-ranking
python experiments/rank_layer_replay.py --cache build/native-ranking --release results/layer-selection
python experiments/rank_layer_collect.py --cache build/native-ranking --out build/layer-recollection
```

## Exploratory separation of head rounding and tail shape

A reviewer requested this comparison before the investigators inspected the completed WikiText rankings. The preregistration did not specify it. At each of the three original K values, all conditions retain precisely the same token IDs selected by the pinned FP32 writer. One factor uses either the exact teacher probabilities on those IDs or the stored BF16 log-probabilities with the prescribed residual-mass guard. The other either retains the teacher's conditional distribution inside the tail or assigns its mass uniformly. All cells use the same full candidate log-probabilities, clip negative row scores to zero and average the same 236 positions. The factorial cells use binary64. The fifth comparison reproduces the source-order binary32 arithmetic. [Implementation](../experiments/rank_layer_ablation.py) · [Token-position measurements](../results/layer-selection/ablation.csv) · [Summary](../results/layer-selection/ablation-summary.json)

For retained IDs $H$, let $T$ be their complement and $p$ the true teacher probability vector. The exact-head row retains $p_i$ on $H$ and mass $r=\sum_{i\in T}p_i$ on $T$. The rounded-head row retains $a_i=\exp(\widehat{\log p_i})$ on $H$ and sets $r=1-\exp(\min\{\log\sum_{i\in H}a_i,-10^{-7}\})$. The conditional and uniform tails use respective weights $r p_i/\sum_{j\in T}p_j$ and $r/|T|$. For the resulting weights $w_i$ and native candidate probabilities $q_i$, the recorded score before clipping is $\sum_i w_i(\log w_i-\log q_i)$. The guard can leave $\sum_iw_i>1$, reaching 1.002122 on this panel. The table also reports the two rounded-head cells with residual mass evaluated at source FP32 precision. No score required clipping.

| K | Exact head, uniform tail | BF16 head, true tail shape | BF16 head, uniform tail | Full source FP32 |
|---:|---:|---:|---:|---:|
| 512 | 154 | 1 | 154 | 154 |
| 8,192 | 10 | 1 | 11 | 11 |
| 32,768 | 1 | 4 | 4 | 4 |

Entries count reversed corpus-mean orders out of 435. At K=512, exact-head tail uniformization reproduces all 154 source reversals including the 21 with true mean gap of at least 0.0001 nat/token, and selects block 8. Replacing only head probabilities and total tail mass leaves block 26 first. At K=32,768 the rounded head with the original tail shape reproduces all four source reversals. One of those four also reverses under tail uniformization alone. Every default-K reversal has a true gap below 0.0001 and every default-K cell selects block 26. For all three K values, promoting the full rounded-head/uniform-tail score computation to binary64 changes no pair order. The BF16 head factor includes its resulting change in residual tail mass.

```powershell
python experiments/rank_layer_ablation.py --cache build/native-ranking --release results/layer-selection
```

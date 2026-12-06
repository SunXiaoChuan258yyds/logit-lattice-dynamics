# Native SmolLM2 candidate panel

The panel uses the base SmolLM2-135M checkpoint distributed as BF16 GGUF by ggml-org. All seven candidates were built locally from that file using the same official `llama-quantize` Windows x64 CPU release. The teacher and candidates ran through `llama_decode` on the same CPU. The protocol was committed before collection at `3aef3782facc9be6ac867fb5af986a3dd1d14deb`. [Frozen protocol](RANKING_PROTOCOL.md) · [Original checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [Pinned GGUF](https://huggingface.co/ggml-org/SmolLM2-135M-GGUF/tree/1076b85d135017971845b19b8d07df1479155988) · [Official binary release](https://github.com/ggml-org/llama.cpp/releases/tag/b13032) · [Release C API](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/include/llama.h)

## Inputs and native forward pass

| Input | SHA-256 |
|---|---|
| `SmolLM2-135M-BF16.gguf` | `9d00c56fe60a70659db0d905dfec6b95ea52b8d5f3f8c9b1229448b04402e6bf` |
| `llama-b13032-bin-win-cpu-x64.zip` | `04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68` |
| `en_ewt-ud-test.conllu`, r2.15 | `0612e45914359e4b36d187ef2bfeaf66fc8933210925be985c5fbf6a9e311036` |

The tokenizer uses the GGUF vocabulary of 49,152 entries. It adds no special tokens. The corpus parser concatenates original sentence strings by document and sorts by the established SHA-256 key. It retains the first 48 documents with at least 33 SmolLM tokens. Prefix lengths 8, 16, 24 and 32 give 192 rows. `panel.json` stores the document key, prefix IDs and next-token ID for each row in document-major order. The panel hash on Windows is `18ed398611b175da438f37065d0c4eca0d5eeb01c3f734ba054ed511df7f1256`. [EWT r2.15](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.15) · [Document parsing and ordering](../experiments/probe_rows.py)

Collection used four CPU threads, a fresh KV cache for each document, causal attention, pooling `NONE`, and the context's `embeddings` flag. The same decode returns both the native full-vocabulary FP32 logits and the 576-dimensional post-final-norm hidden state. The API emits all token outputs in embedding mode. The collector indexes the four requested prefix endpoints. The local release loaded `ggml-cpu-alderlake.dll` on an Intel family 6 model 170 processor. The eight forwards and seven quantizations took 42.5 seconds including model load, file hashes and array writes, excluding downloads and verification. [Collector](../experiments/rank_native_collect.py) · [Binding](../experiments/rank_native_api.py)

## Output-head audit

There is one `token_embd.weight` and no separate `output.weight`. Its shape is 49,152 by 576. In the teacher it occupies 56,623,104 bytes beginning at offset 1,785,152. Its SHA-256 is `d4d9c148303f41396ec906f1dc536da659c5944d9bba12e04db583932f5effa0`. The fixed-head builds pass `--token-embedding-type bf16 --output-tensor-type bf16`. All five retain precisely those bytes. For each, 210 two-dimensional transformer weights use the corresponding quantized type and 61 one-dimensional tensors retain FP32. Both default presets store their tied input and output matrix as Q8_0, with SHA-256 `d4f0911fd701f1a7cd3d35f80cbf8fbb30f9955112326c48c23b12d01763a34a`. The default controls therefore also change the model's input embeddings relative to the teacher. [GGUF inspector](../experiments/rank_native_gguf.py) · [Native quantizer source](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/quantize/quantize.cpp)

| Candidate | GGUF bytes | SHA-256 of the GGUF file |
|---|---:|---|
| fixed-Q4_0 | 118,268,480 | `ebab6bdd2f067b101c04f8b563567a0a60edc2bfbb30778d6bcc9f53fcd954a3` |
| fixed-Q4_1 | 124,904,000 | `1196336b8a47d0648e8518b40931d30799a05f6f05a140be9105778394d2211c` |
| fixed-Q5_0 | 131,539,520 | `68848a8af4f85f092967209769984912ee377798b11ed44c1010728a8fcbb381` |
| fixed-Q5_1 | 138,175,040 | `93af93a8e3d6eb061bb18707b537dd0f153ea6a04b3c3ab18f1f1f13f9df47c9` |
| fixed-Q8_0 | 171,352,640 | `a37fc089d4d049d70f4289ed011030a60c6479231c6fbf73246da2f1ead1e9bf` |
| default-Q4_0 | 91,726,400 | `da9cbc0073bce7aa11741d7767dda12b79e7e81f8dcd48cedda87f335550d8d3` |
| default-Q8_0 | 144,810,560 | `813966e2b5e5aba261f6f198849a13b815db3c77bf4e389e72aa1e0f35a0d455` |

## Reproduction

Run these commands from the repository root on x64 Windows with Python and NumPy. Python 3.10.10 and NumPy 2.2.6 produced the recorded files. The first step downloads and verifies the public sources. The following commands are offline. Use a new output directory for a separate run. One candidate GGUF is retained at a time during collection.

```powershell
python experiments/rank_native_fetch.py --output build/native-ranking
python experiments/rank_native_collect.py --output build/native-ranking --corpus build/native-ranking/en_ewt-ud-test.conllu
python experiments/rank_native_verify.py --output build/native-ranking --corpus build/native-ranking/en_ewt-ud-test.conllu
```

`manifest.json` records source identities, candidate commands, tensor types and all 16 numerical-file hashes. `scores-<name>.npy` has shape `(192,49152)` and `hidden-<name>.npy` has shape `(192,576)`, both FP32. `head.offset`, `head.shape` and `head.file` locate the reference matrix without a duplicate weight file. Candidate GGUFs can be regenerated using the displayed preset and the commands in the manifest. Kernel and reduction differences across CPUs can affect floating-point output hashes.

Verification rebuilt the corpus panel from the public input, checked all numerical-file hashes and replayed the first teacher document exactly. Reversing the suffix after token eight left its token-eight hidden and full-logit vectors bitwise identical. On 16 fixed vocabulary coordinates in all 192 rows, a separate binary64 reference multiplication checks the exposed hidden states against native logits. The recorded diagnostics cover both raw hidden states and round-to-nearest-even BF16 activations. They measure the native output-kernel discrepancy that enters the score intervals. [Verification](../experiments/rank_native_verify.py)

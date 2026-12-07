# Independent GUM panel

Each of 24 documents contributes one prediction after its first 128 native tokens. The eligible pool contained 26 complete documents. The selected documents span 15 genres. None of the 2,328 contiguous 32-token strings in the selected prefixes occurred in the earlier 21 input sequences. All six model captures used the same local b13032 CPU runtime. The BF16 GGUF supplied the teacher. [Frozen protocol](../../docs/MARKET_CORPUS_PROTOCOL.md) · [Input digests and source attributions](panel.json)

| Public GGUF | Mean dense forward KL, nat/token |
|---|---:|
| Artemis Q4_K_M | 0.014473 |
| Unsloth Q4_K_M | 0.029804 |
| mradermacher i1 Q4_K_M | 0.037142 |
| mradermacher static Q4_K_M | 0.044683 |
| Romarchive Q4_K_M | 0.051241 |

The nearest alternate, Unsloth, exceeded Artemis by 0.015331 nat/token. The marginal paired 95% document-bootstrap interval for that gap was [0.010848, 0.020295]. The normalized uniform-tail and grouped-event readers at both K=512 and K=32768 preserved all ten observed pair orders. All four chose the dense minimizer, satisfying both prespecified forecasts. Artemis also minimized dense KL and each reader's score in every one of 10,000 paired document resamples. Some lower-ranked pairs remained uncertain across documents. For example, i1 minus static was −0.007541 nat/token with a marginal interval of [−0.015937, +0.000803]. The panel supplies one position from each document. Its resampling frequencies describe this panel. [Document scores](scores.csv) · [Pairwise estimates and intervals](pairs.csv) · [Decision summaries](summary.json)

The original 168-position benchmark selected Artemis with mean dense KL 0.016534 nat/token. Carrying that choice to GUM gave dense regret zero. The independent 24-document panel also selected Artemis with its local BF16 teacher. This comparison changes the corpus and the teacher capture together. [External position table](../market/scores.csv) · [Cross-corpus result](summary.json)

## Reproduction

Run the following commands from the repository root with the native Windows CPU runtime in `build/native-ranking/llama-bin`. Each capture verifies its pinned GGUF. A 2.4 MB CoNLL-U release file and the earlier input IDs are fetched on demand, with digest checks. Raw teacher and candidate arrays are written to `build/q35-holdout/`. Each is a little-endian FP32 NumPy array with shape $24\times248320$ and a 128-byte header; the six files occupy 143,033,088 bytes in total. Individual capture receipts record full-file digests, model revisions, runtime hash, settings and elapsed time. A direct download of Unsloth timed out before any block was recorded. The retry shared the verified main-benchmark file through a local hard link.

```powershell
foreach ($name in 'static','importance','rom','unsloth','artemis','control') {
    python experiments/market_corpus.py capture $name --release-file
}
python experiments/market_corpus.py score
```

For the native run, reloading each array independently and forming the completed teacher distribution directly reproduced all 600 candidate–document–reader cells to a maximum absolute discrepancy of $1.67\times10^{-11}$ nat. Direct document counts in each common resample reproduced all 50 marginal pair intervals and all 25 selection frequencies. The corpus, model and protocol identities are recorded in the [source manifest](../../experiments/market_sources.json) and [protocol](../../docs/MARKET_CORPUS_PROTOCOL.md).

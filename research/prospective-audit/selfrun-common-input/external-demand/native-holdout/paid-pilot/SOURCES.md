# Public sources and available observations

All six archive sizes and revisions were public before this protocol. The order below is by increasing native bytes, with the fully inspected ttindall first. [Frozen six-object inventory](../roster.json), [linked candidate logs and historical identification](../DEMAND.md).

| Archive owner and reference | Native bytes | Directly attributable published candidates | Previous full inspection |
|---|---:|---:|---|
| ttindall Qwen4-35B | 12,664,728,820 | 2 candidates, 3 executions | Yes |
| devvexus Qwen3.8-27B web | 16,210,852,884 | 14 web-specific results | No |
| eaddario Granite 4.1-8B | 28,905,288,788 | 8 | No |
| eaddario K2-Horizon-MoVA | 70,440,125,820 | 8 | No |
| eaddario Qwen3.5-9B | 73,424,632,836 | 12 | No |
| eaddario Gemma 4-26B | 77,110,440,980 | 7 | No |

The released devvexus teacher-generation log explicitly identifies the BF16 model, web corpus and native output, context 512, and 128 chunks. It reports base PPL 8.7545. The quality table reports a web-specific KLD for each of seven MS and seven UD3 configurations. Fourteen other configurations have only cross-corpus aggregate scores and are excluded here. The generation log describes writing the baseline reference. The model card documents quality results and two evaluator families. Neither supplies byte-level serving telemetry or the buyer's future request schedule. [Teacher writer log](https://huggingface.co/datasets/devvexus/ms-kld-reference/blob/7e0322af8c93eb99847d616281f91cbdc9d980cb/qwen3.8-27b/base_web.log), [quality comparisons](https://huggingface.co/devvexus/Qwen3.8-27B-MS/blob/8440911ff4d2c871283e92fee3313106fbe41664/README.md#files), [offline extracted labels, sources, source hashes and scores](../demand-evidence.json.gz).

The primary operator is a newly constructed conditional deployment. Physical compressed and native-range read counts, CPU time and the independently checked archive SHA-256 can establish its own application I/O. The fourteen results motivated the fourteen-request case; private storage prices, cache hits and physical cold reads on the external evaluator remain unobserved. For an already published ranking, reading the result table is sufficient and needs no extra teacher data.

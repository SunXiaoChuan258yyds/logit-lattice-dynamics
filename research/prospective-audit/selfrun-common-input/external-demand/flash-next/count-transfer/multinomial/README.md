# Count-compressed teacher sampling on the Flash-Next transfer

Both hard budgets retained the exact scalar winner in every one of the 128 writes on every registered request: the mean over 40 positions and the ten individual four-position document means. The earlier 18-bit ordered-ID representation produced a total of 38 and 48 document-level reversals respectively at these budgets. The change in representation matters on this second source as well as on the original Qwen menus. The ten document results and the pooled result reuse the same draws. [Transfer registration](PROTOCOL.md) · [Original Flash controls](../README.md) · [Qwen count-compressed experiment](../../../native-sufficiency/sample-workload/multinomial/README.md).

| Hard cap | Multinomial file size over 128 writes | Samples per row | Pooled MAE (nat) | Pooled conditional SD (nat) | Document MAE range (nat) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 62,336 B | 57,131–58,061 B | 308,723–310,397 | 0.000038635 | 0.000048991 | 0.000038540–0.000257529 |
| 44,601 B | 40,153–40,917 B | 154,361–155,199 | 0.000050845 | 0.000069284 | 0.000067752–0.000373986 |

Every larger-cap write used the first registered rate, 310,400. Every smaller-cap write used the second, 155,200. The third fixed rate of 77,600 occupied 28,070–28,614 bytes and had pooled MAE 0.000080474 nat. Even at that rate none of the eleven menus flipped or tied. The exact native pooled contrast (turboderp EXL3 minus XeStrata) was +0.009140286 nat. Each row uses the mass of the original active teacher coordinates, the original valid-ID map, and the full scalar candidate normalizer. Pool and document results share the candidate-independent cache. They show selection and numerical accuracy on these measured rows.

We also regenerated all 128 original stochastic-count outputs; the first matched the original physical file. They occupied 62,100–62,802 bytes. Sixteen fit 62,336 bytes, and none fit 44,601 bytes. Under the same previously specified hard-cap rule, all other writes returned the original nearest-count file. That control gave pooled MAE 0.000243774 and 0.000278004 nat, with zero pooled or document reversals. The unrestricted stochastic count MAE was 0.000004428 nat. Its 112 over-budget writes at the first cap remain in the byte ledger. These are distinct budget contracts. [Capped weight-count outputs](control-sizes.json).

The 310,400, 155,200 and 77,600 first archives occupy 57,384, 40,430 and 28,237 bytes. An independent reader recovered and scored them with the archived native normalizers, all mapped candidate logits and no teacher scores in its point computation. All 33 rational contrasts over the eleven requests agreed exactly. Every fixed rate and budget has three classes of evidence: the serialized file identities, its 128 realized contrasts and error distribution, and the unconditioned fixed-rate variance before any size selection. [All measurements](results.json) · [Independent physical scores](verification.json).

To reproduce the summaries from committed files run `python -I -S -B -X utf8 replay.py`. On the research environment with the archived Flash rows and compiled native runtime, use the commands below. The `--first` mode requires no candidate logits and writes the three first payloads for independent scoring. The full measurement separately regenerates them and compares their hashes.

~~~powershell
python -B transfer_multinomial.py --first
python -B transfer_multinomial.py
python -B verify_physical.py
python -B control_sizes.py
python -I -S -B -X utf8 replay.py
~~~

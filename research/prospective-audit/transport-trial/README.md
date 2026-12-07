# End-to-end teacher-cache trial

This controlled service replays the four previously published 96-document LAMBADA decisions. It binds HTTP to 127.0.0.1, transfers actual archived packet ranges and runs the original qeval and certificate calculations on freshly verified candidate arrays. The prospective timing protocol and both the collecting and scoring code were remotely registered at commit `c5dda52aeaf92c1545b6d8c401767b98144d2323`. The original decisions and stopping widths were public. [Protocol](PROTOCOL.md) · [Release workload](../external-tasks/README.md)

## Measured outcomes

The prespecified primary batch used a shared cold cache, 2 MB/s and a 5 ms request delay. Progressive sent 8,198,488 body bytes in eight GETs. Direct sent 16,099,672 in four. Progressive took longer in all seven paired blocks. The median paired increase was 0.826 s with a 98.4375% pointwise sign interval of [0.017, 3.617] s and a median time ratio of 1.081. The seven differences in block order were 3.617, 0.457, 0.826, 1.030, 3.191, 0.017 and 0.641 s. The interval assumes independent timing blocks with a common median. [Raw HTTP traces and timed actions](evidence/observations.jsonl) · [Recomputed summaries](evidence/summary.json)

| Four-decision batch | Progressive s | Direct s | qeval s | Always i1 ms | Paired progressive minus direct s, median [range] |
|---|---:|---:|---:|---:|---:|
| 2 MB/s, 5 ms, shared cold | 10.986 | 10.054 | 1.490 | 0.353 | 0.826 [0.017, 3.617] |
| 20 MB/s, 5 ms, shared cold | 8.844 | 5.059 | 1.399 | 0.342 | 3.431 [0.296, 5.241] |
| 20 MB/s, 80 ms, shared cold | 8.796 | 4.576 | 1.394 | 0.288 | 3.329 [0.750, 4.692] |
| 20 MB/s, 5 ms, private cold | 8.723 | 5.432 | 1.493 | 0.364 | 3.211 [−0.053, 5.228] |
| 20 MB/s, 5 ms, shared warm | 9.462 | 5.548 | 1.479 | 0.401 | 3.487 [2.846, 5.317] |

Arm columns are medians of seven observed makespans. The last column is calculated from the within-block differences, and the last four rows are secondary. Committing the full native request early allowed its transfer to overlap candidate processing. All shared cold cells had the same progressive and direct body and GET counts. qeval sent 295,680 bytes in two GETs. Private caches doubled all three physical totals. The warm cache started with 31,903,664 teacher bytes across the two representations and qeval. Every warm reader and every label-only batch made zero GETs. Uncached candidate-loading readers verified and decoded 188,919,808 candidate-input bytes per batch. The zero-byte fixed rule and qeval chose the observed winners. Only the two certifying arms emitted bounds.

The replay completed all 140 batches and 35 calibration pairs, with zero recorded failures or reruns. All 280 timed task certificates agree with their separately archived intervals, enclose the dense KL differences and select a zero-regret release at tolerance 0.0001 nat. Four fixed decisions supply each batch. All calibration pairs met the prospective 25% bulk-rate tolerance. Median rates were 1.998 MB/s in the slow cell and 19.59–19.76 MB/s across the 20 MB/s cells. The 80 ms cell's one-byte round trip had median 84.72 ms. A separate passive observer covered 744.9 s in 50 windows. Median aggregate CPU use was 76.37% of 22 logical CPUs and the trial process used 6.06% of total capacity. These observations describe a single busy host serving a fixed workload over loopback.

## Verify and reproduce

From the repository root, the standard-library command below checks the random schedule, the complete response-range multiset, shared and in-flight cache counters, candidate hash chains, qeval scores, choices, certificate endpoints, and within-block wall-clock summaries. The original workload verifier checks all certificate endpoints against its archived dense observations.

```powershell
python -I -B research/prospective-audit/transport-trial/report.py research/prospective-audit/transport-trial/evidence
python -I -B research/prospective-audit/external-tasks/verify.py
```

A new physical run requires the archived external-task source directory, its primary packets and candidate arrays, and the original qeval interpreter and source as specified in the release workload. Set `$work`, `$qevalPython` and `$qevalSource` to those local inputs, and `$out` to a new output directory. Run the collector with current working sources matching the registered Git object.

```powershell
& $qevalPython -B research/prospective-audit/transport-trial/trial.py --work $work --qeval-source $qevalSource --out $out --registration c5dda52aeaf92c1545b6d8c401767b98144d2323
python -I -B research/prospective-audit/transport-trial/report.py $out
```

On Windows an optional observer can attach to the numerical worker's PID and sample aggregate host CPU and the worker's share in fifteen-second windows. This supplemental log begins after the first completed batches. The timing protocol and analysis do not condition on host load. [Observer](host_load.py) · [Host and object inventory](evidence/machine.json) · [Host-load samples](evidence/host-load.jsonl)

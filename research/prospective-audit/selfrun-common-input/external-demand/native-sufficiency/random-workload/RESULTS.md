# Random count caches on the 64-position Qwen3.5-4B panel

Each contrast is the mean KLD of the first file minus the second, in nats per scored position. A positive contrast selects the second file. The reference averages the archived binary64 scalar row KLDs exactly.

| Matched pair | Machine contrast | Expected minus machine | Conditional SD | First physical | Nearest physical |
|---|---:|---:|---:|---:|---:|
| target / naive | +0.000292364318 | +1.2592e-08 | 5.0652e-06 | +0.000292378326 | +0.000246968745 |
| target-B / bartowski | -0.00342874453 | +7.989e-09 | 4.7886e-06 | -0.00342796661 | -0.00346039497 |
| target-U / unsloth | -0.00378857341 | -3.6125e-08 | 5.0225e-06 | -0.00378840709 | -0.00385624216 |

The 128 writer draws reuse the same realization across the six files. Each pair's conditional standard deviation follows from its exact dyadic rounding probabilities. Tied estimates select the first file.

| Matched pair | Mean signed error | Mean absolute error | Maximum absolute error | Strict flips | Ties | Regret > 0.0001 |
|---|---:|---:|---:|---:|---:|---:|
| target / naive | +4.876e-07 | 3.5821e-06 | 1.3925e-05 | 0/128 | 0/128 | 0/128 |
| target-B / bartowski | +3.4683e-07 | 3.825e-06 | 1.3167e-05 | 0/128 | 0/128 | 0/128 |
| target-U / unsloth | +3.0622e-07 | 4.0364e-06 | 1.0612e-05 | 0/128 | 0/128 | 0/128 |

## Physical records

| Writer | Bytes | SHA-256 |
|---|---:|---|
| stochastic.rwc | 243,836 | `53cabeac33ded04679dbcd0c6cc12416cc3abeb0fc1cbba6f73ce613e384cc97` |
| nearest.rwc | 194,194 | `ee18123ba886d35e822c31cd630b310062c4bf96e77f213df66b8655bdbb3b59` |

The existing effective native record uses 1,538,504 bytes on these rows and preserves the reference score. The two count files support approximate fixed-menu comparisons with the recorded scalar arithmetic.

The panel has 16 fixed chunks and 64 positions. The 128 draws address writer variability conditional on these logits. They do not add corpus positions. The public identity of the seed makes the replay reproducible. A private-coin guarantee for a fixed candidate menu assumes that the menu is independent of the coins.

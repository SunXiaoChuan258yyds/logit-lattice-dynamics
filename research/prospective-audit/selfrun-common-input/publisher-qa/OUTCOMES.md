# Publisher QA outcomes

The panel contains 48 titles, one question per title, eight evaluated model files and two complete publisher menus. Each teacher and candidate produced a raw greedy answer for every title.

| Family | Publisher | Mean KL | First-token NLL | Whole-answer NLL | NLL/token | EM (%) | F1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| smol360 | teacher | 0.000000 | 6.8011 | 7.8846 | 1.5078 | 2.08 | 9.46 |
| smol360 | bartowski | 0.133783 | 7.4034 | 8.5580 | 1.6366 | 0.00 | 7.55 |
| smol360 | mradermacher | 0.974476 | 10.3470 | 11.4621 | 2.1920 | 0.00 | 1.35 |
| smol360 | quantfactory | 0.327278 | 7.5352 | 8.5279 | 1.6308 | 4.17 | 9.33 |
| lfm350 | teacher | 0.000000 | 11.9527 | 29.2988 | 5.7168 | 0.00 | 1.02 |
| lfm350 | bartowski | 0.632376 | 11.6630 | 27.9938 | 5.4622 | 0.00 | 1.41 |
| lfm350 | mradermacher | 0.545759 | 11.7306 | 28.9463 | 5.6481 | 0.00 | 1.59 |
| lfm350 | quantfactory | 1.164609 | 11.7730 | 30.6071 | 5.9721 | 0.00 | 0.00 |

| Family | Bits | Native / qeval bytes | Midpoint | qeval | Paired native | Separate native | Sparse common offset | Sparse AVX2 |
|---|---:|---:|---|---|---|---|---|---|
| smol360 | 4 | 1,182,144 / 1,181,952 | bartowski (qualifies) | bartowski (qualifies) | bartowski (qualifies) | abstain | bartowski (qualifies) | bartowski (qualifies) |
| smol360 | 8 | 2,361,792 / 2,361,600 | bartowski (qualifies) | bartowski (qualifies) | bartowski (qualifies) | bartowski (qualifies) | bartowski (qualifies) | bartowski (qualifies) |
| lfm350 | 4 | 1,575,360 / 1,575,360 | mradermacher (qualifies) | mradermacher (qualifies) | abstain | abstain | abstain | mradermacher (qualifies) |
| lfm350 | 8 | 3,148,224 / 3,147,840 | mradermacher (qualifies) | mradermacher (qualifies) | mradermacher (qualifies) | abstain | mradermacher (qualifies) | mradermacher (qualifies) |

The registered primary tolerance is 0.0001 nat. Whole-answer NLL averages the unnormalized sequence sums over titles. NLL/token divides total NLL by the total number of first-gold tokens. EM and F1 maximize over all gold answers for each question.

- For smol360, the dense KL winner set is bartowski and the greedy F1 winner set is quantfactory. The three publishers produced 35–46 blank answers among the 48 fixed prompts.
  F1 difference (quantfactory minus bartowski): 1.78 percentage points, paired-title 95% interval [-4.75, 9.15].
- For lfm350, the dense KL winner set is mradermacher and the greedy F1 winner set is mradermacher. The three publishers produced 6–14 blank answers among the 48 fixed prompts.

The two eight-bit point rules made 4/4 qualifying choices. The paired native rule certified 2/2 eight-bit menus.

The fixed development sample is public. The 10,000 paired-title resamples quantify panel sensitivity. Mean scores, all publisher-pair contrasts and their percentile intervals are in [results.json](results.json). Original answers and individual token losses are in [rows-results.json](rows-results.json).

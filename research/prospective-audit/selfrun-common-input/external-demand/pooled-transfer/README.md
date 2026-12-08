# Reproduce the one-file transport decision

The main numerical reconstruction requires Python's standard library only, the three committed compressed score ledgers and the JSON receipts in this folder. No new model download is required.

```powershell
python -I -S pooled_results.py
python -I -S verify_pooled.py
python -I -S render_pooled.py
```

`sample.json` records each selected window and scored position, the literal OS draw words and every immutable upstream file identity. The preceding registered coordinate seed is reused so that the target frame was fixed on all eligible windows before sampling. The sixteen earlier source windows and sixteen immediately preceding test windows were removed in full. The prior experiment's sampled mean and its conditional count interval motivated a global choice; neither describes the spread of future window losses. This follow-up uses an independent simple random sample of 32 from the other 354 eligible windows.

The target in a block is the equal-weight mean of 32 native scalars. Every candidate uses the same token vector, target IDs and positions. The overall fixed-file choice minimizes the equally weighted mean of these block means. Regret against this single optimum and mean regret against 32 separately chosen block-local winners answer different questions. The approximate 95% interval uses the usual finite-population variance estimate `(1−32/354)s²/32`; the critical value comes from deterministic inversion of the Student density using the substitution `t=sqrt(df)*tan(theta)`. The exact 95% interval counts material positive blocks by inverting two hypergeometric tails over the integer population total.

The three per-candidate `*-rows.json.gz` files retain all twelve little-endian binary64 row metrics as round-trippable JSON numbers and a SHA-256 of each complete in-memory float32 logit vector. The native public source lies in `raw/segments/` as independently reversible `.z` ranges. A leading N selects ordinary DEFLATE, and P selects DEFLATE following a reversible split into the two byte planes of the source's 16-bit words. Running `python -B pooled_fetch.py` verifies a locally available native panel against its recorded compressed and original hashes. A checkout without these retained native inputs requires fetching the recorded ranges first. Candidate reruns use the preceding project’s b13032 Windows CPU DLL and the three already verified GGUF files documented in sample.json. Run `python -B pooled_forward.py` to produce missing candidate score records. A completed model's row ledger is only verified by that command. The verification program independently checks sample membership and recomputes all reported native comparisons without a runtime DLL.

The scored run used the forward implementation at `882cc2d`. The later optional `python -B pooled_forward.py --verify-forward unsloth` repeats one complete candidate and compares each originally archived native scalar and full-vector hash, while retaining the original timings. Omit the candidate name to check all three. The same physical ranges can be reacquired into an empty local range directory using `python -B pooled_fetch.py`, which checks every recovered native and encoded payload against the frozen source receipt.

Public model and corpus identities come from [the April reference release](https://huggingface.co/eaddario/Qwen3.5-4B-GGUF), [the October roster](../sources/maker-menus.json), and [the native public log audit](../sources/native-log-check.json). The registered prediction and competing cost-free score estimates appear in [the prospective protocol](PROTOCOL.md).

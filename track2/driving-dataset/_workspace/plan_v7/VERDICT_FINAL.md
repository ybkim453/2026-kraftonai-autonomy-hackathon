<!-- generated 2026-10-28T13:37:28Z UTC (2026-10-28 22:37 KST); RULE_PREREG sha256 501d61583295b862012a3bf0b6f2c4d1791ff7671c1f41190955140e787c3c49 (checked before and after) -->
# v7 paired comparison (nominal sim21 alpha 0, dev + final, 128 keys; rule: plan_v7/RULE_PREREG.md)

baseline: submission + v3fresh = 6 runs per key; candidates: seeds 0-5, verdict only with 6 runs
CI: paired bootstrap over the 128 keys (10,000, rng 0); exploratory, conditional on episode resampling. Several candidates against the same baseline (no multiplicity correction).

| tag | runs (seeds) | mean | delta | median | 95 % CI | delta dev | delta final | run means | early d8/d13/d18/offset/other (sum) | d8 per run | d18 per run | final 24/31/42 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 6 (0-2 x 2) | 91.87 | +0.000 | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | 91.33, 91.82, 92.48, 91.86, 92.81, 90.93 | 17/0/2/1/0 | 2.833 | 0.333 | xxHxHx xxxxHx xxHxxx |
| submission_noisy_k010 | 6 (0,1,2,3,4,5) | 92.52 | +0.652 | +0.801 | [-0.043, +1.339] | +0.760 | +0.545 | 93.81, 92.86, 92.74, 91.30, 93.01, 91.41 | 16/1/1/3/0 | 2.667 | 0.167 | HHxxxH xxxHxx HHxxxx |
| submission_noisy_k010_f050 | 6 (0,1,2,3,4,5) | 93.03 | +1.166 | +0.884 | [+0.233, +2.069] | +0.883 | +1.449 | 93.27, 92.98, 93.56, 92.11, 92.65, 93.63 | 16/0/0/2/0 | 2.667 | 0.000 | HxxxHH xxxxxx HxxHxx |
| submission_noisy_k010_cb | 6 (0,1,2,3,4,5) | 92.44 | +0.567 | +0.881 | [-0.513, +1.590] | +0.399 | +0.735 | 92.66, 94.22, 93.40, 92.66, 89.35, 92.31 | 26/0/0/1/0 | 4.333 | 0.000 | HHHxxx xxxxxx xHxxxx |

baseline early per run: d8 2.833, d18 0.333

submission_noisy_k010: delta +0.652 > 0 True; CI low -0.043 > 0 False; d8/run 2.667 <= 2.833 True; d18/run 0.167 <= 0.333 True -> not eligible
submission_noisy_k010_f050: delta +1.166 > 0 True; CI low +0.233 > 0 True; d8/run 2.667 <= 2.833 True; d18/run 0.000 <= 0.333 True -> ELIGIBLE
submission_noisy_k010_cb: delta +0.567 > 0 True; CI low -0.513 > 0 False; d8/run 4.333 <= 2.833 False; d18/run 0.000 <= 0.333 True -> not eligible

reference (not used in the verdict): submission_noisy_k010_f050 - submission_noisy_k010 (6 vs 6 runs) delta +0.514 CI [-0.302, +1.378]; d8/run 2.667 vs 2.667
reference (not used in the verdict): submission_noisy_k010_cb - submission_noisy_k010 (6 vs 6 runs) delta -0.085 CI [-1.017, +0.834]; d8/run 4.333 vs 2.667

eligible (delta order): submission_noisy_k010_f050 +1.166
SUBMIT_0230: submission_noisy_k010_f050  (largest-delta eligible 6-run candidate)
SUBMIT_1016: NONE  (no other eligible candidate above the 02:30 candidate's 6-run delta +1.166)
exit 0

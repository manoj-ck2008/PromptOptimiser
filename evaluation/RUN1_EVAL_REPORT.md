# Run 1 Verified Evaluation Report (`1.7b-bf16-rslora-v3-e2-s42`)

**Artifact:** [1.7b-bf16-rslora-v3-e2-s42-summary.zip](../training_lab/output_model_posttraining/1.7b-bf16-rslora-v3-e2-s42-summary.zip) (`SHA-256: 3c0b29830548266311c58e37db595f61c4df37332635b804c3fb04f0dc9d8815`, `export/SHA256SUMS` verified `True`)  
**Baseline reference:** [colab_baseline_manifest.json](colab_baseline_manifest.json) (re-scored with the exact same `training_lab/verifier.py` semantic verifier)  
**Data provenance:** 100% synthetic splits generated from `training_lab/synthesize.py` + `training_lab/corpus_v3.py` (`41,366` training rows, `0` eval overlap, zero personal/private chat rows). Sealed `test` split remained untouched (`allow_sealed_test=False`).

## 1. Training Configuration & Measured Compute

| Setting | Observed Value |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`) |
| Method & precision | `bf16` rsLoRA (`r=32`, `alpha=64`, `dropout=0.05`, `lr=1.5e-4`, `neftune=5.0`) |
| GPU & kernels | NVIDIA L4 (`22.0 GiB`), `adamw_torch_fused`, Liger-Kernel Qwen3 (`ok`), `grad_ckpt=False` |
| Batch geometry | `microbatch=4`, `grad_accum=8`, `effective_batch=32`, `eval_batch_size=32` |
| Measured throughput | `1,517.6 tok/s` (pre-run calibration), actual runtime `15,142.6 s` (`4.21 h` vs `4.80 h` estimate) |
| Peak allocated VRAM | `10.59 GiB` (`11,370,015,744 B`) |
| Best checkpoint | `checkpoint-1292` (end of Epoch 1.0, `eval_loss = 6.29e-6`; Epoch 2 did not beat Epoch 1) |
| Reload parity (canary) | `8/8` exact greedy matches (`0` diffs, `strict_in_memory_vs_reloaded`) |
| Interactive `batch=1` latency (L4 `bf16` eager) | `p50 = 2,262.7 ms`, `p95 = 3,779.7 ms`, `p99 = 3,886.9 ms` |

## 2. Quantitative Scoreboard vs. Pilot Baseline

| Benchmark & Metric | Old Pilot (`1.7B NF4`, `2k` v2.1) | **Run 1 (`1.7B bf16 rsLoRA`, `41k` v3)** | Delta |
|---|---:|---:|---:|
| `DEV-128` Action Accuracy (exact same 128 rows) | `79.7%` (`102/128`) | **`100.0%` (`128/128`)** | `+20.3 pts` |
| `DEV-128` Semantic Pass | `78.1%` (`100/128`) | **`100.0%` (`128/128`)** | `+21.9 pts` |
| `DEV-128` Matched Quads (all 4 right) | `7.7%` (`1/13`) | **`100.0%` (`13/13`)** | `+92.3 pts` |
| `DEV-512` Full Dev Eval (`512` rows, `54` quads) | not run | **`100.0%` (`512/512` exact JSON, `54/54` quads)** | `0` failures |
| `CHALLENGE-24` Action Accuracy (out-of-distribution) | `70.8%` (`17/24`) | **`83.3%` (`20/24`)** | `+12.5 pts` |
| `CHALLENGE-24` Checklist Proxy | `33.3%` (`8/24`) | **`54.2%` (`13/24`)** | `+20.8 pts` |
| `CHALLENGE-24` Semantic Pass | `41.7%` (`10/24`) | **`66.7%` (`16/24`)** | `+25.0 pts` |
| `CHALLENGE-24` `ask` Recall | `20.0%` (`1/5`) | **`60.0%` (`3/5`)** | `3.0x` |
| `CHALLENGE-24` Lock Recall | `63.4%` | **`75.6%`** | `+12.2 pts` |

## 3. Verified OOD Fixes on `CHALLENGE-24`

All 5 headline intent failures from the NF4 pilot were resolved:
1. **Scope restriction (`#09`):** `"Standardize naming only under \`src/ui\`. Leave the rest of the tree unchanged."`
2. **Optionality (`#20`, `#21`):** `"A diagram is optional."` and `"Adding SVG is a possible later option."`
3. **Option resolution (`#18`):** `"Split the report by region. Do not touch the API."`
4. **Unavailable local attachment (`#12`):** `{"action":"ask","text":"Can you include chart.png for the recipient?"}`
5. **Telugu-English code-mix (`#05`, `తర్వాతది మాత్రమే, no changes to the existing code`):** `"Explain only the stack in C. Leave the existing code unchanged."` (exact gold match)

Additional OOD wins over pilot: `#10` (file treated as data), `#22` (contextual `"next"`), `#23` (self-contradictory constraint -> exact gold `ask`), `#24` (missing 3rd option -> grounded `ask`).

## 4. Known Remaining Weaknesses (Honest Failure Audit)

The 8 remaining `CHALLENGE-24` semantic misses are documented openly for future iterations (no retraining performed yet; shipping this working v1 specialist first):
- **Wrong action (4):** `#03` (`"next"` with empty history -> predicted `mode_exit` instead of `ask`), `#11` (`may.csv` vs `june.csv` -> guessed `June.csv` and leaked boilerplate `"Leave the recipient's email address unchanged"`), `#14` (conversational opt-out `"dont optimise this. i want an actual review from you"` missed `mode_exit`), `#19` (25-sentence multi-constraint wildlife survey triggered false `ask`).
- **Draft wording defects (4):** `#06` (ignored file prompt injection cleanly, but kept `"the attached letter"` instead of naming `letter.pdf`), `#07` (dropped `"only"`), `#16` (referenced rejected assistant idea in `"Do not include a server rewrite"`), `#17` (cross-unit update `4 minute -> 90 seconds` kept both durations).

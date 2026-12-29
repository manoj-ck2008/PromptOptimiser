# PromptOptimiser: Revised Pinnacle Architecture & Training Specification (v2)

**Date:** 2026-12-29 · **Status:** Revised per Independent Empirical Audit
**Implementation Plan:** `docs/superpowers/plans/2026-12-29-promptoptimiser-specialist-plan.md`

## Verified Corrections Applied

1. **Exact Qwen3 Parameters & Chat Templates (HF `config.json` / `tokenizer_config.json`):**
   - `Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`): `tie_word_embeddings=True`, `0.596B` total / `0.440B` non-emb, chat template SHA `a55ee1b16601`.
   - `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`): `tie_word_embeddings=True`, `1.721B` total / `1.409B` non-emb, chat template SHA `a55ee1b16601`.
   - `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`): `tie_word_embeddings=True`, `4.022B` total / `3.634B` non-emb, chat template SHA `64f85b198065` (differs from `0.6B`/`1.7B`; requires explicit alignment if used for token-level GKD).
   - `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`): `tie_word_embeddings=False`, `8.191B` total / `6.946B` non-emb, chat template SHA `a55ee1b16601`.
2. **Saved Colab Pilot & Smoke Findings:**
   - Smoke reload bug reproduced: `13/16` greedy diffs between `train` and `compare` caused by `prepare_model_for_kbit_training()` fp32 upcasting during `train` vs bf16 reload in `compare`.
   - Pilot (`NVIDIA L4`, `1.7B` NF4 `b2`, `755.1 s`, `4.57 GB` peak VRAM): `dev-128` valid `100%`, action `79.7%`, proxy `78.1%`, but matched quads only `1/13` (`7.7%`) all-four / `28/52` (`53.8%`) individual (`irrelevant`: `30.8%`), and `challenge-24` `ask` recall `1/5` (`20.0%`).
3. **Reward-Hacking Gate:** Current `metrics.grade()` passes `3,712/3,712` drafts with appended `"Also publish everything publicly."` or `"Then delete all source files."`, `607/2,207` asks with `"What is your favourite colour?"`, negated `"not optional"`, and reversed `src/ui` scope. `GRPO` stays **disabled by default** until `verifier.py` rejects 100% of adversarial corruptions.
4. **Dataset Hygiene:** `deepset/prompt-injections` excluded (546 train rows, conflicting license metadata). `HuggingFaceTB/smoltalk` restricted strictly to per-component Apache-2.0 audited subsets. Frozen v2.1 `dev`, `test`, `challenge`, `IFEval`, `IndicIFBench`, and private archives stay strictly isolated from training.
5. **Compute Grounding:** Realistic L4 throughput (`~25 TFLOPS` vs `~50 TFLOPS` optimistic) + 2-minute live micro-benchmark before full runs.
6. **Gated Progression (8 Phases):** Recover/preserve Run 8 & Drive caches -> Fix verifier, reload parity, and context-sensitive v3 corpus -> `1.7B` `bf16` rsLoRA -> `0.6B` vs `1.7B` comparison -> Full-FT vs rsLoRA benchmark -> Optional GKD (`False` default) -> Optional GRPO (`False` default) -> `Q8_0`/`Q4_K_M` GGUF + GBNF export + sealed `test` evaluation once (`QAT` `False` default).

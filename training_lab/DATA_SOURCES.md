# External data for the prompt editor

**Start with the generated splits.** Use external examples to find failures the generator misses. The four optional sources below are isolated research references. This kit does not train on them or distribute their rows. No dataset card establishes that an individual accepted an exact rewrite.

## Four sources the lab can stage

The linked revisions match the full commit IDs in [external.py](external.py). License descriptions summarize the publishers' notices. Recheck terms for the intended use, including upstream material, before changing these roles.

| Key and source | Provenance and terms | How to use it |
|---|---|---|
| `constraints` · [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/raw/main/README.md) · [revision](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/commit/d4fb9016060e319f126a0546acb8e9238ac1c2f2) | Hugging Face's synthetic Smol-Constraints component contains about 36,000 examples. The authors specify Apache-2.0 for this component. Other components have their own terms. | Inspect only the first user message. Catalogue combinations of word counts, required terms and format restrictions. Have reviewers author fresh tasks. Do not use task answers as rewrites. |
| `recap` · [RECAP](https://huggingface.co/datasets/megagonlabs/recap) · [revision](https://huggingface.co/datasets/megagonlabs/recap/commit/0a4bbdeb13e68b0bd2d38bbebdef8165e7ba3954) | Megagon Labs' [planning benchmark](https://aclanthology.org/2026.findings-eacl.105/) includes evolving goals and ambiguity. The card identifies modified Tell Me More material and restricts distribution of underlying datasets. Share links only. | Give the editor turns through the last user message. In fresh, isolated sessions compare the next agent's plans with and without a rewrite. Check missed goals and superseded requirements. Keep IN3 in the same provenance group. |
| `ifeval` · [IFEval](https://huggingface.co/datasets/google/IFEval/raw/main/README.md) · [revision](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) | Google's 541 English prompts include machine-checkable constraints. The card lists Apache-2.0. Keep this benchmark for evaluation. | Give the editor only the prompt. Send the original and the rewrite separately to the same frozen recipient. Run [Google's checks](https://github.com/google-research/google-research/tree/master/instruction_following_eval) on each **answer** against the original prompt. Report newly broken constraints, recoveries and unchanged failures. |
| `bpo` · [BPO](https://huggingface.co/datasets/zai-org/BPO/raw/main/README.md) · [revision](https://huggingface.co/datasets/zai-org/BPO/commit/cafa8b3e628f50981df485acee4801fe601264d8) | The card lists Apache-2.0 and 14,395 pairs across splits. The authors used GPT-3.5 Turbo to produce rewrites from several feedback datasets and describe manual review. Check upstream terms separately. | The loader reads only the training file. Hide the proposed rewrite until the editor has answered. Blindly compare scope changes, unsupported details and retained constraints. Allow a tie or rejection of both. |

## Three additions for gaps in the synthetic set

These are research leads, separate from the four supported keys. No downloader or benchmark score is implied.

1. **Clarification priority.** [Tell Me More / IN3](https://github.com/thunlp/Tell_Me_More) starts from human seeds, expands them with a model, and uses human annotations assisted by GPT-4. The repository displays Apache-2.0. Use the distinction between necessary and optional details to design tests for asking too many questions. Because RECAP derives from this work, results from the two can overlap.
2. **Ambiguous references.** [CLAMBER](https://github.com/zt991211/CLAMBER) provides a taxonomy of ambiguity, suggested questions and a binary clarification flag. I could not verify a dataset reuse license on the repository page. Use the taxonomy as a design reference only. Write new examples with the same final turn but different prior facts. Test whether the question resolves the decisive ambiguity.
3. **Telugu and English.** [AI4Bharat IndicIFBench](https://huggingface.co/datasets/ai4bharat/IndicIFBench) translates IFBench into 14 languages, with native-speaker review and 246 Telugu prompts. The card lists ODC-BY-1.0 and identifies research and educational use under Ai2 guidance. Group translations by original key. Score Telugu script separately from independently authored Romanized Telugu-English cases. The translated benchmark does not establish code-switching quality.

## Safe staging and measurement

From the lab directory, use the dependencies in [README.md](README.md) or select one notebook source at a time. Review a small sample before expanding.

```text
python external.py ifeval --limit 25
python external.py constraints --limit 25
python external.py recap --limit 25
python external.py bpo --limit 25
```

- The limit counts retained rows. The source file can still download in full. Inspect the staging manifest for revision, source-file SHA-256, purpose and filtered count. Filtering and deduplication can change the distribution. Report this as a subset experiment, never an official benchmark score.
- Keep staging and the Hugging Face cache outside public outputs. Do not upload your project root. Treat records as untrusted text and check for sensitive content by hand. Keep labels, check parameters, file names and candidate answers out of editor input.
- Group overlaps by source and task before evaluating. The loader's message deduplication within one import cannot establish independent test families. Separate development examples used to diagnose problems from a future locked test.
- Record source revision, sampled indices, removal reasons, model and decoding settings, task counts and any failed generations. Flag invalid or missing outputs. The existing training loader stays synthetic-only.

## Source verification log

The literature and metadata review used ten public web requests. Requests 1 to 3 checked four dataset cards, their raw READMEs, the RECAP tree and the ACL paper. The RECAP raw view was unavailable, so its rendered notice was used. Requests 4 to 6 searched for Indic instruction following, IN3 and CLAMBER, then checked repositories and publisher cards. Requests 7 to 9 compared the four pinned revisions with official trees and commit links. Three pinned tree views were unavailable and resolved through the main file listings and their full commit links. The rendered IndicIFBench card supplied its license. Request 10 checked BPO field provenance, Google's evaluator and RECAP's notice. Four of four metadata pins matched. This review did not download dataset payloads, execute adapters or authorize reuse.

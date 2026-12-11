# Thesis results record

This page records the numerical results reported in *Comparative Evaluation of Parameter-Efficient Fine-Tuned Large Language Models for Indian Immigration and Consular Question Answering* (Piyush Pratap Singh and Veerpratap Singh Tomar, November 2026). The figures have been checked against six local `summary.json` files for the [presentation site](https://indian-emigration-llm-research.silkenbay32.chatgpt.site); this is not an independent rerun of inference or scoring.

## Scope and provenance

The report describes LoRA adaptation of six models using 30,324 cleaned question–answer pairs and evaluation on 3,030 held-out examples per model (18,180 predictions). **The project owner has confirmed that the underlying dataset was scraped entirely from Reddit and then cleaned/preprocessed.** The report's description of seven separate acquisition sources, including direct USCIS/DOS material, conflicts with that account. Accordingly, this repository treats the seven values in the CSV's `source` column as **thematic category labels**, not verified acquisition origins. The thesis wording should be corrected before using it as a provenance statement in a paper.

The local `Upload/final_{phi,mistral,granite,gemma,qwen,yi}/` folders contain a `summary.json`, `predictions.csv`, and `evaluation_raw.csv` for each model. We checked that each prediction file has 3,030 unique test IDs, that its evaluation file contains the same IDs, and that all six prediction files have the same ordered IDs, questions, reference answers, category labels, and group IDs. The reported aggregate BLEU, ROUGE-1 F1, raw BERTScore F1, and throughput agree with the six summaries at the displayed precision. These files are kept out of the public repository pending privacy and redistribution review. The public repository still lacks a full split manifest, scoring code, and complete training logs, so independent end-to-end reproduction remains unavailable. The three GGUF files are a separate interactive prototype; the table below is not measured GGUF or Colab performance.

The attached `Upload/indian_emigration_qa_preprocessed.csv` contains all 3,030 test question/reference/category triples. The older local `indian_emigration_qa_purified.csv` differs in 8,690 exact rows and contains only 2,164 of those test triples. Both have 30,324 rows and the same seven category totals; the older file must not be treated as the benchmark snapshot. Neither file is published.

## Reported evaluation protocol

- Validation-selected LoRA checkpoints; 3,030 stratified held-out test prompts per model.
- Greedy decoding: `do_sample=False`, one beam, repetition penalty `1.0`, maximum 512 new tokens, random seed `20260926`. Batch sizes varied by model.
- Corpus SacreBLEU with 13a tokenization, ROUGE-1/2/Lsum, and RoBERTa-large BERTScore. The report specifies `sacrebleu 2.5.1`, `rouge_score 0.1.2`, and `bert_score 0.3.12`.
- Reported throughput comes from the thesis GPU environment and cannot be used to predict the Colab demo's response time.

## Six-model comparison

| Model | Parameters | Corpus BLEU | ROUGE-1 F1 | ROUGE-Lsum F1 | Raw BERTScore F1 | Rescaled BERTScore F1 | Examples/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phi-2 | 2.7B | 5.15 | 0.2921 | 0.2550 | 0.8600 | 0.1707 | 1.657 |
| Mistral 7B Instruct v0.3 | 7.2B | **12.06** | **0.3320** | 0.2603 | 0.8637 | 0.1926 | **3.186** |
| Granite 3.3 8B Instruct | 8.0B | 9.65 | 0.3014 | 0.2434 | 0.8541 | 0.1355 | 1.975 |
| Gemma 3 12B IT | 12.2B | 8.45 | 0.3245 | 0.2756 | **0.8716** | **0.2393** | 0.311 |
| Qwen3 14B | 14.8B | 9.61 | 0.3194 | 0.2616 | 0.8435 | 0.0727 | 1.296 |
| Yi 1.5 34B Chat | 34.4B | 8.43 | 0.3200 | **0.2786** | 0.8708 | 0.2342 | 0.317 |

The report also gives Yi the highest ROUGE-Lsum F1 (0.2786). These scores compare predictions with reference answers. They do **not** establish current regulatory correctness, generalization to unseen situations, or an improvement over untuned base models. In particular, the report notes that Mistral frequently echoes prompt text, which can increase n-gram overlap.

## Main conclusion and model choice

The thesis recommends **Mistral 7B for a low-latency interactive prototype**: it has the highest corpus BLEU (12.06), ROUGE-1 F1 (0.3320), and measured HPC throughput (3.186 answers/s). This is a practical trade-off, not a universal best-model claim. Its 42.94% prompt-prefix echo rate requires cleanup and may inflate lexical overlap. **Gemma 3 12B leads semantic similarity** (raw BERTScore F1 0.8716) with no role-marker leakage in the reported audit, but ran at 0.311 answers/s. **Yi 1.5 34B leads structural overlap** (ROUGE-Lsum F1 0.2786), while its size and 26.44% token-cap truncation make it less convenient for resource-limited deployment. Similarity scores do not establish factual legal correctness.

The project was inspired by Barandoni et al., [“Automating customer needs analysis: A comparative study of large language models in the travel industry”](https://doi.org/10.1016/j.compind.2026.104448), *Computers in Industry* 176 (2026), 104448. That paper compares models on travel-text customer-needs analysis using BLEU, ROUGE, and BERTScore, including proprietary systems. Our experiment addresses Reddit-derived Indian emigration Q&A, evaluates six fine-tuned open-weight models, and uses college HPC for training. OpenCode supported development; it was not an evaluated model.

### What each model contributes

| Model | Evidence-based role or lesson |
| --- | --- |
| Mistral 7B | Practical interactive-bot choice: highest BLEU, ROUGE-1 F1, and throughput; prompt echoes require cleanup. |
| Gemma 3 12B | Highest semantic similarity to references; slower inference. |
| Yi 1.5 34B | Highest ROUGE-Lsum F1 and legal-theme BERTScore; size and truncation limit deployment. |
| Qwen3 14B | Reasoning-capable architecture worth a separate thinking-mode test; this benchmark did not establish a reasoning advantage. |
| Granite 8B | Second-fastest measured throughput; heavy role-marker leakage requires post-processing. |
| Phi-2 | Compact size baseline showing weaker lexical overlap and repetition/truncation limits. |

The [official Qwen3-14B model card](https://huggingface.co/Qwen/Qwen3-14B) documents thinking and non-thinking modes. The checked-in [Qwen run configuration](../models_for_drive/qwen3_14b/run_config.json) records `enable_thinking=False`, and the Colab demo also disables it. Qwen's thinking capability is therefore a future experiment, not a measured result of this thesis.

## Theme-level findings

| Theme label | Test examples | Finding reported in Table 4.4 |
| --- | ---: | --- |
| Consular interviews | 2,598 | Gemma has the highest raw BERTScore F1, 0.8688. |
| Legal and regulatory QA | 289 | Yi reaches raw BERTScore F1 of 0.9030; Gemma reaches 0.9029. |
| Community and advisory QA | 143 | Yi reaches raw BERTScore F1 of 0.8652; Phi-2's ROUGE-1 F1 is 0.1121. |

The theme labels describe content, **not independent data origins**. Similarity with an answer in the legal/regulatory theme is not a factual legal validation.

## Reported output-artifact audit

| Model | Prompt-prefix echo | Role-marker leakage | Empty `<think>` tag | 512-token truncation |
| --- | ---: | ---: | ---: | ---: |
| Mistral 7B | 42.94% | 0.17% | 0.00% | 6.83% |
| Granite 8B | 4.16% | 94.42% | 0.00% | 2.64% |
| Qwen3 14B | 3.93% | 86.47% | 93.76% | 6.11% |
| Gemma 3 12B | 0.07% | 0.00% | 0.00% | 22.34% |
| Yi 1.5 34B | 0.00% | 0.03% | 0.00% | 26.44% |
| Phi-2 | 0.10% | 0.00% | 0.00% | 25.97% |

These values are transcribed from thesis Table 5.1. Removing visible role tokens or empty tags can improve display quality, but the metric comparison would need to be rerun after any post-processing. Structural cleanliness is separate from answer correctness.

## Reproducibility work remaining

To make the six-model benchmark independently checkable, archive the exact dataset version and split IDs (including group IDs if group-aware splitting was used), model revisions and selected checkpoints, inference prompts and raw predictions, post-processing rules, evaluation code and library lockfile, and uncertainty calculations. A blind review against dated official guidance is also needed for correctness claims. The thesis itself states that it has no zero-shot base-model or retrieval baseline and no large-scale expert human grading.

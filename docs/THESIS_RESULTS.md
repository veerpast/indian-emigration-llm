# Thesis results record

This page records the numerical results reported in *Comparative Evaluation of Parameter-Efficient Fine-Tuned Large Language Models for Indian Immigration and Consular Question Answering* (Piyush Pratap Singh and Veerpratap Singh Tomar, November 2026). It is a transcription of the report for the [presentation site](https://indian-emigration-llm-research.silkenbay32.chatgpt.site), not a rerun of the experiments.

## Scope and provenance

The report describes LoRA adaptation of six models using 30,324 cleaned question–answer pairs and evaluation on 3,030 held-out examples per model (18,180 predictions). **The project owner has confirmed that the underlying dataset was scraped entirely from Reddit and then cleaned/preprocessed.** The report's description of seven separate acquisition sources, including direct USCIS/DOS material, conflicts with that account. Accordingly, this repository treats the seven values in the CSV's `source` column as **thematic category labels**, not verified acquisition origins. The thesis wording should be corrected before using it as a provenance statement in a paper.

The public repository currently contains configuration evidence and GGUF demo artifacts for **Mistral 7B, Granite 8B, and Qwen3 14B**. It does not contain the six-model split manifest, prediction files, evaluation scripts, or complete training logs. The tables below therefore report the thesis figures without claiming independent reproducibility. The GGUF files are for a separate interactive demonstration; the report's scores should not be presented as measured GGUF or Colab performance.

## Reported evaluation protocol

- Validation-selected LoRA checkpoints; 3,030 stratified held-out test prompts per model.
- Greedy decoding: `do_sample=False`, one beam, repetition penalty `1.0`, maximum 512 new tokens, random seed `20260926`. Batch sizes varied by model.
- Corpus SacreBLEU with 13a tokenization, ROUGE-1/2/Lsum, and RoBERTa-large BERTScore. The report specifies `sacrebleu 2.5.1`, `rouge_score 0.1.2`, and `bert_score 0.3.12`.
- Reported throughput comes from the thesis GPU environment and cannot be used to predict the Colab demo's response time.

## Six-model comparison

| Model | Parameters | Corpus BLEU | ROUGE-1 F1 | Raw BERTScore F1 | Rescaled BERTScore F1 | Examples/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mistral 7B Instruct v0.3 | 7.2B | **12.06** | **0.3320** | 0.8637 | 0.1926 | **3.186** |
| Granite 3.3 8B Instruct | 8.0B | 9.65 | 0.3014 | 0.8541 | 0.1355 | 1.975 |
| Qwen3 14B | 14.8B | 9.61 | 0.3194 | 0.8435 | 0.0727 | 1.296 |
| Gemma 3 12B IT | 12.2B | 8.45 | 0.3245 | **0.8716** | **0.2393** | 0.311 |
| Yi 1.5 34B Chat | 34.4B | 8.43 | 0.3200 | 0.8708 | 0.2342 | 0.317 |
| Phi-2 | 2.7B | 5.15 | 0.2921 | 0.8600 | 0.1707 | 1.657 |

The report also gives Yi the highest ROUGE-Lsum F1 (0.2786). These scores compare predictions with reference answers. They do **not** establish current regulatory correctness, generalization to unseen situations, or an improvement over untuned base models. In particular, the report notes that Mistral frequently echoes prompt text, which can increase n-gram overlap.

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

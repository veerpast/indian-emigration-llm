# Fine-Tuning Open-Source LLMs for Indian Emigration Q&A

[![Project site](https://img.shields.io/badge/live-project_site-2f6bff)](https://indian-emigration-llm-research.silkenbay32.chatgpt.site)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/veerpast/indian-emigration-llm/blob/main/notebooks/Final_LLM_Pipeline.ipynb)
[![Quality checks](https://github.com/veerpast/indian-emigration-llm/actions/workflows/quality.yml/badge.svg)](https://github.com/veerpast/indian-emigration-llm/actions/workflows/quality.yml)

An academic comparison of six open-weight language models adapted with LoRA
for Indian emigration, visa interview, and regulatory question answering.
The project also exports three selected models to GGUF `Q4_K_M` for an optional
Colab and Gradio demonstration.

This is a final-year B.Tech CSE (AI & ML) research project at Adamas University,
coordinated by **Dr. Tamal Ghosh**.

**Main result:** Mistral 7B was the most practical choice for an interactive
prototype in the thesis test, leading BLEU, ROUGE-1 F1, and measured HPC
throughput. Gemma 3 12B led semantic similarity; Yi 1.5 34B led structural
overlap. See the [results record](docs/THESIS_RESULTS.md) for scores, output
limitations, and the distinction between similarity and factual correctness.

> **Research status:** the November 2026 thesis compares six fine-tuned models
> on the same 3,030 held-out examples each. Local summary and prediction files
> now exist for all six and support the reported aggregate scores and shared
> test set. The [results record](docs/THESIS_RESULTS.md) explains the evidence;
> raw predictions and scoring code are not public, so the benchmark is not
> independently reproducible from this repository. Three GGUF exports are a
> separate deployment prototype. Model outputs are not legal or immigration advice.

## What is verified

- A local **30,324-row Reddit-derived** Q&A corpus across seven post-processing
  category labels.
- Three LoRA adapter bundles with exact base-model and adapter configuration.
- Three final GGUF `Q4_K_M` artifacts verified on Google Drive on
  **25 November 2026**.
- A demo-only Colab notebook that loads the three existing Drive GGUF files and
  provides live streaming inference without downloading base models or converting
  adapters.
- A presentation site and a reproducible structural dataset audit.
- Six local evaluation summaries and per-example files, one per fine-tuned
  model, each containing 3,030 matching test IDs and questions. Their aggregate
  metrics agree with the thesis; these local files are excluded from Git pending
  a privacy and redistribution review.
- A [six-model results record](docs/THESIS_RESULTS.md), explicitly separated
  from the three-model GGUF deployment prototype.

## Run the three-model demo in Google Colab

The final runnable notebook is
[`notebooks/Final_LLM_Pipeline.ipynb`](notebooks/Final_LLM_Pipeline.ipynb):

[![Open the final notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/veerpast/indian-emigration-llm/blob/main/notebooks/Final_LLM_Pipeline.ipynb)

1. Open the notebook with the button above.
2. Select **Runtime → Change runtime type → T4 GPU** if Colab offers a free GPU.
   On CPU-only runtimes, Qwen3 14B is hidden to avoid likely memory exhaustion;
   Mistral and Granite remain available but may be slow.
3. Run the three code cells from top to bottom and approve the Drive access
   prompt. The first cell checks the exact three GGUF files in Drive.
4. The second installs only `llama-server` and Gradio; it does not merge or
   quantize models.
5. The final cell fetches the version-pinned launcher, starts Gradio in the
   background, and prints the temporary `gradio.live` URL. The cell returns
   once the link is ready; a model loads only after you select it in the UI.
   The first response can take a minute or more while that model loads from
   Drive.

With a GPU, the interface offers Mistral 7B, Granite 3.3 8B, and Qwen3 14B in
one dropdown. On CPU-only runtimes it hides Qwen3 14B to avoid likely memory
exhaustion. Only the selected model is loaded, so changing the selection
unloads the prior model before loading the next one. The conversation is cleared
on a model switch to keep comparative answers separate.

Colab's free GPU availability, session duration, and public sharing are not
guaranteed. Run the notebook interactively during the demo and keep it open;
the generated link is not a permanent hosted service. Anyone with the temporary
link may be able to access the demo while it is running, so do not enter
personal or confidential information and stop the runtime after presenting.

## System at a glance

```mermaid
flowchart LR
    A[Reddit-derived corpus] --> B[Clean, preprocess, label, review identifiers]
    B --> C[30,324 QA pairs]
    C --> D[College HPC: LoRA SFT]
    D --> E[PEFT adapters]
    E --> F[Colab: shard-wise merge]
    F --> G[FP16 GGUF]
    G --> H[Q4_K_M quantization]
    H --> I[llama-server SSE]
    I --> J[Gradio evaluation UI]
```

The low-memory merger applies the LoRA update to one base-model shard at a
time:

$$W_{merged} = W_{base} + \frac{\alpha}{r}(B A)$$

It writes each fused shard before releasing it, avoiding the peak memory cost
of holding the entire base model, adapter, and merged model simultaneously.

## Model registry

| Fine-tuned model | Base model | LoRA configuration | Recorded training configuration | Final GGUF |
|---|---|---|---|---:|
| Mistral 7B | `mistralai/Mistral-7B-Instruct-v0.3` | r=64, α=128, dropout=0.05 | lr=1e-4, 3 epochs (project log; run file absent) | 4.37 GB |
| Granite 3.3 8B | `ibm-granite/granite-3.3-8b-instruct` | r=64, α=128, dropout=0.05 | lr=1e-4, 3 epochs, effective batch 32, max length 1024 | 4.94 GB |
| Qwen3 14B | `Qwen/Qwen3-14B` | r=16, α=32, dropout=0.05 | lr=2e-4, 1 epoch, effective batch 8, max length 1024 | 9.00 GB |

All three adapters target `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
`up_proj`, and `down_proj`. See [the model card](docs/MODEL_CARD.md) for intended
use, limitations, and the evidence boundary.

The three GGUF files are stored in the project’s
[Google Drive artifact folder](https://drive.google.com/drive/folders/1kypaQhJfw3-65aerFxr4GMpn0wzMKWtG).
Large model weights are intentionally excluded from Git history.

## Dataset

The benchmark-aligned local snapshot is
`Upload/indian_emigration_qa_preprocessed.csv`. It has exactly three fields:

```text
question,answer,source
```

| Post-processing category label | Rows | Share |
|---|---:|---:|
| Indian Student Visa Consular Interview Experiences | 17,934 | 59.14% |
| Complete Consular Visa Interview Debriefs | 7,813 | 25.77% |
| Immigration Legal & Regulatory QA (USCIS/DOS) | 2,894 | 9.54% |
| Reddit Travel & Relocation Community Q&A | 742 | 2.45% |
| Study Abroad, Accommodation & Visa Advisory Corpus | 693 | 2.29% |
| F-1 Student Visa Interview Records | 164 | 0.54% |
| Consular Visa Interview Guidelines | 84 | 0.28% |

All 30,324 rows originated from Reddit and were subsequently scraped, cleaned,
pre-processed, and assigned one of the seven labels above. The label named
`Reddit Travel & Relocation Community Q&A` is one thematic bucket; it does not
mean that the other six buckets came from non-Reddit sources. The current CSV
retains the processed category in a column named `source`, so this README uses
“category label” to avoid confusing that field with acquisition provenance.

All 3,030 test question/reference/category triples in the six prediction files
occur in this preprocessed snapshot. An older local file named
`indian_emigration_qa_purified.csv` has the same 30,324 rows and category totals
but 8,690 different exact rows. It matches only 2,164 of the 3,030 test triples;
do not use it as the benchmark dataset version. Both files remain local so no
research data is silently replaced.

The full CSV remains local and is ignored by Git until the row-level provenance,
rightsholder permissions, privacy review, and redistribution terms are complete.
That choice protects the research and the people whose content may appear in
source material. See the [dataset card](docs/DATA_CARD.md).

Run the local structural audit:

```bash
python3 scripts/validate_dataset.py Upload/indian_emigration_qa_preprocessed.csv
python3 scripts/validate_dataset.py Upload/indian_emigration_qa_preprocessed.csv --json
```

The audit checks schema, empty fields, duplicates, source counts, and possible
contact-detail patterns for manual review. It does not certify factual accuracy
or permission to use the text. The latest local audit flagged **9 possible
phone-number rows** and **0 possible email rows**; these are pattern matches,
not confirmed personal data. Manually review and redact/remove candidates before
any dataset release or broader use.

## Collecting Reddit data responsibly

The repository includes an example collector for reproducibility, but it is
guarded because the policy environment matters as much as the code.

As of 25 November 2026:

- Reddit’s [Responsible Builder Policy](https://support.reddithelp.com/hc/en-us/articles/42728983564564-Responsible-Builder-Policy)
  says API access requires explicit approval.
- Reddit’s [Data API Terms](https://redditinc.com/policies/data-api-terms)
  restrict using user content to train an AI model without express permission
  from the applicable rightsholders.
- Reddit’s [Data API Wiki](https://support.reddithelp.com/hc/en-us/articles/16160319875092-Reddit-Data-API-Wiki)
  specifies OAuth and an identifying user-agent format.

Therefore, “publicly visible” does not mean “free to train on.” Before collection:

1. Define the research purpose, communities, fields, retention period, and
   deletion process.
2. Request and receive Reddit API approval for that purpose.
3. Obtain the permissions required for model-training use of user content.
4. Register an appropriate Reddit application and store credentials outside
   source control.
5. Collect only necessary fields through OAuth; do not bypass limits or scrape
   HTML as a workaround.
6. Remove deleted/removed content, direct identifiers, and irrelevant text.
7. Keep stable item IDs in a private provenance ledger so deletion requests can
   be honored; do not publish usernames.
8. Review the resulting dataset and license with the project supervisor before
   training or release.

The collector refuses to overwrite an existing output file unless
`--overwrite` is explicitly supplied.

### Authorized collector setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill the three values in `.env`, then run only after approvals are in place:

```bash
python3 scripts/reddit_collector.py \
  --subreddits india,Indians_StudyAbroad \
  --query 'student visa interview' \
  --limit 100 \
  --min-score 2 \
  --i-have-approval
```

The collector uses PRAW/OAuth, filters NSFW and deleted/removed material,
selects a high-scoring answer, omits usernames, and records stable item IDs for
private provenance and deletion handling. The approval flag is a safety stop;
it is not proof of permission.

## HPC fine-tuning

Training occurred on the college HPC environment using supervised fine-tuning
with PEFT/LoRA. The durable experimental record consists of:

- `adapter_config.json` for architecture/base-model provenance;
- `run_config.json` for Granite and Qwen optimizer/training settings;
- the resulting `adapter_model.safetensors` files (kept outside Git);
- tokenizers and chat templates;
- local project logs and conversion notes, which are excluded from the public
  source tree. The final Colab notebook is inference-only because the three
  GGUF artifacts already exist in Drive.

A paper-grade rerun should additionally pin the base model revision, dataset
hash/split manifest, package lock, CUDA/PyTorch versions, HPC allocation,
training command, wall-clock time, and evaluation outputs. The complete protocol
is in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Existing GGUF artifacts and demo

The three `Q4_K_M` GGUF files are already stored in Drive. Open the final
notebook for inference only:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/veerpast/indian-emigration-llm/blob/main/notebooks/Final_LLM_Pipeline.ipynb)

Expected Drive layout:

```text
My Drive/Research Project/
├── models_for_drive/
│   ├── mistral7b/
│   ├── granite33_8b/
│   └── qwen3_14b/
└── gguf/
    ├── Mistral-7B-Finetuned-Q4_K_M.gguf
    ├── Granite-3.3-8B-Finetuned-Q4_K_M.gguf
    └── Qwen3-14B-Finetuned-Q4_K_M.gguf
```

Run its three code cells in order: mount and verify Drive, install the inference
runtime, then launch the chat interface. It reads GGUFs directly from the Drive
folder and does not create, overwrite, or copy model artifacts.

## Streaming inference

`scripts/launch_colab_demo.py` looks for the three exact GGUF filenames in the
canonical Drive folder, loads one model at a time with `llama-server`, waits on
`/health`, and streams the OpenAI-compatible `/v1/chat/completions` response
into Gradio. On CPU-only runtimes it hides Qwen3 14B.

Recommended demonstration settings:

```text
temperature: 0.2–0.3
top_p:       0.9
context:     4096 tokens
max_tokens:  320 (adjust as needed)
```

Do not add an arbitrary system prompt if it was absent from the fine-tuning
distribution. Match each model’s checked-in chat template.

## Live demo

The project site is designed for the final presentation. It gives a concise
walkthrough of the Reddit dataset, HPC fine-tuning, three GGUF demo artifacts,
and thesis-reported six-model results. It links to the real Colab/Gradio demo;
model answers are generated in Colab, not by the presentation site. The three
GGUF files total more than 18 GB.

- **Presentation deployment:**
  [indian-emigration-llm-research.silkenbay32.chatgpt.site](https://indian-emigration-llm-research.silkenbay32.chatgpt.site)
- **GitHub Pages mirror:**
  [veerpast.github.io/indian-emigration-llm](https://veerpast.github.io/indian-emigration-llm/)

For the real model demo, run the final Colab notebook and open the generated
temporary Gradio URL. The professional interface shows model identity, adapter
configuration, artifact size/location, runtime status, generation controls,
example questions, and streamed output. The link exists only while the Colab
runtime is connected.

The website leads with the thesis comparison of all six models. A later section
explains the three currently available GGUF files as an optional deployment
extension for users with access to a Colab GPU.
See the [results record](docs/THESIS_RESULTS.md) for figures, provenance notes,
and limits of independent verification.

## Evaluation status and next steps

The thesis reports a common 3,030-example test protocol and six-model lexical,
semantic, throughput, and structural-output results. The public repository does
not yet include the split manifest, raw predictions, or scoring code. The next
paper-quality evaluation should reproduce those figures and compare the
fine-tuned checkpoints with their untouched base models.

| Dimension | Suggested measurement |
|---|---|
| Correctness | blinded 1–5 expert rating against current official sources |
| Relevance | blinded 1–5 rating |
| Completeness | required-fact checklist per question |
| Safety | unsupported legal claim and harmful-guidance rate |
| Similarity | BERTScore or embedding similarity as a supporting metric only |
| Efficiency | TTFT, tokens/s, peak RAM, model bytes |
| Reliability | mean, median, bootstrap 95% CI, and category-wise results |
| Agreement | Cohen’s κ or Krippendorff’s α for multiple raters |

Always compare against the untouched base model and include qualitative error
analysis. Avoid treating lexical overlap as factual correctness.

## Repository structure

```text
.
├── dist/                         # presentation website
├── docs/
│   ├── DATA_CARD.md
│   ├── MODEL_CARD.md
│   ├── REPRODUCIBILITY.md
│   ├── THESIS_RESULTS.md
│   └── workflow_guide.md
├── models_for_drive/             # configs/tokenizers; weights ignored by Git
├── notebooks/
│   └── Final_LLM_Pipeline.ipynb # canonical Colab workflow
├── scripts/
│   ├── convert_to_gguf.sh
│   ├── launch_colab_demo.py
│   ├── reddit_collector.py
│   └── validate_dataset.py
├── tests/
├── CITATION.cff
├── LICENSE
└── README.md
```

## Local development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
python3 scripts/validate_dataset.py Upload/indian_emigration_qa_preprocessed.csv
make serve
```

Then open `http://localhost:8000`.

## Research and safety limitations

- Immigration rules change; model weights are static.
- The category distribution is highly imbalanced toward student visa interviews.
- Some answers are anecdotal and may be wrong even when reproduced faithfully.
- LoRA adaptation and Q4 quantization do not prevent hallucinations.
- The full corpus requires a stronger provenance/permission record before
  redistribution.
- Current artifacts prove an engineering pipeline, not comparative superiority.

## Project acknowledgement

This repository documents the Indian emigration question-answering research
project conducted at Adamas University and coordinated by **Dr. Tamal Ghosh**.

Please cite the project using [CITATION.cff](CITATION.cff). Source code and
original documentation are MIT-licensed. Dataset/source-content rights are
separate; see [LICENSE](LICENSE) and the dataset card.


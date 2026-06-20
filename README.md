# T5 Text-to-Text Demo — Summarization & Translation

> One model. Any NLP task. Just change the prefix.

---

## What This Does

Demonstrates T5's core design idea: every NLP task is a text-to-text problem.
The same `t5-small` model handles summarization, translation, and classification
— no separate task heads, no architecture changes — just a prefix in the input string.

| Task | Input Prefix | Example Output |
|---|---|---|
| Summarization | `summarize:` | 3-sentence summary of a support ticket |
| Translation (FR) | `translate English to French:` | Full sentence in French |
| Translation (DE) | `translate English to German:` | Full sentence in German |

---

## Why Encoder-Decoder for These Tasks

BERT (encoder-only) understands text. GPT (decoder-only) generates text.
T5 (encoder-decoder) does both — and that separation matters:

- The **encoder** reads the full source with bidirectional attention
- The **decoder** generates output token-by-token, using **cross-attention** to reference any part of the encoder's output at each step

For summarization and translation, you need to fully understand the source *before* writing the output. Encoder-decoder makes that clean. Decoder-only (GPT) has to read and write simultaneously — awkward for these tasks.

---

## Demos in `t5_demo.py`

**Demo 1 — Task Prefix Comparison**
Same sentence, three different prefixes → three different outputs from one model.

**Demo 2 — Support Ticket Summarization**
Realistic SaaS scenario: a 150-word angry customer ticket summarized to 2 sentences.
Direct proof-of-concept for customer feedback automation.

**Demo 3 — Translation (EN → FR / DE / RO)**
Cross-attention in action: encoder builds source representation, decoder queries it while generating target language.

**Demo 4 — Tokenization Inspection**
Shows how T5 tokenizes the task prefix alongside the content — the prefix is just tokens, not special metadata. T5 learned during pretraining to treat them as task instructions.

---

## Stack

| Component | Detail |
|---|---|
| Model | `t5-small` (60M params) |
| Library | HuggingFace `transformers` |
| Framework | PyTorch |
| Decoding | Beam search (num_beams=4) |

---

## Run It

```bash
pip install transformers torch sentencepiece
python t5_demo.py
```

`t5-small` (~242MB) downloads automatically on first run.
Runs on CPU — GPU recommended for Day 16+ (BART is 1.6GB).

---

## Client Angle

The support ticket summarization demo (Demo 2) is a direct pitch to SaaS founders:

> *"Your support team reads 500 tickets a day. This model reads each one in 0.3 seconds and outputs a 2-sentence summary — routed by topic, flagged by urgency. No manual triage."*


---


*Building AI/LLM products for SaaS founders — [@Born_TechK](https://twitter.com/Born_TechK) · [LinkedIn](https://linkedin.com/in/krish-manji011)*
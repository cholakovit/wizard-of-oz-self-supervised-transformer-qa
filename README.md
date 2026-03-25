# Wizard of Oz · Self-supervised transformer retrieval + DistilBERT QA

**Train a small PyTorch transformer on *The Wonderful Wizard of Oz* without any QA labels** (chunk-vs-chunk contrastive), then **retrieve** with that encoder and **answer** with **DistilBERT SQuAD** on the merged context — plus the same **who/what definition** heuristics as the other Oz demos when the definitional score is high.

| For GitHub | Copy this |
|------------|-----------|
| **Repository** | [wizard-of-oz-self-supervised-transformer-qa](https://github.com/cholakovit/wizard-of-oz-self-supervised-transformer-qa) |
| **About description** | Self-supervised PyTorch transformer for Oz retrieval + DistilBERT SQuAD QA. Who/what definition shortcut. `build.py` / `ask.py`. |

**Tagline:** **Your** encoder finds the passage; **Hugging Face** pulls the span — no MiniLM, no labeled retrieval training.

---

## What it does

### Training (`build.py`)

Identical idea to *transformer-oz-3*: chunk the book, vocab from chunks only, **self-supervised contrastive** training where each chunk is anchor/positive and **4 random** chunks are negatives (`CONTRASTIVE_EPOCHS=20`, `NUM_NEGATIVES=4`, 2-layer transformer, 2 heads). Saves **`wizard_embeddings.pth`**, **`transformer_model.pth`**, **`transformer_vocab.pth`**.

### Inference (`ask.py`)

1. Embed the question with the **trained** transformer; **cosine** similarity over all chunk vectors.
2. Re-rank with **definition_score** for parsed **who/what** entities; optionally **inject** the best definitional chunk.
3. If **definition score ≥ 5** (`DEF_SCORE_THRESHOLD`): answer = **first sentence** of that chunk.
4. Else: run **`distilbert-base-uncased-distilled-squad`** on `(question, context)`; if the span looks **bad** (`is_bad_qa_answer`), fall back to the **first sentence** of context.

---

## Quick start

```bash
pip install -r requirements.txt
python build.py
python ask.py "Who is Dorothy?"
python ask.py
```

Interactive mode until Ctrl+C. **GPU** speeds up DistilBERT; CPU works with `device=-1` in the pipeline.

---

## Stack

| Layer | Technology |
|-------|------------|
| Retrieval | Custom **TransformerEncoderModel** (PyTorch), trained self-supervised on book chunks |
| QA | **transformers** pipeline · `distilbert-base-uncased-distilled-squad` |

---

## Layout

| File | Role |
|------|------|
| `model.py` | Encoder, vocab, tokenization |
| `build.py` | Train + index chunks |
| `ask.py` | Retrieve, definition rules, QA pipeline |
| `wizard_of_oz.txt` | Source text |

---

## Compared to *transformer-oz-2*

| | *oz-2* (MiniLM + DistilBERT) | *oz-4* (this repo) |
|--|-------------------------------|---------------------|
| Retriever | Pretrained **Sentence-Transformers** | **Self-supervised** transformer you train on the book |
| QA | DistilBERT | Same DistilBERT |
| Training data for retrieval | None | Book text only |

---

## Compared to *transformer-oz-3*

| | *oz-3* | *oz-4* |
|--|--------|--------|
| Training | Same self-supervised build | Same |
| Answer | First sentence only (QA commented out) | DistilBERT span + bad-answer fallback |

---

## License

Add a `LICENSE` file when you publish the repository.

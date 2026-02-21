# Seq2Seq · Bahdanau Attention · Beam Search

> Neural Machine Translation (German → English) with a Bidirectional GRU Encoder, Bahdanau (Additive) Attention, and Beam Search decoding — trained and evaluated on the Multi30k dataset.

---

## Overview

This project implements a complete **Sequence-to-Sequence NMT pipeline** from scratch in PyTorch. Every component — data loading, vocabulary building, model definition, training, inference, and evaluation — lives in a single, thoroughly documented Jupyter Notebook alongside rich visualisations.

| Component | Detail |
|---|---|
| Dataset | `bentrevett/multi30k` (German ↔ English) |
| Encoder | 2-layer Bidirectional GRU |
| Attention | Bahdanau / Additive attention |
| Decoder | 1-layer GRU with context-vector injection |
| Decoding | Greedy Search & Beam Search (k = 3) |
| Evaluation | Corpus BLEU on 500 test sentences |

---

## Results

| Method | BLEU (500 test sentences) |
|---|---|
| Greedy Decoding | 32.15 |
| Beam Search (k = 3) | **33.98** |

---

## Architecture

```
Source (German)
      │
      ▼
┌─────────────┐
│  Embedding  │
└──────┬──────┘
       │
┌──────▼──────────────┐
│  Bidirectional GRU  │  ← Encoder
│  (2 × hidden = 512) │
└──────┬──────────────┘
       │  encoder_outputs  (all timesteps)
       │  hidden           (bridged via Linear → dec_hid)
       ▼
┌──────────────────────────┐
│   Bahdanau Attention     │   α = softmax( V · tanh( W [s_{t-1} ; h_i] ) )
│   → weighted context c_t │
└──────────┬───────────────┘
           │
┌──────────▼───────────────┐
│   GRU Decoder            │  ← input: [emb(y_{t-1}) ; c_t]
│   fc_out: [c_t; s_t; emb]│  ← prediction
└──────────────────────────┘
           │
      Greedy / Beam Search
           │
      Translation (English)
```

---

## Visualisations

The notebook produces four categories of plots, all styled with a dark GitHub theme:

1. **Side-by-side attention heatmaps** — Greedy vs Beam Search, per-cell weight annotations, `plasma` / `viridis` colormaps
2. **Translation comparison card** — colour-coded source / reference / greedy / beam rows
3. **2 × 2 multi-example attention grid** — four test sentences, each with a unique colormap
4. **BLEU bar chart** — glow-halo bars, gradient shimmer, delta badge, annotated best score

### Attention Maps & Translation Comparison

![Attention heatmaps and translation comparison card](Eval.png)

### BLEU Score Comparison

![BLEU bar chart — Greedy vs Beam Search](Eval2.png)

---

## Project Structure

```
.
├── Seq2Seq_Bahdanau_BeamSearch.ipynb   # ← main artifact (all-in-one)
├── model_jupyter.pt                    # trained model weights
├── model.py                            # Encoder / Attention / Decoder / Seq2Seq
├── data_loader.py                      # Vocab, Multi30kDataset, DataLoaders
├── train.py                            # train_epoch, evaluate_epoch, init_weights
├── inference.py                        # greedy & beam translate, display_attention, BLEU
├── main.py                             # end-to-end CLI entrypoint
├── setup.sh                            # one-shot environment setup (uv)
└── .gitignore
```

---

## Quick Start

### 1 — Environment setup

```bash
bash setup.sh
source .venv/bin/activate
```

`setup.sh` creates a `uv` virtual environment, installs PyTorch (CUDA 12.1), and downloads the spaCy language models.

### 2 — Run the notebook (recommended)

Open `Seq2Seq_Bahdanau_BeamSearch.ipynb` in VS Code or JupyterLab and run all cells top-to-bottom.  
Training is skipped automatically if `model_jupyter.pt` already exists.

### 3 — CLI script (optional)

```bash
uv run python main.py
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Model, training, inference |
| `spacy` · `de_core_news_sm` · `en_core_web_sm` | Tokenisation |
| `datasets` (HuggingFace) | Multi30k dataset |
| `nltk` | Corpus BLEU scoring |
| `matplotlib` | All visualisations |
| `tqdm` | Progress bars |
| `numpy` | Array ops |

Install individually:

```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
uv pip install spacy datasets nltk matplotlib tqdm numpy
uv run python -m spacy download de_core_news_sm
uv run python -m spacy download en_core_web_sm
```

---

## Model Hyperparameters

| Hyperparameter | Value |
|---|---|
| Encoder embedding dim | 256 |
| Decoder embedding dim | 256 |
| Encoder hidden dim | 512 |
| Decoder hidden dim | 512 |
| Encoder dropout | 0.5 |
| Decoder dropout | 0.5 |
| Batch size | 32 |
| Epochs | 10 |
| Gradient clip | 1.0 |
| Optimizer | Adam (default lr) |
| Loss | CrossEntropyLoss (pad masked) |

---

## References

- Bahdanau et al. (2015) — [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- Sutskever et al. (2014) — [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)
- [bentrevett/pytorch-seq2seq](https://github.com/bentrevett/pytorch-seq2seq) — tutorial series this project is based on
- [bentrevett/multi30k](https://huggingface.co/datasets/bentrevett/multi30k) — HuggingFace dataset

---

## License

MIT

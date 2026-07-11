# GPT-2 from Scratch — Architecture, Weight Loading & Fine-Tuning

A from-scratch PyTorch implementation of the **GPT-2** architecture, loaded with OpenAI's pretrained weights and fine-tuned for two downstream tasks: **spam classification** and **instruction following**.

The goal of this project was to understand transformer-based language models at the source-code level — not by calling a high-level API, but by building the architecture, tokenization, and training pipeline by hand, then verifying it works by loading real GPT-2 weights into it.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

---

## What this is (and isn't)

This is a **ground-up reimplementation of GPT-2's architecture and training pipeline**, built to learn how the model works internally. The pretrained language-modeling weights themselves come from **OpenAI's public GPT-2 release** — they are loaded into this custom architecture rather than pretrained from scratch. From there, the model is fine-tuned on two tasks using training loops written for this project.

In other words:

- ✅ Architecture — built from scratch (attention, transformer blocks, embeddings, output head)
- ✅ Tokenization & data pipeline — built from scratch (dataset encoding, data loaders, collate functions)
- ✅ Training / fine-tuning loops — built from scratch
- ✅ OpenAI GPT-2 pretrained weights — **loaded into** the custom architecture
- ✅ Fine-tuning — spam classification + instruction following

---

## What I built from scratch

The core of this project is the model and data machinery, implemented without relying on `transformers` or other high-level model libraries:

**Architecture** (`llm-architecture.ipynb`)
- Multi-head self-attention with causal masking
- Transformer blocks (attention + feed-forward, layer norm, residual connections)
- Token and positional embeddings
- The full GPT-2 forward pass and language-modeling output head
- Weight-loading logic that maps OpenAI's pretrained GPT-2 parameters onto this architecture

**Tokenization & data pipeline** (`tokenizer.ipynb`)
- GPT-2 byte-pair-encoding tokenization via **`tiktoken`** for turning raw text into token IDs
- Dataset classes, **data loaders**, and **collate functions** that batch and pad sequences for training

**Training pipeline** (`training.ipynb`)
- A language-modeling training loop: batching, loss computation, and optimization
- The plumbing that later gets reused and adapted for the two fine-tuning tasks

---

## Fine-tuning tasks

### 1. Spam classification (`classification_finetuning.ipynb`)
Adapts the pretrained model for **binary text classification** (spam vs. ham) by replacing the language-modeling head with a classification head and fine-tuning on the **SMS Spam Collection dataset**. Demonstrates how a generative model is repurposed for a discriminative task.

### 2. Instruction fine-tuning (`instruction_finettuning.ipynb`)
Fine-tunes the model to follow instructions, using **~1,000 instruction–response pairs** from Sebastian Raschka's *LLMs-from-scratch* dataset. Covers formatting instruction prompts, masking, and training the model to produce instruction-conditioned responses.

---

## Project structure

```
gpt2/
├── tokenizer.ipynb                # Tokenization + data loaders + collate functions
├── llm-architecture.ipynb          # GPT-2 architecture + OpenAI weight loading
├── training.ipynb                  # Language-modeling training loop
├── classification_finetuning.ipynb # Fine-tuning for spam classification
└── instruction_finettuning.ipynb   # Instruction fine-tuning (~1,000 instructions)
```

> Suggested reading order matches the pipeline: tokenizer → architecture → training → fine-tuning notebooks.

---

## Tech stack

- **Python**, **PyTorch** — model and training
- **tiktoken** — GPT-2 byte-pair encoding
- **NumPy**, **pandas** — data handling
- **Matplotlib** — training/evaluation plots
- **Jupyter Notebook** — experimentation

---

## How to run

Clone the repository:
```bash
git clone https://github.com/mohsinakh/gpt2.git
cd gpt2
```

Install dependencies:
```bash
pip install torch tiktoken numpy pandas matplotlib
```

> Loading OpenAI's original GPT-2 checkpoints may require additional packages (e.g. `tensorflow`, `tqdm`) depending on the download method used in `llm-architecture.ipynb`. The SMS Spam Collection dataset is downloaded within `classification_finetuning.ipynb`.

Open the notebooks in Jupyter and run them in pipeline order:
```bash
jupyter notebook
```
1. `tokenizer.ipynb`
2. `llm-architecture.ipynb`
3. `training.ipynb`
4. `classification_finetuning.ipynb` / `instruction_finettuning.ipynb`

---

## What I took away from this

- How attention, transformer blocks, and embeddings actually fit together in code — not just in a diagram
- How pretrained weights map onto a hand-built architecture, and why the parameter shapes have to line up exactly
- How the same base model is adapted to very different objectives (classification vs. instruction following) by swapping heads and changing the training data and loss
- How the data pipeline — tokenization, batching, collation, padding — is as much a part of "the model working" as the architecture itself

---

## Credits

Built by following and reimplementing concepts from **Sebastian Raschka's** excellent [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), which also provided the instruction-tuning dataset.

---

*Author: [Mohsin Abbas](https://github.com/mohsinakh) · [Portfolio](https://mohsinkhan.online) · [LinkedIn](https://www.linkedin.com/in/mohsin-abbas-7252b126b)*

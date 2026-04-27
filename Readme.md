# GPT-2 From Scratch & Fine-Tuning

This repository contains an end-to-end implementation of the GPT-2 architecture from scratch using PyTorch, along with fine-tuning pipelines for downstream tasks.

---

## 🧠 Overview

This project focuses on building and understanding transformer-based language models by:

- Implementing GPT-2 architecture from scratch
- Training on text datasets
- Fine-tuning for classification and instruction-based tasks
- Exploring tokenizer design and model internals

---

## ⚙️ Features

- 🔹 Custom GPT-2 implementation (Transformer blocks, attention, embeddings)
- 🔹 Tokenizer implementation
- 🔹 Training pipeline for language modeling
- 🔹 Fine-tuning for:
  - Text classification
  - Instruction-based tasks
- 🔹 Modular notebook-based workflow for experimentation

---

## 📂 Project Structure
- tokenizer.ipynb # Tokenization pipeline
- llm-architecture.ipynb # Transformer architecture implementation
- training.ipynb # Model training pipeline
- Classification_finetuning.ipynb # Fine-tuning for classification
- Instruction_finetuning.ipynb # Instruction tuning


---

## 🛠️ Tech Stack

- Python
- PyTorch
- NumPy
- Jupyter Notebook

---

## 🚀 How to Run

1. Clone the repository:
```bash
git clone https://github.com/mohsinakh/gpt2.git
cd gpt2
```

2. Install dependencies:
```
pip install torch numpy
```

3. Run notebooks in order:
- tokenizer.ipynb
- llm-architecture.ipynb
- training.ipynb
- fine-tuning notebooks

## Results
Successfully trained a GPT-2 style model from scratch
Fine-tuned models for classification and instruction tasks
Demonstrated understanding of transformer internals and training pipeline

## Credits :
Sebastian Raschka : https://github.com/rasbt/LLMs-from-scratch

# GPT-2 from the inside: architecture, weights and fine-tuning

Five notebooks that take GPT-2 apart and put it to work in PyTorch: tokenizing text, assembling the 124M-parameter model, training it, loading OpenAI's weights, then fine-tuning it as a **spam classifier** and an **instruction follower**.

It is a learning project, worked through alongside Sebastian Raschka's [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). Every notebook is saved with its outputs, so you can read the results on GitHub without running anything.

## Results

| Task | Model | Data | Result |
|---|---|---|---|
| Spam or not spam | GPT-2 small (124M) | SMS Spam Collection, balanced to 747 + 747 messages | **95.67%** test accuracy (97.32% validation, 97.21% training) |
| Following instructions | GPT-2 medium (355M) | 1,100 instruction and response pairs, 935 for training | Loss fell from 3.76 to about 0.66 on validation after 2 epochs |
| Pretraining demo | GPT-2 small, random weights | One short story, 5,145 tokens | Loss 10.98 to 6.62 on validation after 2 epochs. It shows the loop working, not a usable model |

What instruction tuning changed, on the same validation prompt:

```text
Instruction:  Convert the active sentence to passive: 'The chef cooks the meal every day.'
Before:       The chef cooks the meal every day.
After:        The meal is cooked every day by the chef.
```

It still makes mistakes. Asked which cloud goes with thunderstorms, the tuned model answers "cumulus" instead of "cumulonimbus". The spam classifier also lets through "Flipkart Loan Mela Just got better You can win massive rewards".

## The notebooks

Read them in this order.

| Notebook | What happens in it |
|---|---|
| [`tokenizer.ipynb`](tokenizer.ipynb) | Two small regex tokenizers, then GPT-2's byte-pair encoding with `tiktoken`, a sliding-window dataset, and token plus position embeddings |
| [`llm-architecture.ipynb`](llm-architecture.ipynb) | Layer norm, GELU, the feed-forward layer, shortcut connections, the transformer block, the full model and greedy text generation |
| [`training.ipynb`](training.ipynb) | Cross-entropy and perplexity, the training loop, temperature and top-k sampling, saving checkpoints, and mapping OpenAI's weights onto the model |
| [`classification_finetuning.ipynb`](classification_finetuning.ipynb) | Swaps the output layer for a two-class head and trains only that head, the last transformer block and the final layer norm |
| [`instruction_finettuning.ipynb`](instruction_finettuning.ipynb) | Prompt formatting, a collate function that masks padding out of the loss, and fine-tuning the 355M model |

Two details worth looking for:

- **Why the model reports 163M parameters, not 124M.** GPT-2 reuses its token embedding as the output layer. Counting that once gives 124,412,160.
- **What shortcut connections do.** The architecture notebook prints the gradients of a small deep network with and without them. In the first layer they go from 0.0002 to 0.22.

## What is written here and what is imported

**Written out in the notebooks**

- Layer norm, GELU, feed-forward, the transformer block, `GPTModel` and greedy generation
- Loss functions, the training loop, sampling, and the mapping of OpenAI's weights (`training.ipynb`)
- The spam dataset, classification head, classifier training and evaluation
- The instruction dataset, prompt format and collate functions

**Imported**

- `MultiHeadAttention`, from the `llms-from-scratch` package
- The packaged `GPTModel`, from `training.ipynb` onwards, so all the notebooks share one model
- The checkpoint downloader, and weight loading in the two fine-tuning notebooks
- The training loop for instruction tuning
- Byte-pair encoding, from `tiktoken`

The pretrained weights are OpenAI's public GPT-2 release.

## Run it

The notebooks were run on Google Colab with Python 3.12, PyTorch 2.9 and TensorFlow 2.19, which is only used to read OpenAI's checkpoint files. Colab is the easiest way to run them, because `tokenizer.ipynb` writes to `/content/data`.

To run them locally:

```bash
git clone https://github.com/mohsinakh/gpt2.git
cd gpt2
pip install llms-from-scratch pandas requests notebook
jupyter notebook
```

Each notebook downloads its own data and weights. The 124M checkpoint is about 500 MB, and the 355M one is larger.

| Notebook | Training time when it was run |
|---|---|
| Pretraining demo | about 4 minutes on CPU |
| Spam classifier | about 51 minutes on CPU |
| Instruction tuning | about 3 minutes on a GPU |

## Credits

The approach, the instruction dataset and the `llms-from-scratch` package are from Sebastian Raschka's [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). The spam data is the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from UCI.

---

[Mohsin Abbas](https://github.com/mohsinakh) · [Portfolio](https://mohsinkhan.online) · [LinkedIn](https://www.linkedin.com/in/mohsin-abbas-7252b126b)

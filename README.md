<div align="center">

# 🧠 tiny-llm-from-scratch

**Build, train, run and evaluate your own small language model from scratch.**<br>
A hands-on course of 7 Google Colab notebooks. Free GPU, no setup, every line explained.

[![CI](https://github.com/rajeevchandra/tiny-llm-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/rajeevchandra/tiny-llm-from-scratch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/01_tokenization.ipynb)

[Lessons](#-the-lessons) · [Quick start](#-quick-start) · [How it works](#-how-it-works) · [Command line](#-command-line) · [FAQ](#-faq) · [Contributing](#-contributing)

</div>

---

## ✨ What you'll build

By the end of this course you will have **trained a 12-million-parameter GPT** that writes short
children's stories, and you'll understand every step that got it there:

```
Prompt:   Once upon a time
Model:    Once upon a time, there was a little girl named ...   ← your model writes the rest
```

You will also **fine-tune a real pretrained model** (SmolLM2-135M) with LoRA, the technique used to
customise open models in practice.

**Why this repo?**

- 🎓 **Learn by running.** Each concept is a notebook that runs top to bottom on Colab's free GPU.
- 📖 **Readable code.** The whole model is ~150 lines. No frameworks hiding the important parts.
- 💾 **Nothing gets lost.** Datasets and checkpoints are saved to your Google Drive; training resumes if Colab disconnects.
- 🔁 **Each lesson stands alone.** Open any notebook and press *Run all*. Missing data or models are created for you.
- 🧪 **Tested.** Unit tests cover the tokenizer, model, training, generation and evaluation.

## 📚 The lessons

| # | Lesson | You will learn | Time | Run it |
|:-:|---|---|:-:|:-:|
| 1 | [Tokenization](notebooks/01_tokenization.ipynb) | Character tokenizers, BPE by hand, training a real tokenizer, vocabulary trade-offs | 10 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/01_tokenization.ipynb) |
| 2 | [The data pipeline](notebooks/02_data_pipeline.ipynb) | TinyStories, binary token files, memmap, inputs vs targets, validation splits | 10 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/02_data_pipeline.ipynb) |
| 3 | [The transformer](notebooks/03_transformer.ipynb) | Embeddings, self-attention step by step, multi-head, MLP, residuals, parameter counts | 15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/03_transformer.ipynb) |
| 4 | [Training](notebooks/04_training.ipynb) | The training loop by hand, AdamW, LR schedules, mixed precision, checkpoints, loss curves | 15-30 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/04_training.ipynb) |
| 5 | [Inference](notebooks/05_inference.ipynb) | The generation loop, temperature, top-k, top-p, seeds, speed and the KV cache | 10 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/05_inference.ipynb) |
| 6 | [Evaluation](notebooks/06_evaluation.ipynb) | Perplexity, baselines, overfitting, diversity and repetition, prompt suites, LLM judges | 10 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/06_evaluation.ipynb) |
| 7 | [Fine-tuning with LoRA](notebooks/07_finetune_lora.ipynb) | Adapting a pretrained model, loss masking, LoRA, before/after evaluation | 10 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeevchandra/tiny-llm-from-scratch/blob/main/notebooks/07_finetune_lora.ipynb) |

Times are for a free Colab T4 GPU and vary with the GPU you are given.

**Prerequisites:** basic Python. Knowing a little PyTorch or NumPy helps but is not required. No maths beyond
"multiply and add" is needed to follow along.

## 🚀 Quick start

### Option A: Google Colab (recommended)

1. Click an **Open in Colab** badge above (start with lesson 1).
2. For lessons 4-7 choose a GPU: **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom. When asked, allow access to Google Drive: your data and models are saved in
   `MyDrive/tiny-llm-from-scratch`.

> **No GPU, or in a hurry?** Set `QUICK = True` in the first cell of any notebook. It uses a tiny model and
> dataset that finish in about two minutes, even on a laptop CPU. The results are worse, but every step runs.

### Option B: Your own computer

```bash
git clone https://github.com/rajeevchandra/tiny-llm-from-scratch
cd tiny-llm-from-scratch
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                               # add ,finetune for lesson 7
jupyter notebook notebooks/                            # or use the command line below
```

A GPU (NVIDIA, or Apple Silicon via `mps`) is detected automatically. On CPU, use quick mode.

## 🔍 How it works

```mermaid
flowchart LR
    A[TinyStories<br/>200k stories] -->|Lesson 1-2<br/>BPE tokenizer| B[train.bin / val.bin<br/>token ids]
    B -->|Lesson 4<br/>training loop| C[GPT model<br/>12M parameters]
    C -->|Lesson 5<br/>sampling| D[Generated stories]
    C -->|Lesson 6| E[Evaluation report<br/>perplexity, diversity]
    F[SmolLM2-135M<br/>pretrained] -->|Lesson 7<br/>LoRA| G[Fine-tuned adapter]
```

### The model

A decoder-only transformer in the style of GPT-2, defined in [`tinyllm/model.py`](tinyllm/model.py):

| Setting | Value | |
|---|---|---|
| Layers | 6 | transformer blocks |
| Attention heads | 6 | 64 dimensions each |
| Embedding size | 384 | |
| Context length | 256 tokens | |
| Vocabulary | 4,096 | byte-level BPE trained on the data |
| Parameters | ~12.3M | including the shared embedding/output matrix |

Training uses AdamW, linear warmup with cosine decay, gradient clipping, dropout and automatic mixed precision
(bfloat16 or float16, depending on the GPU).

### Project structure

```
tiny-llm-from-scratch/
├── notebooks/              ← the course: 7 Colab notebooks
├── tinyllm/                ← the library the notebooks use
│   ├── tokenizer.py        character tokenizer + BPE tokenizer
│   ├── data.py             download, tokenize, write .bin files, make batches
│   ├── model.py            the GPT model and sampling
│   ├── train.py            training loop (CLI + Python API)
│   ├── generate.py         text generation (CLI + Python API)
│   ├── evaluate.py         perplexity and generation metrics (CLI + Python API)
│   ├── finetune.py         LoRA fine-tuning of a pretrained model
│   ├── checkpoint.py       save / load checkpoints
│   └── course.py           helpers that let each notebook run on its own
├── configs/                training settings (full GPU run and quick CPU run)
├── data/faq/               Q&A dataset for lesson 7 (a fictional coffee shop)
└── tests/                  pytest suite
```

## 💻 Command line

Everything in the notebooks can also run from a terminal:

```bash
# 1. Prepare data (downloads TinyStories, trains the tokenizer, writes .bin files)
python -c "from tinyllm.data import prepare_tinystories; prepare_tinystories('data/tinystories')"

# 2. Train (any setting can be overridden: --max_iters 1000 --n_layer 4 ...)
python -m tinyllm.train --config configs/tinystories-12m.json

# 3. Generate
python -m tinyllm.generate --ckpt runs/tinystories-12m --prompt "Once upon a time" --temperature 0.8

# 4. Evaluate one or more runs side by side
python -m tinyllm.evaluate --ckpt runs/tinystories-12m --data_dir data/tinystories --out report.json

# 5. LoRA fine-tuning (needs: pip install -r requirements-finetune.txt)
python -m tinyllm.finetune --out_dir runs/lora-orbit-coffee
```

Try the whole pipeline on a CPU in a few minutes with the quick settings:

```bash
python -c "from tinyllm.data import prepare_tinystories; prepare_tinystories('data/tinystories-quick', num_train=2000, num_val=200, vocab_size=1024)"
python -m tinyllm.train --config configs/quick-cpu.json
python -m tinyllm.generate --ckpt runs/tinystories-quick
```

## ❓ FAQ

<details>
<summary><b>Colab disconnected in the middle of training. Did I lose everything?</b></summary>

No. Checkpoints are saved to your Google Drive every 250 steps. Open the notebook again and run it: training
continues from the last checkpoint (`last.pt`).
</details>

<details>
<summary><b>I get "CUDA out of memory".</b></summary>

Lower `batch_size` (for example to 16) and set `grad_accum_steps=2` to keep the same effective batch size.
Restart the runtime first (*Runtime → Restart session*) to free memory used by earlier cells.
</details>

<details>
<summary><b>Colab says no GPU is available.</b></summary>

Free GPU time on Colab is limited and not guaranteed. Try again later, use `QUICK = True`, or use Colab Pro.
</details>

<details>
<summary><b>Can I train on my own text?</b></summary>

Yes. Use `tinyllm.data.prepare_from_texts(train_texts, val_texts, "data/mine")`, then train with
`--data_dir data/mine`. Simple, consistent text (like TinyStories) works best for small models.
</details>

<details>
<summary><b>How does this compare with GPT-4 or Llama?</b></summary>

Same core architecture, thousands of times fewer parameters, and trained on simple stories only. It's built
for understanding, not for chatting. Lesson 7 shows how you'd start from a real pretrained model instead.
</details>

## 🗺️ Roadmap

Ideas for future lessons. Contributions welcome!

- [ ] KV cache for faster generation
- [ ] Rotary position embeddings (RoPE), as used in Llama
- [ ] Attention visualisation of the trained model
- [ ] Instruction tuning: turn the story model into a tiny chat model
- [ ] Quantization: run the model in 8-bit and 4-bit
- [ ] Export to ONNX / run in the browser

## 🤝 Contributing

Found a bug, a confusing explanation or have an idea for a lesson? Open an issue or a pull request.
See [CONTRIBUTING.md](CONTRIBUTING.md). Run the tests with `pytest` before sending changes.

If this course helped you, please ⭐ **star the repo**: it helps others find it.

## 🙏 Acknowledgements

- [nanoGPT](https://github.com/karpathy/nanoGPT) and Andrej Karpathy's
  [Zero to Hero](https://karpathy.ai/zero-to-hero.html) series, which inspired the structure of the model and training code.
- [TinyStories](https://arxiv.org/abs/2305.07759) by Ronen Eldan and Yuanzhi Li, for the dataset and the idea that
  small models can learn fluent language.
- [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by Hugging Face, and the
  [PEFT](https://github.com/huggingface/peft) library.
- [LoRA](https://arxiv.org/abs/2106.09685) by Edward Hu et al.

## 📄 License

[MIT](LICENSE). Use it, change it, teach with it.

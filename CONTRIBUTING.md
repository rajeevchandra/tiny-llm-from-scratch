# Contributing

Thanks for helping make this course better! Bug reports, clearer explanations and new lessons are all welcome.

## Reporting a problem

Open an issue with:

- which notebook or command you ran, and where (Colab, local CPU, local GPU)
- what you expected and what happened (paste the full error)

## Making a change

1. Fork the repo and create a branch.
2. Set up a local environment:
   ```bash
   python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -e ".[dev,finetune]"
   ```
3. Make your change and run the tests:
   ```bash
   pytest
   ```
4. If you changed a notebook, run it top to bottom in quick mode (`QUICK = True`) and **clear all outputs**
   before committing, so diffs stay readable.
5. Open a pull request describing what you changed and why.

## Style

- The code is meant to be read by learners. Prefer clear over clever, and explain *why* in comments.
- Keep dependencies minimal: PyTorch, NumPy and Hugging Face `tokenizers`/`datasets` for the core course.
- New lessons should run on a free Colab T4 GPU in under about 30 minutes, and in quick mode on a CPU.

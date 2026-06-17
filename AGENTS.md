# AGENTS.md

## Project overview

This repo is a single research Jupyter notebook, `Llama_exp.ipynb`, plus `README.md`
and two configuration screenshots. The notebook fine-tunes (LoRA) and GPTQ 4-bit
quantizes `meta-llama/Llama-2-7b-hf` for 5-class sentiment classification. There is
no application server, no build system, and no test suite — the notebook is the
entire "application".

## Cursor Cloud specific instructions

### What can and cannot run here
- The notebook was written for **Google Colab + GPU** and **cannot run end-to-end**
  in this environment. It depends on: a CUDA GPU (this VM is CPU-only), the gated
  model `meta-llama/Llama-2-7b-hf` (needs a HF token via Colab `userdata`), the
  `google.colab` module, `/content/drive/...` paths, and CSV data files
  (`training_data.csv`, `testing_data.csv`) that are **not in the repo**.
- `auto-gptq` (listed in `README.md`) is GPU/CUDA-only and is intentionally **not**
  installed; the GPTQ quantization cells require it and a GPU.
- Everything else in the stack (torch CPU, transformers, datasets, peft/LoRA,
  sklearn, evaluate, pandas, Jupyter) is installed and works on CPU.

### Environment layout
- Python deps live in a venv at `.venv` (gitignored). Use `.venv/bin/python` /
  `.venv/bin/pip` / `.venv/bin/jupyter`, or `source .venv/bin/activate`.
- A Jupyter kernel named `quant-llm` (display "Python (quant-llm)") is registered
  against this venv: `.venv/bin/python -m ipykernel install --user --name quant-llm`.
- Creating the venv requires the `python3.12-venv` system package (install once with
  `sudo apt-get install -y python3.12-venv` if `.venv` is missing and `python3 -m venv`
  fails with an `ensurepip` error). The update script only refreshes pip packages.

### Running / verifying
- Launch the notebook UI: `.venv/bin/jupyter lab --no-browser --ip=127.0.0.1 --port=8888 --ServerApp.token="" --ServerApp.password=""` then open `http://127.0.0.1:8888/lab`.
- To verify the dev environment without the gated Llama model, run a tiny pipeline
  that mirrors the notebook (transformers + peft LoRA + datasets + sklearn split +
  Trainer + evaluate) using a small public model such as `distilbert-base-uncased`
  with LoRA `target_modules=["q_lin","v_lin"]`. This downloads from the HF Hub
  (network is available; unauthenticated requests just print a rate-limit warning).
- Gotcha: with `transformers` 5.x, BERT-family checkpoints that ship only `vocab.txt`
  (e.g. `prajjwal1/bert-tiny`) fail tokenizer conversion ("need sentencepiece or
  tiktoken"); prefer a checkpoint that ships `tokenizer.json` (e.g.
  `distilbert-base-uncased`). `sentencepiece` is installed (also needed by
  `LlamaTokenizer`).

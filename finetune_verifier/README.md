# finetune_verifier

LoRA fine-tune an open-source code model (Qwen2.5-Coder) as a binary
vulnerability classifier, and use it to scan a repository's Python
functions. Built for a Colab **TPU** runtime.

## Read this before running anything

This folder is held to a different standard than the rest of
`autonomous_coding_agent`. `agent.py`, `checklist.py`, and
`verify_repo.py` were all run and checked on this machine before being
committed. This folder's claims are split into what was actually
verified here and what was not:

**Verified on this machine (CPU, no TPU):**
- `prepare_data.py` runs end to end and produces real, inspected output
  (976 balanced rows from 488 source pairs).
- `Qwen/Qwen2.5-Coder-1.5B` loads as `Qwen2ForSequenceClassification`
  with `num_labels=2`, and PEFT's `LoraConfig(target_modules=["q_proj",
  "k_proj", "v_proj", "o_proj"])` attaches to it correctly (0.14%
  trainable params).
- `finetune_lora.py`'s full mechanics (load data → tokenize → LoRA
  model → `Trainer.train()` → `Trainer.evaluate()` → save adapter) ran
  for 2 real steps on CPU without error, and `verify_cli.py` loaded that
  saved adapter and classified real functions from another repo.

**NOT verified -- no TPU access from this session:**
- Whether `finetune_lora.py` actually runs correctly on a Colab TPU
  runtime via `torch_xla` (device placement, multi-core launch, and
  `accelerate`'s TPU path are all version-sensitive and this was never
  tried on real TPU hardware).
- Whether training it for real (not 2 smoke-test steps) produces a
  classifier that is actually useful, as opposed to just one that
  doesn't crash.

Treat this as a tested starting point for the parts that don't need a
TPU, and an untested one for the part that does.

## Why the plan looks like this (the three things that didn't match the original ask)

1. **TPU, not GPU.** The original plan (from an Antigravity/Gemini
   session) assumed a GPU runtime for LoRA + bitsandbytes. This was
   built for TPU instead, which means no `bitsandbytes` (it's
   CUDA-only) -- this trains in full/bf16 precision via `torch_xla`,
   not 4-bit/8-bit quantized.
2. **No signal to mine from the target repo.** The plan called for
   combining public data with "signals mined from your repo's git
   history." `transreg` has 15 commits, all `feat:`/`docs:`/`refactor:`
   -- no labeled bug-fix commits to mine. This uses public data only.
3. **The public dataset needed fixing first.** `Denash/cevud-training-
   dataset`'s published file is named `train.parquet` but is actually
   JSON (confirmed directly: `datasets.load_dataset()` fails on it with
   `ArrowInvalid: Parquet magic bytes not found`). It also ships with
   *zero* negative (safe) examples -- every one of its 488 samples is
   labeled vulnerable. `prepare_data.py` downloads the raw JSON itself
   and builds the negative class from each sample's `fixed_code` field,
   giving 976 balanced rows across 95 CWE categories.

## Usage (in a Colab TPU runtime)

```bash
pip install -q transformers peft datasets accelerate torch_xla huggingface_hub

python prepare_data.py --out ./data
python finetune_lora.py --data ./data --out ./qwen25coder-vuln-lora
python verify_cli.py /path/to/some/repo --adapter ./qwen25coder-vuln-lora
```

Smoke-test the mechanics on a small slice first (what was done here, on
CPU, before trusting a real run):

```bash
python finetune_lora.py --data ./data --out ./smoke_adapter --batch-size 2 --max-steps 2
```

If that errors, you've found a real bug before spending TPU time. If it
doesn't, that still only proves the plumbing works -- not that 2 steps
of training taught the model anything.

## What this will probably get wrong

- 976 examples across 95 CWE types is small; expect high variance and
  real blind spots.
- The training data is general CVE-fix Python code (web apps, CLI
  tools, infra scripts). `transreg` is ML training code (PyTorch,
  pandas, a trading-style feedback loop) -- a domain this data barely
  touches. Expect the classifier to be unreliable specifically on the
  kind of code it's being pointed at.
- This is a function-level classifier, not a repo-level one: it has no
  notion of how functions call each other, so cross-function logic
  bugs (the kind `verify_repo.py` looks for) are out of scope here by
  design.

Same rule as the rest of this repo: a flag from this tool is a reason
to go read that function, not a finding you can repeat without reading
it yourself.

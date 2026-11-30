#!/usr/bin/env python3
"""
verify_cli.py -- run the LoRA-fine-tuned vulnerability classifier (from
finetune_lora.py) over every function in a Python file or directory.

This gives a per-function POSSIBLY_VULNERABLE / LIKELY_SAFE call with a
confidence score. It is not a verdict -- same rule as checklist.py
elsewhere in this repo: a model trained on under 1,000 CVE-derived
Python snippets will miss plenty, and will likely false-positive on
unfamiliar-but-safe code it has never seen anything like (ML training
scripts, e.g., are not well represented in CVE-fix data). Read the
flagged functions yourself before acting on anything this prints.

Usage:
    python verify_cli.py path/to/file.py
    python verify_cli.py path/to/repo/    # scans every .py file
    python verify_cli.py path/to/repo/ --adapter ./qwen25coder-vuln-lora
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B"


def extract_functions(path: Path) -> list[tuple[str, str]]:
    """Return [(qualified_name, source)] for every function/method in a .py file."""
    source = path.read_text(errors="replace")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        print(f"[verify_cli] skipping {path}: does not parse ({exc})")
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            segment = ast.get_source_segment(source, node)
            if segment:
                out.append((f"{path}:{node.name}", segment))
    return out


def load_model(adapter_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return tokenizer, model


def classify(tokenizer, model, code: str) -> tuple[str, float]:
    inputs = tokenizer(code, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    vuln_prob = float(probs[1])
    label = "POSSIBLY_VULNERABLE" if vuln_prob >= 0.5 else "LIKELY_SAFE"
    return label, vuln_prob


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", help="a .py file, or a directory to scan")
    parser.add_argument("--adapter", default="./qwen25coder-vuln-lora")
    args = parser.parse_args()

    target = Path(args.target)
    files = [target] if target.is_file() else sorted(target.rglob("*.py"))
    if not files:
        print(f"[verify_cli] no .py files found at {target}")
        raise SystemExit(1)

    tokenizer, model = load_model(args.adapter)

    print(f"{'function':<50}{'verdict':<22}{'confidence'}")
    print("-" * 90)
    flagged = 0
    for path in files:
        for name, code in extract_functions(path):
            label, prob = classify(tokenizer, model, code)
            if label == "POSSIBLY_VULNERABLE":
                flagged += 1
            print(f"{name:<50}{label:<22}{prob:.2%}")

    print("-" * 90)
    print(f"{flagged} function(s) flagged POSSIBLY_VULNERABLE out of the scanned files.")
    print("\nThis is one small fine-tuned model's opinion, trained on under 1,000")
    print("CVE-derived snippets, not on code like this repo's. Treat every flag as")
    print("a prompt to go read that function yourself, not as a finding. See")
    print("checklist.py's three questions -- they apply here too.")


if __name__ == "__main__":
    main()

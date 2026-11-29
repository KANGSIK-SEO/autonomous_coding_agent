#!/usr/bin/env python3
"""
verify_repo.py -- clone a git repository and cross-check it with several
local open-source models for:

  1. README vs. code consistency (does the README claim things the code
     does not actually do?)
  2. internal logical contradictions in the code
  3. opportunities for clearly more efficient code

Each model reviews independently. The report shows where models agree and
where they disagree -- that is a signal for where a human should look
closer, not a verdict. Six models agreeing is still not proof; they can
share the same training-data blind spots. See checklist.py for why the
final judgment call always stays with a human.

Usage:
    python verify_repo.py https://github.com/owner/repo
    python verify_repo.py https://github.com/owner/repo --models gemma3:12b,phi3:mini
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from agent import call_model

DEFAULT_MODELS = [
    "gemma3:12b",
    "llama3.2:3b",
    "phi3:mini",
    "mistral:7b",
    "qwen2.5-coder:7b",
    "deepseek-r1:8b",
]

MAX_SOURCE_CHARS = 12000  # keep each model prompt within a safe context budget

SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".next"}
SOURCE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java", ".c", ".cpp",
    ".h", ".hpp", ".rb", ".sh", ".json", ".yaml", ".yml", ".html", ".css",
}

REVIEW_PROMPT = """You are reviewing a software repository for internal consistency. \
You are given the README and a sample of the source files (possibly truncated \
if the repo is large). Answer in EXACTLY this format and nothing else:

README_CODE_MISMATCH: <describe any place where the README claims something \
the code does not actually do, or "none found">
LOGICAL_CONTRADICTIONS: <describe any internal logical contradiction or bug \
in the code, or "none found">
EFFICIENCY_SUGGESTIONS: <describe any clearly more efficient way to write \
part of this code, or "none found">

--- README ---
{readme}

--- SOURCE FILES ---
{source}
"""


def clone_repo(url: str, dest: Path) -> None:
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dest)],
        check=True, capture_output=True, text=True, timeout=120,
    )


def collect_context(repo_dir: Path) -> tuple[str, str]:
    readme = ""
    for name in ("README.md", "readme.md", "Readme.md", "README"):
        p = repo_dir / name
        if p.exists():
            readme = p.read_text(errors="replace")
            break

    chunks: list[str] = []
    total = 0
    for path in sorted(repo_dir.rglob("*")):
        if total >= MAX_SOURCE_CHARS:
            chunks.append("\n...(truncated -- repo is larger than the review budget)...")
            break
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix not in SOURCE_EXTENSIONS:
            continue
        if path.name.lower().startswith("readme"):
            continue
        try:
            text = path.read_text(errors="replace")
        except Exception:
            continue
        rel = path.relative_to(repo_dir)
        header = f"\n### {rel}\n"
        remaining = MAX_SOURCE_CHARS - total
        body = text[:remaining]
        chunks.append(header + body)
        total += len(header) + len(body)

    return readme, "".join(chunks)


def parse_review(text: str) -> dict:
    fields = {}
    for key in ("README_CODE_MISMATCH", "LOGICAL_CONTRADICTIONS", "EFFICIENCY_SUGGESTIONS"):
        m = re.search(rf"{key}:\s*(.+?)(?=\n[A-Z_]+:|$)", text, re.DOTALL)
        fields[key] = m.group(1).strip() if m else "(model did not answer in the expected format)"
    return fields


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check a git repo with several local models.")
    parser.add_argument("repo_url")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="comma-separated Ollama model names")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    with tempfile.TemporaryDirectory() as tmp:
        repo_dir = Path(tmp) / "repo"
        print(f"[verify_repo] cloning {args.repo_url} ...")
        try:
            clone_repo(args.repo_url, repo_dir)
        except subprocess.CalledProcessError as exc:
            print(f"[verify_repo] clone failed: {exc.stderr}", file=sys.stderr)
            sys.exit(1)
        except subprocess.TimeoutExpired:
            print("[verify_repo] clone timed out after 120s", file=sys.stderr)
            sys.exit(1)

        readme, source = collect_context(repo_dir)
        if not readme:
            print("[verify_repo] warning: no README found in repo root")
        if not source:
            print("[verify_repo] warning: no recognized source files found")

        prompt = REVIEW_PROMPT.format(
            readme=readme or "(no README found)",
            source=source or "(no source collected)",
        )

        results: dict[str, dict] = {}
        for model in models:
            print(f"[verify_repo] asking {model} ...")
            try:
                raw = call_model(model, prompt)
            except Exception as exc:
                print(f"[verify_repo] {model} failed: {exc}")
                continue
            results[model] = parse_review(raw)

    bar = "=" * 70
    print(f"\n{bar}\n  MULTI-MODEL REPO REVIEW: {args.repo_url}\n"
          f"  models consulted: {', '.join(results.keys()) or '(none succeeded)'}\n{bar}")

    for key, label in (
        ("README_CODE_MISMATCH", "README vs. code mismatch"),
        ("LOGICAL_CONTRADICTIONS", "Logical contradictions"),
        ("EFFICIENCY_SUGGESTIONS", "Efficiency suggestions"),
    ):
        print(f"\n--- {label} ---")
        for model, fields in results.items():
            print(f"  [{model}] {fields.get(key)}")

    print(f"\n{bar}")
    print("  This is evidence from independent models, not a verdict.")
    print("  Models agreeing does not prove they are right -- a shared")
    print("  training blind spot is still a blind spot for all of them.")
    print("  Disagreement between models is a signal to look closer yourself,")
    print("  not something to average away. See checklist.py's three")
    print("  questions -- they still apply here.")
    print(bar)


if __name__ == "__main__":
    main()

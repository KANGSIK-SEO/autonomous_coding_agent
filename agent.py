#!/usr/bin/env python3
"""
autonomous_coding_agent -- a small, dependency-free autonomous coding agent
built on a local open-source model served by Ollama (http://localhost:11434).

Philosophy (from Michal Gordon, "Teaching Students to Build with Agents",
BLOG@CACM, Nov 2026): be lazy about writing code, but precise about
verification standards. This agent writes and runs code on its own, but it
never gets to decide for you whether the result is correct -- see
checklist.py, which is printed after every completed task and is not
skippable.

Usage:
    python agent.py "create a FastAPI hello-world app" --dir ./workspace
    python agent.py "add a /health endpoint" --dir ./workspace --model gemma3:12b

No third-party dependencies: only the Python standard library + a local
Ollama install (`ollama pull <model>` once, `ollama serve` running).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from checklist import TaskEvidence, print_checklist

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "gemma3:12b"
MAX_STEPS = 15
COMMAND_TIMEOUT_SEC = 60

# Commands an autonomous loop should never run unattended, regardless of
# what the model suggests. Not exhaustive -- a blocklist is a floor, not a
# guarantee. Treat anything destructive you care about as out of scope for
# unattended execution.
DANGEROUS_PATTERNS = [re.compile(p) for p in (
    r"\brm\s+-rf\s+/", r"\bsudo\b", r"\bmkfs\b", r"\bdd\s+if=",
    r"git\s+push\s+.*--force", r":\(\)\{.*\};:",  # fork bomb
    r"\bshutdown\b", r"\breboot\b", r"\bchmod\s+-R\s+777\s+/",
)]

SYSTEM_PROMPT = """You are an autonomous coding agent working inside a single \
project directory. You act in small steps. On EVERY turn, respond with \
EXACTLY ONE action, using one of these three formats and nothing else:

To write or overwrite a file:
ACTION: write_file
PATH: relative/path/to/file.py
CONTENT:
<<<
...full file content here...
>>>

To run a shell command in the project directory:
ACTION: run_command
COMMAND: the shell command to run

To declare the task finished:
ACTION: done
SUMMARY: one paragraph explaining what you did and how you checked it works

Rules:
- One action per response. No extra commentary outside the fields above.
- Prefer write_file for code; use run_command to run tests or scripts.
- Only say ACTION: done once you have actually run something that checks \
your own work (a test, a script execution, or equivalent).
- Keep CONTENT exactly as it should appear in the file, no markdown fences \
inside the <<< >>> block.
"""


def call_model(model: str, prompt: str) -> str:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body.get("response", "")


def is_dangerous(command: str) -> bool:
    return any(p.search(command) for p in DANGEROUS_PATTERNS)


def parse_action(text: str) -> dict:
    action_m = re.search(r"ACTION:\s*(\w+)", text)
    action = action_m.group(1).strip() if action_m else ""

    if action == "write_file":
        path_m = re.search(r"PATH:\s*(.+)", text)
        # Preferred format: delimited with <<< >>>.
        content_m = re.search(r"CONTENT:\s*\n<<<\n(.*?)\n>>>", text, re.DOTALL)
        content = content_m.group(1) if content_m else None
        if content is None:
            # Fallback: the model sometimes drops the <<< >>> delimiters
            # under longer prompts and just puts the file body straight
            # after "CONTENT:". Take everything to the end of the response
            # rather than silently treating this as empty content.
            fallback_m = re.search(r"CONTENT:\s*\n(.*)", text, re.DOTALL)
            content = fallback_m.group(1).rstrip() if fallback_m else None
        return {
            "action": "write_file",
            "path": path_m.group(1).strip() if path_m else None,
            "content": content,
        }
    if action == "run_command":
        cmd_m = re.search(r"COMMAND:\s*(.+)", text)
        return {"action": "run_command", "command": cmd_m.group(1).strip() if cmd_m else ""}
    if action == "done":
        summary_m = re.search(r"SUMMARY:\s*(.+)", text, re.DOTALL)
        return {"action": "done", "summary": summary_m.group(1).strip() if summary_m else ""}
    return {"action": "unknown", "raw": text}


def run_task(task: str, workdir: Path, model: str, max_steps: int) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    evidence = TaskEvidence(task=task)

    history = f"{SYSTEM_PROMPT}\n\nProject directory: {workdir}\nTask: {task}\n"
    print(f"[agent] task: {task}")
    print(f"[agent] model: {model} | workdir: {workdir}")

    for step in range(1, max_steps + 1):
        print(f"\n--- step {step}/{max_steps} ---")
        raw = call_model(model, history)
        parsed = parse_action(raw)
        history += f"\n(previous response)\n{raw}\n"

        if parsed["action"] == "write_file":
            path = parsed["path"]
            content = parsed.get("content")
            if not path:
                print("[agent] model did not specify a PATH, skipping step")
                continue
            if not content or not content.strip():
                # Refuse to write a file we have no real content for -- this is
                # exactly the kind of silent failure the checklist exists to
                # catch, so don't let it happen in the first place.
                print(f"[agent] model gave no usable CONTENT for {path}, refusing to write an empty file")
                history += f"\n(system) write_file for {path} had no parseable content. Resend the full file content after 'CONTENT:' (with or without <<< >>> delimiters).\n"
                continue
            target = (workdir / path).resolve()
            if workdir.resolve() not in target.parents and target != workdir.resolve():
                print(f"[agent] refusing to write outside project dir: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            evidence.files_touched.append(str(target.relative_to(workdir.resolve())))
            print(f"[agent] wrote {target}")
            history += f"\n(system) wrote file {path}\n"

        elif parsed["action"] == "run_command":
            command = parsed["command"]
            if not command:
                print("[agent] model did not specify a COMMAND, skipping step")
                continue
            if is_dangerous(command):
                print(f"[agent] REFUSED dangerous command: {command}")
                history += "\n(system) command refused: matched a dangerous pattern\n"
                continue
            print(f"[agent] running: {command}")
            try:
                result = subprocess.run(
                    command, shell=True, cwd=workdir, capture_output=True,
                    text=True, timeout=COMMAND_TIMEOUT_SEC,
                )
                output = (result.stdout or "") + (result.stderr or "")
            except subprocess.TimeoutExpired:
                output = f"(command timed out after {COMMAND_TIMEOUT_SEC}s)"
            evidence.commands_run.append((command, output))
            print(output[-2000:])
            history += f"\n(system) command output:\n{output[-4000:]}\n"

        elif parsed["action"] == "done":
            evidence.agent_summary = parsed["summary"]
            print(f"[agent] done: {evidence.agent_summary}")
            break

        else:
            print("[agent] could not parse a valid action from model output:")
            print(raw[:500])
            history += "\n(system) your last response was not in the required format. Respond with exactly one ACTION block.\n"

    else:
        evidence.agent_summary = (
            f"(stopped after {max_steps} steps without an explicit ACTION: done)"
        )
        print(f"[agent] {evidence.agent_summary}")

    print_checklist(evidence, str(workdir))


def main() -> None:
    parser = argparse.ArgumentParser(description="A small, local, open-source autonomous coding agent.")
    parser.add_argument("task", help="Natural-language task for the agent to carry out.")
    parser.add_argument("--dir", default="./workspace", help="Project directory (default: ./workspace)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help=f"Max agent steps (default: {MAX_STEPS})")
    args = parser.parse_args()

    try:
        run_task(args.task, Path(args.dir), args.model, args.max_steps)
    except urllib.error.URLError:
        print("[agent] could not reach Ollama at http://localhost:11434 -- is `ollama serve` running?", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

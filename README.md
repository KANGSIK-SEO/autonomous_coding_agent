# autonomous_coding_agent

A small, dependency-free autonomous coding agent powered by a local
open-source model via [Ollama](https://ollama.com) — no API keys, no
third-party services.

## Why

Built after reading Michal Gordon's BLOG@CACM piece
["Teaching Students to Build with Agents"](https://cacm.acm.org) (Nov 2026).
Her rule: *"be lazy about writing code, but precise about verification
standards."* This agent writes and runs code on its own, but it never gets
to decide whether the result is correct — that's `checklist.py`, printed
after every task, with three questions only a human can answer:

1. **Did you check both the visible output and the underlying state/data**
   (files, `git status`, command output), not just "it looked done"?
2. **Does the result actually cover what you intended** — not what the
   agent claims it did?
3. **Can you explain what was asked and how it was checked, to someone
   else, without the agent's help?**

## Requirements

- Python 3.9+ (standard library only, no `pip install` needed)
- [Ollama](https://ollama.com) installed and running (`ollama serve`)
- A pulled model, e.g. `ollama pull gemma3:12b`

## Usage

```bash
python agent.py "create a FastAPI hello-world app with a /health endpoint" --dir ./workspace
```

Options:

```
positional:
  task              natural-language task description

optional:
  --dir DIR         project directory (default: ./workspace)
  --model MODEL     Ollama model name (default: gemma3:12b)
  --max-steps N     max agent steps before giving up (default: 15)
```

The agent works one step at a time: write a file, run a command, or
declare the task done. It refuses to write outside the project directory
and refuses a small blocklist of destructive shell commands
(`rm -rf /`, `sudo`, `git push --force`, fork bombs, etc.) — this is a
floor, not a guarantee; don't point it at anything you aren't prepared to
review yourself.

## What it does NOT do

- It does not commit or push to git on its own.
- It does not certify its own output as correct — see the checklist above.
- It is not a framework. There is no plugin system, no config file format,
  no multi-agent orchestration. Two files: `agent.py` and `checklist.py`.

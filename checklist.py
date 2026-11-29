"""
Human-verification checklist, derived from Michal Gordon's BLOG@CACM piece
"Teaching Students to Build with Agents" (Nov 2026):

    "be lazy about writing code, but precise about verification standards"

The agent can gather evidence (files touched, command output), but it
cannot certify criteria 2 and 3 for you -- those require a human judgment
call. This module prints the evidence and leaves the checkboxes for you.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field


@dataclass
class StepRecord:
    """One agent action taken during a task, kept for the final report."""

    action: str
    detail: str
    result: str = ""


@dataclass
class TaskEvidence:
    task: str
    files_touched: list[str] = field(default_factory=list)
    commands_run: list[tuple[str, str]] = field(default_factory=list)  # (command, output)
    agent_summary: str = ""


def _git_status(workdir: str) -> str:
    try:
        out = subprocess.run(
            ["git", "status", "--short"], cwd=workdir,
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "(no uncommitted changes detected)"
    except Exception as exc:  # pragma: no cover - best-effort only
        return f"(could not read git status: {exc})"


def print_checklist(evidence: TaskEvidence, workdir: str) -> None:
    bar = "=" * 70
    print()
    print(bar)
    print("  VERIFICATION CHECKLIST (사람이 직접 확인해야 하는 3가지)")
    print(bar)

    print("\n[1] 눈에 보이는 동작 + 내부 상태/데이터를 직접 확인했습니까?")
    if evidence.files_touched:
        print("    에이전트가 변경한 파일:")
        for f in evidence.files_touched:
            print(f"      - {f}")
    else:
        print("    (이번 작업에서 변경된 파일 없음)")
    if evidence.commands_run:
        print("    실행한 명령과 출력(마지막 일부):")
        for cmd, out in evidence.commands_run:
            tail = out.strip().splitlines()[-5:]
            print(f"      $ {cmd}")
            for line in tail:
                print(f"        {line}")
    print("    git status (실제 변경 사항):")
    for line in _git_status(workdir).splitlines():
        print(f"      {line}")
    print("    [ ] 위 출력과 파일을 직접 열어서 기대한 내용이 맞는지 확인했다.")

    print("\n[2] 에이전트의 결과가 내가 의도한 바를 실제로 커버합니까? (직접 판단 필요)")
    print(f"    원래 작업 지시: \"{evidence.task}\"")
    print("    [ ] 에이전트가 이해하고 수행한 내용이 내 의도와 일치한다고 직접 판단했다.")
    print("    [ ] 에이전트가 제안한 테스트/검증 방식이 내가 의도한 것을 실제로 커버한다.")

    print("\n[3] 이 작업을 제3자에게 (에이전트 없이) 설명할 수 있습니까?")
    print("    에이전트가 생성한 요약:")
    for line in (evidence.agent_summary or "(요약 없음)").splitlines():
        print(f"      {line}")
    print("    [ ] 이 요약을 내 말로 다시 설명할 수 있다 (근거 포함).")

    print(bar)
    print("  세 체크박스 모두 직접 확인 전에는 이 결과를 완료로 간주하지 마세요.")
    print(bar)
    print()

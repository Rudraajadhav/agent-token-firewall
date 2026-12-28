"""Cold start, step 1 (design doc §12): seed the registry by calling each tool
directly on sample inputs and counting its raw output tokens. No LLM.

Only `tool_output_tokens` can be seeded this way; `llm_output_tokens` and
`calls_per_step` need real runs. Until they exist the estimator uses their
caps and marks the tool low confidence.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from langchain_core.tools import BaseTool

from .langgraph_adapter import count_text
from .registry import Registry

# Outputs that mean the call failed. They say nothing about the tool's normal
# output size, so they are reported instead of recorded.
FAILURE_PREFIXES = ("Search failed", "File error", "Calculator error", "Tool error")


@dataclass
class SeedReport:
    recorded: dict[str, list[int]] = field(default_factory=dict)
    failed: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    skipped: int = 0


def _has_samples(reg: Registry) -> bool:
    return reg.conn.execute("SELECT EXISTS (SELECT 1 FROM samples)").fetchone()[0] == 1


def seed_registry(reg: Registry, tools: list[BaseTool], inputs: dict[str, list[str]],
                  manifest_path: str | Path | None = None, force: bool = False,
                  log: Callable[[str], None] = print) -> SeedReport:
    """Call each tool on each input once and record the raw output size.

    The manifest lists inputs already seeded, so re-running adds nothing.
    It is ignored when the registry is empty (a fresh database) or `force`.
    """
    by_name = {t.name: t for t in tools}
    unknown = set(inputs) - set(by_name)
    if unknown:
        raise ValueError(f"no such tools: {sorted(unknown)}")
    done: set[str] = set()
    if manifest_path and Path(manifest_path).exists() and not force and _has_samples(reg):
        done = set(json.loads(Path(manifest_path).read_text(encoding="utf-8")))

    report = SeedReport()
    for name, values in inputs.items():
        tool = by_name[name]
        if len(tool.args) != 1:
            raise ValueError(f"{name}: seeding supports single-argument tools only")
        arg = next(iter(tool.args))
        for value in values:
            key = f"{name}\x00{value}"
            if key in done:
                report.skipped += 1
                continue
            try:
                out = str(tool.invoke({arg: value}))
            except Exception as e:
                out = f"Tool error: {type(e).__name__}: {e}"
            if out.startswith(FAILURE_PREFIXES):
                report.failed.setdefault(name, []).append((value, out[:120]))
                log(f"  {name}({value!r}) failed: {out[:120]}")
                continue
            n = count_text(out)
            reg.add_sample(name, "tool_output_tokens", n)
            report.recorded.setdefault(name, []).append(n)
            done.add(key)
            if manifest_path:   # saved after every sample, so a crash loses nothing
                Path(manifest_path).write_text(json.dumps(sorted(done), indent=0), encoding="utf-8")
            log(f"  {name}({value!r}) -> {n} tokens")
    return report

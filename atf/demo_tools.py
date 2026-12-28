"""Three demo tools for the LangGraph adapter: web search, calculator, file reader.

Tools return plain text. They never truncate: the adapter truncates to the
current cap and logs the raw size for the registry.
"""
from __future__ import annotations

import ast
import inspect
import operator
import time
from pathlib import Path

from langchain_core.tools import BaseTool, tool

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_EXPONENT = 100
MAX_FILE_BYTES = 1_000_000

# DuckDuckGo throttles bursts: keep searches apart and retry once.
SEARCH_MIN_INTERVAL = 3.0
SEARCH_RETRY_WAIT = 10.0
_clock, _sleep = time.monotonic, time.sleep   # patched in tests
_last_search = [float("-inf")]


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponent larger than {MAX_EXPONENT}")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression with + - * / // % ** and parentheses,
    e.g. "(2340 * 0.17) / 3". No variables or functions."""
    try:
        value = _eval(ast.parse(expression.replace(",", "").replace("^", "**"), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as e:
        return f"Calculator error: {e}"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


# Same input, same output: the adapter keeps this tool's output size per input.
calculator.metadata = {"deterministic": True}


@tool
def web_search(query: str) -> str:
    """Search the web. Returns the top results as title, snippet and URL."""
    from ddgs import DDGS
    for attempt in range(2):
        wait = _last_search[0] + SEARCH_MIN_INTERVAL - _clock()
        if wait > 0:
            _sleep(wait)
        _last_search[0] = _clock()
        try:
            results = DDGS().text(query, max_results=5)
            break
        except Exception as e:  # network errors, rate limits
            if "No results found" in str(e):   # ddgs raises for an empty result
                return "No results."
            if attempt == 1:
                return f"Search failed: {type(e).__name__}: {e}"
            _sleep(SEARCH_RETRY_WAIT)
    if not results:
        return "No results."
    return "\n\n".join(f"{r.get('title', '')}\n{r.get('body', '')}\n{r.get('href', '')}"
                       for r in results)


def make_file_reader(root: str | Path) -> BaseTool:
    """A file reader that can only read text files under `root`."""
    root = Path(root).resolve()

    @tool
    def file_reader(path: str) -> str:
        """Read a text file from the data folder. `path` is relative to that
        folder, e.g. "notes/meeting.txt"."""
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            return "File error: path is outside the data folder."
        if not target.is_file():
            available = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
            return f"File error: {path} not found. Available files: {', '.join(available) or 'none'}"
        if target.stat().st_size > MAX_FILE_BYTES:
            return f"File error: {path} is larger than {MAX_FILE_BYTES} bytes."
        try:
            return target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"File error: {path} is not a UTF-8 text file."

    # Deterministic, and its input (a path under `root`) is often named in the
    # task, so the adapter can size the output from disk before the run.
    # step_hint: on 2026-10-20 the model read the same CSV three times and hit
    # the call cap without answering; this line is added to file_reader steps only.
    # dedupe (2026-12-02): a second read of the same file in a run returns a short
    # note instead of the file, so the file is in the context once.
    file_reader.metadata = {"deterministic": True, "dedupe": True, "root": str(root),
                            "step_hint": "One read returns the whole file. Do not read the "
                                         "same file again: answer from what it returned."}
    return file_reader


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "data"


def demo_tools(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[BaseTool]:
    tools = [web_search, calculator, make_file_reader(data_dir)]
    for t in tools:
        # Python 3.13 strips docstring indentation and older versions keep it. The
        # model must see the same text (and token count) on every version.
        t.description = inspect.cleandoc(t.description)
    return tools

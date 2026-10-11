"""Three demo tools for the LangGraph adapter: web search, calculator, file reader.

Tools return plain text. They never truncate: the adapter truncates to the
current cap and logs the raw size for the registry.
"""
from __future__ import annotations

import ast
import operator
from pathlib import Path

from langchain_core.tools import BaseTool, tool

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_EXPONENT = 100
MAX_FILE_BYTES = 1_000_000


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


@tool
def web_search(query: str) -> str:
    """Search the web. Returns the top results as title, snippet and URL."""
    try:
        from ddgs import DDGS
        results = DDGS().text(query, max_results=5)
    except Exception as e:  # network errors, rate limits, missing package
        return f"Search failed: {type(e).__name__}: {e}"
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

    return file_reader


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "data"


def demo_tools(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[BaseTool]:
    return [web_search, calculator, make_file_reader(data_dir)]

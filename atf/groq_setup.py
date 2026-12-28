"""Setup help for live Groq runs: find the key, check it, explain failures.

    python -m atf.groq_setup          # checks this computer; spends no tokens

The usual first-run problems all looked alike before (a bare "Connection
error" or "Planning failed"), so each one gets its own plain message here.
Keys are never printed.
"""
from __future__ import annotations

import io
import os
import shutil
import sys
from pathlib import Path

ENV_VAR = "GROQ_API_KEY"
ROOT = Path(__file__).resolve().parent.parent
KEYS_URL = "https://console.groq.com/keys"
SEED_CACHE = ROOT / "seeds" / "s_cache.json"

MISSING = (f"No Groq key found. Create a free one at {KEYS_URL}, then paste it in the dashboard "
           f"or put it in the .env file as {ENV_VAR}=your_key.")


def _read_env_file(path: Path) -> str:
    """Text of a .env file. Windows editors may save it as UTF-16 or with a BOM."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig", errors="replace")


def find_key(env_file: str | Path | None = None) -> str | None:
    """The key from `env_file`, else from the environment. Read afresh each
    time, so a key added after a failed run is picked up without a restart.
    A blank value counts as missing."""
    from dotenv import dotenv_values
    if env_file and Path(env_file).is_file():
        values = dotenv_values(stream=io.StringIO(_read_env_file(Path(env_file))))
        key = (values.get(ENV_VAR) or "").strip()
        if key:
            return key
    return os.environ.get(ENV_VAR, "").strip() or None


def key_problem(key: str | None) -> str | None:
    """What is visibly wrong with a key, or None. No network."""
    key = (key or "").strip()
    if not key:
        return MISSING
    if key.startswith("xai-"):
        return ("This is a key for Grok (xAI). This project uses Groq, a different company with a "
                f"similar name. Create a free Groq key at {KEYS_URL}.")
    if not key.startswith("gsk_") or any(c.isspace() for c in key):
        return f"This does not look like a Groq key: they start with gsk_. Copy it again from {KEYS_URL}."
    return None


def load_key(env_file: str | Path = ROOT / ".env") -> str:
    """For scripts: find the key and put it in the environment, or exit with
    a message that says what to do."""
    key = find_key(env_file)
    problem = key_problem(key)
    if problem:
        raise SystemExit(problem)
    os.environ[ENV_VAR] = key
    return key


def explain(error: BaseException) -> str:
    """A failure in plain words, with what to do about it."""
    chain, e = [], error
    while e is not None and e not in chain:
        chain.append(e)
        e = e.__cause__ or e.__context__
    names = {type(x).__name__ for x in chain}
    status = next((x.status_code for x in chain if isinstance(getattr(x, "status_code", None), int)), None)
    if status == 401:
        return f"Groq rejected the key. Copy it again, or create a new one at {KEYS_URL}."
    if status == 403:
        return ("Groq refused access from this account or network. A VPN, a company or college "
                "network, or a restricted key can cause this; try another network.")
    if status == 404:
        return ("Groq does not offer openai/gpt-oss-20b to this account. Check that the model is "
                "enabled at https://console.groq.com/settings/limits.")
    if status == 429 or "RateLimitExhausted" in names:
        return ("Groq's free limit for this key is used up for now (10 requests a minute and 100 a "
                f"day when last checked). Try again later. Details: {str(error)[:200]}")
    if "APITimeoutError" in names:
        return "Groq did not answer in time. Try again in a minute."
    if "APIConnectionError" in names:
        return ("Could not reach api.groq.com. Check the internet connection; a firewall, proxy or "
                "VPN may be blocking it.")
    if "GroqError" in names and "api_key" in str(error):
        return MISSING
    return f"{type(error).__name__}: {error}"


def seed_cache(path: str | Path) -> Path:
    """Start a missing measurement cache from the values shipped with the
    project. Measuring takes about 12 requests, more than Groq's free limit
    allows in a minute. Prompts or tools that differ are still measured."""
    path = Path(path)
    if not path.exists() and SEED_CACHE.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SEED_CACHE, path)
    return path


def check_online(key: str) -> str | None:
    """Ask Groq for its model list (no tokens spent). None if all is well."""
    import groq

    from .langgraph_adapter import MODEL
    try:
        models = {m.id for m in groq.Groq(api_key=key, max_retries=0, timeout=20).models.list().data}
    except Exception as e:
        return explain(e)
    return None if MODEL in models else f"The key works, but {MODEL} is not offered to this account."


def main() -> int:
    if sys.version_info < (3, 11):
        print(f"Python {sys.version.split()[0]} is too old: 3.11 or newer is needed.")
        return 1
    print(f"Python {sys.version.split()[0]}: ok")
    env = ROOT / ".env"
    if not env.exists() and (ROOT / ".env.txt").exists():
        print("Found .env.txt: Windows added .txt to the name. Rename the file to .env")
        return 1
    try:
        key = find_key(env)
        problem = key_problem(key)
        print(f"Groq key: {problem or 'found'}")
        if problem:
            return 1
        problem = check_online(key)
    except ImportError as e:
        print(f'Missing package {e.name}. Run: python -m pip install -e ".[langgraph,dashboard]"')
        return 1
    print(f"Groq connection: {problem or 'ok, the key and the model work'}")
    return 1 if problem else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Seed the registry with tool output sizes from direct tool calls (no LLM).

    .venv/bin/python scripts/seed_registry.py            # once, before the first batch
    .venv/bin/python scripts/seed_registry.py --force    # seed every input again
"""
import argparse
from pathlib import Path

from atf import Registry
from atf.demo_tools import demo_tools
from atf.seeding import seed_registry

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--inputs", default=str(ROOT / "seeds" / "tool_inputs.json"))
    ap.add_argument("--force", action="store_true", help="ignore the manifest and seed everything again")
    args = ap.parse_args()

    import json
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    reg = Registry(args.db)
    report = seed_registry(reg, demo_tools(), inputs, manifest_path=args.db + ".seeded.json",
                           force=args.force)
    print(f"\nSkipped (already seeded): {report.skipped}")
    print(f"{'tool':12} {'new':>4} {'failed':>6} {'n':>4} {'median':>7} {'p90':>7}")
    for name in inputs:
        st = reg.stats(name)
        median = st.median.get("tool_output_tokens") if st else None
        p90 = st.p90.get("tool_output_tokens") if st else None
        n = len(reg._recent(name, "tool_output_tokens"))
        print(f"{name:12} {len(report.recorded.get(name, [])):>4} "
              f"{len(report.failed.get(name, [])):>6} {n:>4} {median or 0:>7.0f} {p90 or 0:>7.0f}")
    reg.close()


if __name__ == "__main__":
    main()

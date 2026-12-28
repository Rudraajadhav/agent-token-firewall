"""Regenerate tasks/suite.json: four task types, ~45 templated variants each.

Variants are shuffled within each type (fixed seed) so early runs already
cover the spread of each type. Calibration assumes later tasks resemble
these, so keep new tasks within the same templates.

Variants added later are appended after the shuffled list (ADDITIONS), with
ids continuing from the last one, so existing ids never change.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGIONS = ["north", "south", "east", "west"]


def file_qa() -> list[str]:
    t = []
    for f, year in (("sales_2024.csv", 2024), ("sales_2025.csv", 2025), ("sales.csv", 2026)):
        for r in REGIONS:
            t.append(f"Read {f} and compute the total {year} revenue for the {r} region.")
            t.append(f"Read {f} and compute the total units sold in the {r} region.")
    for w in REGIONS:
        t.append(f"Read inventory.csv and list the products below their reorder level in the {w} warehouse.")
    for p in ("high", "medium", "low"):
        t.append(f"Read support_tickets.csv and count the {p}-priority tickets that are still open.")
    for p in ("widget", "gadget", "gizmo", "doohickey", "sprocket"):
        t.append(f"Read support_tickets.csv and count how many tickets are about the {p}.")
    for team in ("sales", "support", "ops"):
        t.append(f"Read employees.csv and compute the average salary of the {team} team.")
    for n in ("meeting", "standup_mon", "standup_wed", "retro", "incident_report"):
        t.append(f"Read notes/{n}.txt and list the action items with their owners.")
    for s in ("api", "auth", "payments", "search", "worker"):
        t.append(f"Read logs/server.log and count the ERROR lines for the {s} service.")
    return t


def web_fact() -> list[str]:
    orgs = ["Toyota", "Nintendo", "IKEA", "Samsung", "Spotify", "Lego", "Volkswagen", "Siemens",
            "Nokia", "Philips", "Heineken", "Adidas", "Sony", "Honda", "Unilever", "Nestlé",
            "the Red Cross", "UNICEF", "the University of Tokyo", "Oxford University",
            "Harvard University", "the BBC", "Reuters", "the London Underground", "FIFA",
            "the International Olympic Committee", "Wikipedia", "Mozilla", "the Louvre museum",
            "the Smithsonian Institution", "Rolex", "Ferrari", "Michelin", "Carlsberg", "Ericsson",
            "Airbus", "Boeing", "Canon", "Panasonic", "Hyundai", "Tata Group", "Infosys",
            "Alibaba", "Baidu", "Shopify"]
    return [f"Search the web: in what year was {o} founded?" for o in orgs]


def web_calc() -> list[str]:
    cities = ["Tokyo", "Paris", "Lagos", "Mumbai", "Berlin", "São Paulo", "Toronto", "Cairo",
              "Sydney", "Seoul", "Madrid", "Nairobi", "Jakarta", "Lima", "Istanbul", "Bangkok",
              "Chicago", "Rome", "Manila", "Bogotá"]
    rng = random.Random(7)
    pairs = set()
    while len(pairs) < 45:
        a, b = rng.sample(cities, 2)
        pairs.add((a, b))
    return [f"Search the web for the populations of {a} and {b}, then compute the ratio of "
            f"the first to the second." for a, b in sorted(pairs)]


def direct() -> list[str]:
    concepts = ["photosynthesis", "inflation", "a black hole", "compound interest", "machine learning",
                "the water cycle", "supply and demand", "DNA replication", "a vaccine", "plate tectonics",
                "an index fund", "the greenhouse effect", "a blockchain", "opportunity cost", "entropy",
                "a recession", "natural selection", "the immune system", "a neural network", "osmosis",
                "public-key cryptography", "the Doppler effect", "a tariff", "an API", "gravity",
                "a credit score", "climate versus weather", "a placebo", "the scientific method",
                "a democracy", "renewable energy", "a virus versus a bacterium", "an algorithm",
                "carbon dating", "the stock market", "a hurricane", "antibiotic resistance",
                "the speed of light", "a mortgage", "biodiversity", "a semiconductor", "an ecosystem",
                "cognitive bias", "a GPS receiver", "the business cycle"]
    return [f"Explain {c} in two sentences." for c in concepts]


def web_calc_pairs() -> list[tuple[str, str]]:
    """The 45 city pairs of web_calc(), in the same order."""
    return [tuple(t.split("populations of ")[1].split(", then")[0].split(" and ")) for t in web_calc()]


# 2026-11-22: more variants so file_qa and web_calc can reach 30 calibration
# runs (the suite would run out at ~22 and ~25). Same templates and data.
def extra_file_qa() -> list[str]:
    t = [f"Read logs/server.log and count the WARN lines for the {s} service."
         for s in ("api", "auth", "payments", "search", "worker")]
    t += [f"Read support_tickets.csv and count the {p}-priority tickets that are closed."
          for p in ("high", "medium", "low")]
    t += [f"Read support_tickets.csv and count the {p}-priority tickets that are pending."
          for p in ("high", "medium")]
    return t


def extra_file_qa_2() -> list[str]:
    """2026-11-29 re-calibration after per-file statistics: at least 5 tasks per
    file, so each file gets its own samples."""
    t = [f"Read support_tickets.csv and count the open tickets for the {p} product."
         for p in ("widget", "sprocket", "gadget", "gizmo", "doohickey")]
    t += [f"Read support_tickets.csv and count the closed tickets for the {p} product."
          for p in ("widget", "sprocket", "gadget")]
    t += [f"Read sales.csv and compute the total revenue for the {r} region."
          for r in ("north", "south", "east", "west")]
    t += ["Read sales.csv and find the month with the highest total units."]
    t += [f"Read sales_2024.csv and compute the total units sold in the {r} region."
          for r in ("north", "south", "east", "west")]
    t += ["Read sales_2024.csv and find the region with the highest revenue in 2024-06."]
    t += [f"Read sales_2025.csv and compute the total revenue for the {r} region."
          for r in ("north", "south", "east", "west")]
    t += ["Read sales_2025.csv and find the month with the lowest total revenue."]
    t += [f"Read inventory.csv and list the products below their reorder level in the {w} warehouse."
          for w in ("north", "south", "west")]
    t += [f"Read inventory.csv and compute the total units on hand for the {p} product."
          for p in ("widget", "sprocket")]
    t += [f"Read employees.csv and compute the average salary of the {team} team."
          for team in ("sales", "ops", "support")]
    t += ["Read employees.csv and find who has been on the team the longest.",
          "Read employees.csv and count the employees who started after 2019."]
    t += [f"Read logs/server.log and count the ERROR lines for the {s} service." for s in ("api", "payments")]
    t += [f"Read logs/server.log and count the WARN lines for the {s} service." for s in ("auth", "worker")]
    t += ["Read logs/server.log and count the INFO lines for the search service."]
    t += ["Read notes/meeting.txt and list the action items with their owners.",
          "Read notes/standup_wed.txt and list who is working on which ticket."]
    return t


def extra_file_qa_3() -> list[str]:
    """2026-12-02 re-calibration after the repeat-read note: 40 new tasks, at
    least 5 per file read so far, none repeating an earlier task."""
    t = [f"Read support_tickets.csv and count the high-priority tickets for the {p} product."
         for p in ("widget", "sprocket", "gadget", "gizmo")]
    t += ["Read support_tickets.csv and count the pending tickets.",
          "Read support_tickets.csv and find the product with the most low-priority tickets."]
    t += [f"Read sales.csv and compute the total units for the {r} region." for r in ("north", "east")]
    t += ["Read sales.csv and find the region with the lowest total revenue.",
          "Read sales.csv and compute the average monthly revenue of the south region.",
          "Read sales.csv and find the month with the highest revenue in the west region."]
    t += [f"Read sales_2024.csv and compute the total revenue for the {r} region." for r in ("north", "west")]
    t += ["Read sales_2024.csv and find the month with the most units sold.",
          "Read sales_2024.csv and compute the average monthly units of the east region.",
          "Read sales_2024.csv and find the region with the lowest units in 2024-03."]
    t += [f"Read sales_2025.csv and compute the average monthly units of the {r} region." for r in ("south", "east")]
    t += ["Read sales_2025.csv and find the region with the highest total units.",
          "Read sales_2025.csv and compute the average monthly revenue of the north region.",
          "Read sales_2025.csv and find the month with the highest revenue in the east region."]
    t += [f"Read inventory.csv and compute the total units on hand in the {w} warehouse."
          for w in ("north", "south", "east")]
    t += ["Read inventory.csv and find the product with the most units on hand overall.",
          "Read inventory.csv and count the rows where on hand is below the reorder level."]
    t += [f"Read employees.csv and count the employees in the {team} team." for team in ("sales", "ops")]
    t += ["Read employees.csv and find the highest salary and who earns it.",
          "Read employees.csv and compute the average start year of the support team.",
          "Read employees.csv and list the employees who started in 2021 or later."]
    t += [f"Read logs/server.log and count all lines for the {s} service." for s in ("auth", "search")]
    t += ["Read logs/server.log and find the service with the most WARN lines.",
          "Read logs/server.log and count the INFO lines for the payments service.",
          "Read logs/server.log and find the service with the fewest ERROR lines."]
    t += ["Read notes/incident_report.txt and say how long the incident lasted and what caused it.",
          "Read notes/retro.txt and list what went well and what went badly.",
          "Read notes/meeting.txt and list the decisions that were made.",
          "Read notes/standup_mon.txt and list who is blocked and on what."]
    return t


def extra_web_calc() -> list[str]:
    cities = ["Tokyo", "Paris", "Lagos", "Mumbai", "Berlin", "São Paulo", "Toronto", "Cairo",
              "Sydney", "Seoul", "Madrid", "Nairobi", "Jakarta", "Lima", "Istanbul", "Bangkok",
              "Chicago", "Rome", "Manila", "Bogotá"]
    used = set(web_calc_pairs())
    rng = random.Random("web_calc extra 2026-11-22")
    pairs: list[tuple[str, str]] = []
    while len(pairs) < 8:
        a, b = rng.sample(cities, 2)
        if (a, b) not in used and (a, b) not in pairs:
            pairs.append((a, b))
    return [f"Search the web for the populations of {a} and {b}, then compute the ratio of "
            f"the first to the second." for a, b in pairs]


ADDITIONS = {"file_qa": lambda: extra_file_qa() + extra_file_qa_2() + extra_file_qa_3(), "web_calc": extra_web_calc}


def main() -> None:
    types = {   # name: (tasks, tools expected, token budget per run)
        "file_qa": (file_qa(), ["file_reader"], 20_000),
        "web_fact": (web_fact(), ["web_search"], 20_000),
        "web_calc": (web_calc(), ["web_search", "calculator"], 30_000),   # median ~12,700
        "direct": (direct(), [], 20_000),
    }
    suite = {"version": 1, "types": {}}
    for name, (tasks, tools, budget) in types.items():
        random.Random(name).shuffle(tasks)
        suite["types"][name] = {
            "expected_tools": tools,   # used to decide when warm-up is over
            "budget": budget,
            "variants": [{"id": f"{name}-{i:03d}", "task": t} for i, t in enumerate(tasks)],
        }
        if name in ADDITIONS:                     # appended, never shuffled in
            variants = suite["types"][name]["variants"]
            variants += [{"id": f"{name}-{len(variants) + i:03d}", "task": t}
                         for i, t in enumerate(ADDITIONS[name]())]
    out = ROOT / "tasks" / "suite.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(suite, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: len(v["variants"]) for k, v in suite["types"].items()})


if __name__ == "__main__":
    main()

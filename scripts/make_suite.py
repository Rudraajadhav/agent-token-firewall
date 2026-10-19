"""Regenerate tasks/suite.json: four task types, ~45 templated variants each.

Variants are shuffled within each type (fixed seed) so early runs already
cover the spread of each type. Calibration assumes later tasks resemble
these, so keep new tasks within the same templates.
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
    out = ROOT / "tasks" / "suite.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(suite, indent=1, ensure_ascii=False))
    print({k: len(v["variants"]) for k, v in suite["types"].items()})


if __name__ == "__main__":
    main()

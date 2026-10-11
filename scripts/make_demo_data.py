"""Regenerate the synthetic files in examples/data (deterministic)."""
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "examples" / "data"
REGIONS = ["north", "south", "east", "west"]
PRODUCTS = ["widget", "gadget", "gizmo", "doohickey", "sprocket"]


def sales(year: int, months: int, rng: random.Random) -> str:
    rows = ["month,region,revenue,units"]
    for m in range(1, months + 1):
        for region in REGIONS:
            units = rng.randint(80, 400)
            rows.append(f"{year}-{m:02d},{region},{units * rng.randint(40, 90)},{units}")
    return "\n".join(rows) + "\n"


def main() -> None:
    rng = random.Random(2026)
    (DATA / "notes").mkdir(parents=True, exist_ok=True)
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    (DATA / "sales_2024.csv").write_text(sales(2024, 12, rng))
    (DATA / "sales_2025.csv").write_text(sales(2025, 12, rng))
    (DATA / "sales.csv").write_text(sales(2026, 6, rng))
    inv = ["product,warehouse,on_hand,reorder_level"]
    for p in PRODUCTS:
        for w in REGIONS:
            inv.append(f"{p},{w},{rng.randint(0, 500)},{rng.choice([50, 100, 150])}")
    (DATA / "inventory.csv").write_text("\n".join(inv) + "\n")
    tickets = ["id,opened,priority,status,product"]
    for i in range(1, 61):
        tickets.append(f"T{i:03d},2026-09-{rng.randint(1, 30):02d},"
                       f"{rng.choice(['low', 'medium', 'high'])},"
                       f"{rng.choice(['open', 'closed', 'closed', 'pending'])},{rng.choice(PRODUCTS)}")
    (DATA / "support_tickets.csv").write_text("\n".join(tickets) + "\n")
    names = ["Priya", "Marco", "Aiko", "Tomas", "Lena", "Omar", "Grace", "Ivan"]
    emp = ["name,team,start_year,salary"]
    for n in names:
        emp.append(f"{n},{rng.choice(['sales', 'support', 'ops'])},{rng.randint(2015, 2025)},"
                   f"{rng.randint(55, 140) * 1000}")
    (DATA / "employees.csv").write_text("\n".join(emp) + "\n")
    (DATA / "notes" / "meeting.txt").write_text(
        "Weekly sync, 2026-10-05\n\n"
        "- Revenue for Q1 came in above plan in the north region; south is flat.\n"
        "- Priya to send the updated forecast by Friday.\n"
        "- Marco to check whether the south price change caused the dip.\n"
        "- Next sync moves to Tuesday.\n")
    (DATA / "notes" / "standup_mon.txt").write_text(
        "Standup, Monday\n\nAiko: finished the inventory import; blocked on warehouse west data.\n"
        "Tomas: fixing ticket T014; will pair with Lena.\nLena: on call this week.\n"
        "Action: Omar to get west warehouse access for Aiko by Wednesday.\n")
    (DATA / "notes" / "standup_wed.txt").write_text(
        "Standup, Wednesday\n\nAiko: west data arrived, import done.\n"
        "Tomas: T014 closed; starting T022.\nGrace: drafting Q3 pricing memo, due Friday.\n"
        "Action: Ivan to review the pricing memo before it goes out.\n")
    (DATA / "notes" / "retro.txt").write_text(
        "Sprint retro\n\nWent well: faster ticket triage, inventory import shipped.\n"
        "Went badly: two missed handoffs, on-call pages at night.\n"
        "Actions: Lena to write an on-call runbook; Marco to add a handoff checklist; "
        "team to review both next sprint.\n")
    (DATA / "notes" / "incident_report.txt").write_text(
        "Incident 2026-09-18: checkout errors\n\nStart 14:02 UTC, resolved 14:47 UTC (45 minutes).\n"
        "Impact: about 6% of checkouts failed in the east region.\n"
        "Cause: an expired TLS certificate on the payments proxy.\n"
        "Follow-ups: Omar to automate certificate renewal; Grace to add an expiry alert.\n")
    levels = ["INFO"] * 8 + ["WARN"] * 3 + ["ERROR"]
    services = ["api", "auth", "payments", "search", "worker"]
    log = []
    for i in range(400):
        lvl, svc = rng.choice(levels), rng.choice(services)
        log.append(f"2026-10-0{1 + i // 100}T{(i * 7) % 24:02d}:{(i * 13) % 60:02d}:00Z {lvl} {svc} "
                   f"request_id={rng.randint(10**5, 10**6)} latency_ms={rng.randint(5, 900)}")
    (DATA / "logs" / "server.log").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()

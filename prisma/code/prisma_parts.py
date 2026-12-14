"""Split the records left for screening into part files for the screening runs.

Records are shuffled with a fixed seed and split into 10 batches of parts with at most 50 records each
(b01_p01.txt ...). A random sample of 300 records, drawn with a second seed, is written once more as
v_p01.txt ... for a blind second screening. Abstracts are cut at 2,000 characters. The part files hold
copyrighted abstracts and stay in prisma/private/parts, outside the public release.

Usage: python -I prisma_parts.py
"""
import json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, PRIV = ROOT / "prisma" / "data", ROOT / "prisma" / "private"
OUT = PRIV / "parts"
N_BATCH, PART, N_VAL, CUT = 10, 50, 300, 2000


def block(r, extra):
    ab = r["abstract"] or (extra.get(r["id"]) or {}).get("abstract") or ""
    ab = ab[:CUT] if ab else "(no abstract)"
    return (f"### {r['id'].rsplit('/', 1)[-1]}\nYear: {r['year']} | Type: {r['type']} | Venue: {r['venue'] or 'not recorded'}\n"
            f"Title: {r['title']}\nAbstract: {ab}\n")


def write(name, rows, extra):
    (OUT / name).write_text("\n".join(block(r, extra) for r in rows), encoding="utf-8")


def main():
    recs = json.loads((DATA / "prisma_screening_input.json").read_text(encoding="utf-8"))["records"]
    extra = json.loads((PRIV / "abstracts.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(recs, key=lambda r: r["id"])
    random.Random(2026).shuffle(order)
    size = -(-len(order) // N_BATCH)
    plan = {}
    for b in range(N_BATCH):
        batch = order[b * size:(b + 1) * size]
        for p in range(0, len(batch), PART):
            name = f"b{b + 1:02d}_p{p // PART + 1:02d}.txt"
            write(name, batch[p:p + PART], extra)
            plan[name] = len(batch[p:p + PART])
    val = random.Random(7).sample(sorted(recs, key=lambda r: r["id"]), N_VAL)
    for p in range(0, N_VAL, PART):
        name = f"v_p{p // PART + 1:02d}.txt"
        write(name, val[p:p + PART], extra)
        plan[name] = len(val[p:p + PART])
    (DATA / "prisma_parts_plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(len(plan), "part files;", sum(v for k, v in plan.items() if k.startswith("b")), "records in batches")
    for b in range(1, N_BATCH + 1):
        names = [k for k in plan if k.startswith(f"b{b:02d}_")]
        print(f"b{b:02d}", len(names), "parts", sum(plan[k] for k in names), "records")


if __name__ == "__main__":
    main()

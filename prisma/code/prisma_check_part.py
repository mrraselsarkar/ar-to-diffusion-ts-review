"""Check screening outputs against their part files.

Usage: python -I prisma_check_part.py b03          (checks every part of batch 3, or v for the validation set)
Prints one line per part: OK, or what is wrong (missing or extra ids, bad keys or values).
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS, OUT = ROOT / "prisma" / "private" / "parts", ROOT / "prisma" / "screen_out"
KEYS = {"id", "decision", "reason", "kind", "family", "pretrained", "domain", "note"}
DOMAINS = {"energy", "weather_climate", "traffic_mobility", "finance_economics", "health", "general", "other"}


def check(part):
    ids = re.findall(r"^### (W\d+)", part.read_text(encoding="utf-8"), re.M)
    out = OUT / (part.stem + ".jsonl")
    if not out.exists():
        return "missing output file"
    rows, errs = [], []
    for k, ln in enumerate(out.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError as e:
            errs.append(f"line {k}: bad JSON ({e})")
            continue
        rows.append(d)
        if set(d) != KEYS:
            errs.append(f"line {k}: keys {sorted(d)}")
            continue
        if d["decision"] == "include":
            if d["reason"] is not None or d["kind"] not in ("primary", "review") \
                    or d["family"] not in ("diffusion", "flow", "foundation", "llm") or d["domain"] not in DOMAINS:
                errs.append(f"line {k}: bad include codes {d}")
            elif d["family"] in ("diffusion", "flow") and d["pretrained"] not in (True, False):
                errs.append(f"line {k}: pretrained must be true or false for {d['family']}")
            elif d["family"] in ("foundation", "llm") and d["pretrained"] is not None:
                errs.append(f"line {k}: pretrained must be null for {d['family']}")
        elif d["decision"] == "exclude":
            if d["reason"] not in ("not_study", "not_forecast", "other_target", "other_model") \
                    or any(d[x] is not None for x in ("kind", "family", "pretrained", "domain")):
                errs.append(f"line {k}: bad exclude codes {d}")
        else:
            errs.append(f"line {k}: decision {d['decision']!r}")
    got = [d.get("id") for d in rows]
    if got != ids:
        miss, extra = set(ids) - set(got), set(got) - set(ids)
        errs.append(f"ids differ from the part: {len(miss)} missing {sorted(miss)[:3]}, {len(extra)} extra {sorted(extra)[:3]}, "
                    f"same order: {got == ids}")
    return "OK" if not errs else "; ".join(errs[:6])


def main():
    tag = sys.argv[1]
    parts = sorted(PARTS.glob(f"{tag}_p??.txt"))
    for p in parts:
        print(p.stem, check(p))


if __name__ == "__main__":
    main()

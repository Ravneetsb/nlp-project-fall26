"""
Join Direct Marian and Glossary-guided Marian outputs side by side, by input id.

    python3 src/join_results.py
    python3 src/join_results.py --marian data/study/marian/written.direct.csv \
        --glossary data/study/marian/written.glossary.csv --out data/study/marian/written.comparison.csv

Works whether the translations are in an 'fr' column (runs with --add-fr) or in
'marian' / 'glossary_guided_marian' columns. Only the standard library is used.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAVED_RESULTS = ROOT / "data/shared/results/marian"
DEFAULT_OUTPUT = ROOT / "data/study/marian/written.comparison.csv"

# Input columns carried over when present, in this order.
KEEP = ["id", "bucket", "idiom", "sense", "meaning", "en"]
GLOSSARY_INFO = ["glossary_expressions", "constraint_method", "fallback"]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def translation(row, condition):
    """The system's French: its own column if present, else 'fr' (written by --add-fr)."""
    return row[condition] if condition in row else row.get("fr", "")


def main():
    ap = argparse.ArgumentParser(description="Join Direct and Glossary-guided Marian results by id.")
    ap.add_argument("--marian", type=Path, default=SAVED_RESULTS / "idiom-test-set.marian.csv",
                    help="Direct Marian output CSV")
    ap.add_argument("--glossary", type=Path, default=SAVED_RESULTS / "idiom-test-set.glossary.csv",
                    help="Glossary-guided Marian output CSV")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--glossary-info", action="store_true",
                    help=f"also include {', '.join(GLOSSARY_INFO)} from the glossary output")
    args = ap.parse_args()

    direct = read(args.marian)
    glossary = {r["id"]: r for r in read(args.glossary)}
    missing = [r["id"] for r in direct if r["id"] not in glossary]
    if missing or len(glossary) != len(direct):
        sys.exit(f"The two files don't have the same ids (e.g. {missing[:3]}); "
                 "run both systems on the same input file.")

    keep = [c for c in KEEP if c in direct[0]]
    extra = GLOSSARY_INFO if args.glossary_info else []
    fields = keep + ["direct_marian", "glossary_guided_marian", "same_output"] + extra
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in direct:
            g = glossary[r["id"]]
            d_fr, g_fr = translation(r, "marian"), translation(g, "glossary_guided_marian")
            w.writerow({**{c: r[c] for c in keep}, "direct_marian": d_fr, "glossary_guided_marian": g_fr,
                        "same_output": "yes" if d_fr == g_fr else "no",
                        **{c: g.get(c, "") for c in extra}})
    print(f"Wrote {len(direct)} rows to {args.out}")


if __name__ == "__main__":
    main()

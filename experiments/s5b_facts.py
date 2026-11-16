"""S5b, step 1 — candidate facts that no earlier experiment used. No model, no network.

SPEC — fixed 2026-11-11 before any S5b prompt was built. The implementer must not edit this
docstring. Standard library only; run as `python -I experiments/s5b_facts.py` (the PopQA table
is downloaded data).

Reads data/popqa/test.tsv with the same row parsing as experiments/s1_facts.py. TEMPLATES and
usable() are taken from experiments/s1_facts.py, loaded by file path (python -I does not put the
script's directory on sys.path); they are not copied or changed.

A row is a candidate if
  - usable(row) is true;
  - its id is not in results/phaseA/s1_facts.json and its subject string is not the subject of
    any fact there (S1 and S5a used those 1,525 facts);
  - no earlier row in file order has the same subject string (one row per subject overall).

For each relation in TEMPLATES order the candidates are shuffled with one random.Random(1)
generator shared by all relations (relations in TEMPLATES order, rows in file order before the
shuffle).

Writes results/phaseA/s5b_candidates.json:
  {"source": "akariasai/PopQA test.tsv", "seed": 1, "templates": TEMPLATES,
   "candidates": {relation: [row, ...]}}
with every row holding id, subj, prop, obj, s_pop, o_pop, answers and
prompt = TEMPLATES[prop].format(s=subj.strip()).
Prints the number of candidates per relation.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random


def load_s1_facts(path):
    """experiments/s1_facts.py as a module, loaded by file path (TEMPLATES, usable)."""
    spec = importlib.util.spec_from_file_location("s1_facts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--popqa", default="data/popqa/test.tsv")
    ap.add_argument("--s1-facts", default="results/phaseA/s1_facts.json")
    ap.add_argument("--s1-script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "s1_facts.py"))
    ap.add_argument("--out", default="results/phaseA/s5b_candidates.json")
    args = ap.parse_args()
    print(f"docstring sha256 {hashlib.sha256(__doc__.encode()).hexdigest()[:16]}", flush=True)

    s1 = load_s1_facts(args.s1_script)
    TEMPLATES, usable = s1.TEMPLATES, s1.usable

    rows = []                                              # row parsing as in s1_facts.main()
    with open(args.popqa, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append(dict(id=int(r["id"]), subj=r["subj"], prop=r["prop"], obj=r["obj"],
                             s_pop=int(r["s_pop"]), o_pop=int(r["o_pop"]),
                             answers=json.loads(r["possible_answers"])))

    used = json.load(open(args.s1_facts))["facts"]
    used_ids = {f["id"] for f in used}
    used_subj = {f["subj"] for f in used}

    seen = set()                                           # subjects of every earlier row
    by_rel = {prop: [] for prop in TEMPLATES}
    for r in rows:
        earlier = r["subj"] in seen
        seen.add(r["subj"])
        if earlier or not usable(r) or r["id"] in used_ids or r["subj"] in used_subj:
            continue
        if r["prop"] in by_rel:
            by_rel[r["prop"]].append(r)

    rng = random.Random(1)
    candidates = {}
    for prop in TEMPLATES:
        rs = by_rel[prop]                                  # file order
        rng.shuffle(rs)
        candidates[prop] = [dict(id=r["id"], subj=r["subj"], prop=r["prop"], obj=r["obj"],
                                 s_pop=r["s_pop"], o_pop=r["o_pop"], answers=r["answers"],
                                 prompt=TEMPLATES[prop].format(s=r["subj"].strip())) for r in rs]

    with open(args.out, "w") as f:
        json.dump({"source": "akariasai/PopQA test.tsv", "seed": 1, "templates": TEMPLATES,
                   "candidates": candidates}, f, indent=1)
    print(f"{len(rows)} PopQA rows; {len(used)} S1 facts excluded by id and subject")
    for prop in TEMPLATES:
        print(f"  {prop:<15} {len(candidates[prop]):>5}")
    print(f"  {'total':<15} {sum(len(v) for v in candidates.values()):>5}")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()

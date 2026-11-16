"""S1, step 1 — pick the facts and count their subjects in the Pile.

Reads the PopQA table (Mallen et al. 2023; data/popqa/test.tsv, downloaded from
huggingface.co/datasets/akariasai/PopQA), samples facts evenly over Wikipedia
popularity inside each relation, turns each into a cloze prompt, and asks the
public infini-gram API for two exact-match counts in the Pile training set
(index v4_piletrain_llama), the corpus the Pythia models were trained on:

    count_s    occurrences of the subject string (exact)
    count_so   subject AND object within 1000 tokens of each other, with the
               API's widest settings (max_clause_freq 500000, max_diff_tokens
               1000). Exact unless the object occurs more than 500,000 times;
               beyond that the API subsamples the object's documents and the
               count is a noisy estimate that is often zero for a rare subject.
               The flag is kept. The API's defaults (50,000 and 100 tokens)
               returned zero for pairs that do co-occur, so they are not used.

Only the entity strings of a public dataset are sent. Requests are sequential
(all subjects first, then the pairs), about one every 1.5 s, cached, and
resumable; the endpoint throttles bursts with HTTP 403, which is waited out.
Standard library only; run as

    python -I experiments/s1_facts.py            # fetch the counts
    python -I experiments/s1_facts.py --offline  # write the facts with whatever is cached

Every choice below (templates, filters, strata) was fixed before any model was
run on these prompts.
"""

import argparse
import csv
import json
import math
import os
import random
import time
import urllib.error
import urllib.request

API = "https://api.infini-gram.io/"
INDEX = "v4_piletrain_llama"

# The subject is never the first token: position 0 has an outlier norm in Pythia and
# the lens was not fitted on it. The object is the next thing the sentence asks for.
TEMPLATES = {
    "capital": "The capital of {s} is",
    "capital of": "The city of {s} is the capital of",
    "place of birth": "The birthplace of {s} is the city of",
    "country": "The country where {s} is located is",
    "author": "The author of {s} is",
    "director": "The director of {s} is",
    "producer": "The producer of {s} is",
    "screenwriter": "The screenwriter of {s} is",
    "composer": "The composer of {s} is",
    "father": "The father of {s} is",
    "mother": "The mother of {s} is",
    "occupation": "The occupation of {s} is",
    "genre": "The genre of {s} is",
    "sport": "The sport played by {s} is",
    "religion": "The religion of {s} is",
    "color": "The color of {s} is",
}
SINGLE_WORD_OK = {"capital", "capital of", "country"}     # place names; elsewhere a one-word
POP_EDGES = (2.0, 3.0, 4.0, 5.0)                          # subject is too often a common word


def usable(row) -> bool:
    s, answers = row["subj"].strip(), [a.lower() for a in row["answers"]]
    if len(s) < 3 or "\t" in s or "\n" in s or " AND " in s or " OR " in s:
        return False                                      # AND / OR are query operators
    if " AND " in row["obj"] or " OR " in row["obj"]:
        return False
    if len(s.split()) < 2 and row["prop"] not in SINGLE_WORD_OK:
        return False
    low = s.lower()
    return not any(a in low or low in a for a in answers if a)   # the answer is not in the prompt


def sample(rows, per_relation, seed):
    rng = random.Random(seed)
    picked, seen = [], set()
    for prop in TEMPLATES:
        strata = [[] for _ in range(len(POP_EDGES) + 1)]
        for r in rows:
            if r["prop"] == prop and usable(r):
                strata[sum(math.log10(max(r["s_pop"], 1)) >= e for e in POP_EDGES)].append(r)
        for s in strata:
            rng.shuffle(s)
        chosen = []
        while len(chosen) < per_relation and any(strata):  # round-robin over popularity strata
            for s in strata:
                while s:
                    r = s.pop()
                    if r["subj"] not in seen:              # one fact per subject overall
                        seen.add(r["subj"])
                        chosen.append(r)
                        break
                if len(chosen) == per_relation:
                    break
        picked += chosen
    return picked


CNF = {"max_clause_freq": 500000, "max_diff_tokens": 1000}
PAIR_TAG = " |mcf=500000|mdt=1000"                        # cache key suffix for the pair counts


def count(query, cache, pause, pair=False, offline=False):
    key = query + PAIR_TAG if pair else query
    if key in cache or offline:
        return cache.get(key)
    payload = {"index": INDEX, "query_type": "count", "query": query, **(CNF if pair else {})}
    req = urllib.request.Request(API, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(6):
        wait = 2.0 * 2 ** attempt
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                out = json.loads(resp.read())
            if "count" in out:
                cache[key] = {"count": int(out["count"]), "approx": bool(out.get("approx", False))}
                time.sleep(pause)
                return cache[key]
            err = out.get("error", str(out))[:200]
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code in (403, 429):                       # throttled: stand well back
                wait = 120.0 * (attempt + 1)
                print(f"  throttled ({err}); waiting {wait:.0f}s", flush=True)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            err = repr(e)[:200]
        time.sleep(wait)
    print(f"  gave up on {query!r}: {err}", flush=True)
    return None                                            # not cached: retried on the next run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--popqa", default="data/popqa/test.tsv")
    ap.add_argument("--out", default="results/phaseA/s1_facts.json")
    ap.add_argument("--cache", default="results/phaseA/s1_counts_cache.json")
    ap.add_argument("--per-relation", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between API requests")
    ap.add_argument("--dry", action="store_true", help="sample and print; no API requests")
    ap.add_argument("--offline", action="store_true", help="write the facts from the cache only")
    args = ap.parse_args()

    rows = []
    with open(args.popqa, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append(dict(id=int(r["id"]), subj=r["subj"], prop=r["prop"], obj=r["obj"],
                             s_pop=int(r["s_pop"]), o_pop=int(r["o_pop"]),
                             answers=json.loads(r["possible_answers"])))
    facts = sample(rows, args.per_relation, args.seed)
    for r in facts:
        r["prompt"] = TEMPLATES[r["prop"]].format(s=r["subj"].strip())
    by = {}
    for r in facts:
        by.setdefault(r["prop"], []).append(r)
    print(f"{len(rows)} PopQA rows -> {len(facts)} facts")
    for prop, rs in by.items():
        pops = sorted(x["s_pop"] for x in rs)
        print(f"  {prop:<15} {len(rs):>4}   page views: min {pops[0]}, median "
              f"{pops[len(pops) // 2]}, max {pops[-1]}   e.g. {rs[0]['prompt']!r} -> {rs[0]['obj']!r}")
    if args.dry:
        return

    cache = json.load(open(args.cache)) if os.path.exists(args.cache) else {}
    jobs = [(r["subj"].strip(), False) for r in facts]
    jobs += [(f"{r['subj'].strip()} AND {r['obj'].strip()}", True) for r in facts]
    t0, before = time.time(), len(cache)
    for i, (query, pair) in enumerate(jobs):
        count(query, cache, args.pause, pair, args.offline)
        if not args.offline and ((i + 1) % 100 == 0 or i + 1 == len(jobs)):
            with open(args.cache, "w") as f:
                json.dump(cache, f)
            print(f"  {i + 1}/{len(jobs)} queries, {len(cache) - before} new requests, "
                  f"{time.time() - t0:.0f}s", flush=True)
    for r in facts:
        s, o = r["subj"].strip(), r["obj"].strip()
        cs, cso = cache.get(s), cache.get(f"{s} AND {o}" + PAIR_TAG)
        r["count_s"] = None if cs is None else cs["count"]
        r["count_so"] = None if cso is None else cso["count"]
        r["count_so_approx"] = None if cso is None else cso["approx"]
    with open(args.out, "w") as f:
        json.dump(dict(index=INDEX, source="akariasai/PopQA test.tsv", seed=args.seed,
                       per_relation=args.per_relation, templates=TEMPLATES, cnf=CNF, facts=facts),
                  f, indent=1)
    print(f"written {args.out}; subject count missing for "
          f"{sum(r['count_s'] is None for r in facts)}, pair count missing for "
          f"{sum(r['count_so'] is None for r in facts)}, pair count approximate for "
          f"{sum(bool(r['count_so_approx']) for r in facts)}")


if __name__ == "__main__":
    main()

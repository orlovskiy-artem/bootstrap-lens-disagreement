"""Run from the worktree root after computing both sets of estimates."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

root = Path("revision_results")
def load(name):
    return json.loads((root / name).read_text())

def require(test, message):
    if not test:
        raise ValueError(message)

def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

inputs = json.loads(Path("revision_checks/inputs.json").read_text())
for filename, sha in inputs.items():
    require(digest(filename) == sha, filename)
early = load("validation/early.json")["rows"]
u = load("splits/a1_utility.json")
f = load("splits/a1_fresh.json")
x = load("splits/a1_fresh_explore.json")
checks = []
rows = []
counts = {key: 0 for key in ["1", "2", "3", "4a", "4b"]}
def compare(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, equal_nan=False)
    checks.extend(abs(np.asarray(actual) - expected).tolist())

for layer in map(str, range(8, 21)):
    independent = early[layer]
    transfer = f["part_a"][layer]["T1"]
    values = {"1": u["part1"][layer]["T1"]["G_FULL"]["0.2"],
              "2": transfer["G_FULL"]["0.2"],
              "3": f["part_b"][layer]["S1"]["G_FULL1"]["0.2"],
              "4a": x["E5"][layer]["e B1+norm vs B1"]["G"],
              "4b": x["E3"][layer]["b + s_est_norm"]["G"]}
    for key, gain in values.items():
        label = key if key == "2" else key + "_purged"
        compare(gain, independent[label])
        ratio = transfer["R_ratio"]["0.2"]["FULL"] if key == "2" else independent[label + "_ratio"]
        strong = gain[0] >= .05 and gain[1] > 0 and (key == "1" or (ratio[0] <= .95 and ratio[2] < 1))
        counts[key] += int(strong)
        rows.append([key, layer, *independent[key], *gain, *ratio, strong])
require(list(counts.values()) == [13, 13, 13, 12, 0], counts)
diagnostics = list((root / "splits").glob("*.folds.json"))
require(len(diagnostics) == 4, "Missing split diagnostics")
for item in diagnostics:
    folds = json.loads(item.read_text())["folds"]
    require(len(folds) == 5 and all(d["shared_windows_after"] == d["shared_documents_after"] == 0 for d in folds), item)
risk = load("validation/risks.json")
require(max(risk["max_errors"].values()) < 1e-12, risk["max_errors"])
score = load("scoring/corrected/rescore.json")
for name, sha in score["inputs"].items():
    require(inputs[name] == sha, name)
require(digest("experiments/rescore_cached_facts.py") == score["script_sha256"], "Stale rescoring script")
require(digest("src/bayeslens/scoring.py") == score["matcher_sha256"], "Stale scoring policy")
facts = load("validation/facts.json")["primary_partial_points"]["primary"]["points"]
gates = {}
for method, result in score["primary_14b"].items():
    gates[method] = result["gate_passed"]
    layers = result["per_layer"]
    require(set(layers) == {"8","12","16","20"} and len(layers["8"]) == 5, method)
    for name in layers["8"]:
        hits = [0, 0]
        for layer, estimates in layers.items():
            v = estimates[name]
            lo, hi = v["ci95"]
            require(v["valid_bootstraps"] == 1000, (name, layer))
            hits[0] += int(v["rho"] >= .10 and lo > 0)
            hits[1] += int(v["rho"] <= -.10 and hi < 0)
            if method == "lexical":
                val = facts[name + "/" + layer]
                compare([v["rho"], lo, hi], [val["computed"], *val["interval"]])
        require(max(hits) < 3, (method, name, hits))
require(gates == {"lexical":True,"strict":False,"strict_article":True}, gates)
with (root / "comparison.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow("row layer original lo_original hi_original revised lo_revised hi_revised risk_ratio lo_ratio hi_ratio strong".split())
    writer.writerows(rows)
report = dict(input_files=len(inputs), matched_scalars=len(checks), max_abs_error=max(checks),
              strong_layers=counts, risk_comparisons=risk["comparisons"], risk_error=risk["max_errors"],
              fewshot_gate=gates, same_direction_passes=0)
print(json.dumps(report, indent=2))
(root / "validation/verified.json").write_text(json.dumps(report, indent=2)+"\n")

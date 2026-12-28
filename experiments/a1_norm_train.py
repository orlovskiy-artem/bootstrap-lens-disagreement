"""A1, objective dependence — a bootstrap ensemble of translators trained on the tuned-lens objective.

Why. The sixth log entry of 2026-11-11 found, after its output had been seen, that the norm of a
single ridge translator's estimate of the final state reproduces the flagging gain that the ridge
ensemble's disagreement had shown; with that norm in the baseline the ensemble adds 0.3% to 1.6%.
A ridge translator is a regression onto the final state, so the norm of its estimate is anchored
by its objective. A translator trained to match the model's output distribution is not anchored
that way: the final LayerNorm removes the scale of its estimate. This script trains such
translators, so that experiments/a1_norm_measure.py and experiments/a1_norm_analysis.py can ask
whether the result depends on the ridge construction (the review's proposal:
results/phaseA/review_codex_2026-11-11.txt, fifth message, F.2).

SPEC — fixed 2026-11-12 before any training. The implementer must not edit this docstring. The
script prints the sha256 of this docstring when it starts. Model EleutherAI/pythia-410m, CPU
only, activations held in memory only (D-04), nothing written except the outputs named below.

Same text and same bootstrap draws as the ridge ensemble; only the objective differs
-------------------------------------------------------------------------------------
Text: exactly the windows the ridge lens was fitted on. As in experiments/step2_ridge_lens.py:
the texts of NeelNanda/pile-10k, order = doc_order(len(texts), seed 0),
front = order[:-HELDOUT_DOCS], windows_from_docs(tok, front, 512, 2_000_000). Assert that this
gives 3,906 windows and that the number of documents consumed equals lens.meta["docs_used"] of
results/phaseA/lens_K16_m32_seed0.pt (1,793). Chunk c (0..31) is the windows
[122·c, 122·(c+1)); windows 3904 and 3905 are not used, as in the ridge fit.

Positions: in every window, 128 positions drawn among those that are not sink tokens (sink_mask
with the ridge lens's medians; the last position of a window is eligible, as in the ridge fit),
with torch.randperm on a torch.Generator seeded with 2, windows in order, in batches of 8
windows. For every drawn position keep h_8, h_14, h_19 and h_L (float32, in memory). This is
the cache; N is its number of positions.

Bootstrap draws: those of bayeslens.lens.ensemble.fit_ensemble with k = 16, seed 0, 32 of 32
chunks: rng = np.random.default_rng(0); counts[j] = np.bincount(rng.integers(0, 32, size=32),
minlength=32) for j = 0..15, drawn in that order. Member j gives every cached position of chunk
c the weight counts[j, c]. The all-data translator gives every position the weight 1.
The script must assert that these counts are the ridge ensemble's own: re-solve ridge members
0 and 15 at layer 14 from the chunk statistics (results/phaseA/stats) with these counts
(ridge_solve, lam_rel from the lens meta) and require the largest absolute difference from
lens.w[j, 14] to be below 1e-3 of the largest absolute entry of lens.w[j, 14].

Translators
-----------
Layers 8, 14 and 19. Seventeen translators per layer: index 0 is the all-data translator,
indices 1..16 are the bootstrap members. Same form as the ridge lens:
estimate = h_l + [h_l, 1] · W, with W [1025, 1024] float32, initialised to zero (the logit
lens). Reading: the model's own final LayerNorm and unembedding, frozen, float32.
Loss of translator m on a batch: sum_b w_mb · KL(p_model,b ‖ p_m,b) / sum_b w_mb, where
p_model,b is the model's output distribution computed from the cached h_L of position b and
p_m,b is the reading of translator m there. This is the tuned-lens objective. No weight decay.

Batches: one fixed permutation of the cached positions (np.random.default_rng(3)); step s uses
positions perm[1024·s : 1024·(s+1)]; steps = floor(N / 1024), one pass. Every translator sees
the same batch; translators differ only through the weights.

Two candidate optimisers, both with the learning rate decayed linearly,
lr_s = lr · (1 − s / steps):
  S  SGD with Nesterov momentum 0.9, lr 1.0, the gradient of each translator (one layer, one
     member) clipped to L2 norm 1 before the step. This is the recipe of the tuned-lens paper
     as recalled, not re-read, so it is not cited as such anywhere.
  A  Adam, betas (0.9, 0.999), eps 1e-8, lr 1e-3, no clipping.

Pilot — chooses the optimiser and touches only this fitting text. Validation positions: the
cached positions of windows whose index is a multiple of 16. For each candidate, train the
all-data translator alone (weights 1, three layers) on the other positions: the same
permutation with the validation positions removed, steps = floor(N_train / 1024). Report per
layer the mean validation KL of the logit lens (W = 0), of the ridge all-data translator
(lens.predict_point), of candidate S and of candidate A. Choose the candidate with the lower
sum over the three layers of the mean validation KL. If the chosen candidate's mean validation
KL is not below the logit lens's at all three layers, stop without training the ensemble and
say so.

Final run: all seventeen translators at the three layers, the chosen optimiser, every cached
position, one pass. Report every 50 steps the batch loss of the all-data translator per layer,
and at the end, per layer, on the validation positions (now in-sample), the mean KL of the
all-data translator and of the mean reading of the 16 members.

Output
------
results/phaseA/kl_lens_K16_seed0.pt, written with LensEnsemble.save: w_all [3, 1025, 1024] (the
all-data translators, rows in the order of layers 8, 14, 19), w [16, 3, 1025, 1024], the
medians of the ridge lens, and meta holding layers = [8, 14, 19], the objective, the chosen
optimiser, both pilot results, steps, batch size, positions per window, N, the bootstrap
counts, the seeds, the ridge lens path and this docstring's hash. LensEnsemble.predict_point(h, i)
and predict_members(h, i) then work with i = 0, 1, 2 for layers 8, 14, 19.
stdout to results/phaseA/a1_norm_train.log.
Options: --windows N (first N windows only: smoke test; must be given an --out outside
results/), --threads, --out.

Limits. One layer at a time inside a step. Peak resident memory below 24 GB; the script reports
its peak. 16 threads at most, CPU only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision

from bayeslens.corpus import HELDOUT_DOCS, doc_order, windows_from_docs
from bayeslens.hooks import ResidualTap, lens_parts
from bayeslens.lens.ensemble import LensEnsemble, ridge_solve
from bayeslens.stats import ChunkStore, sink_mask, with_intercept

MODEL = "EleutherAI/pythia-410m"
DATASET = "NeelNanda/pile-10k"
RIDGE = "results/phaseA/lens_K16_m32_seed0.pt"
STATS = "results/phaseA/stats"
OUT = "results/phaseA/kl_lens_K16_seed0.pt"
CTX = 512
STATS_TOKENS = 2_000_000
N_WINDOWS = 3906
DOCS_USED = 1793
N_CHUNKS = 32
WPC = 122                       # windows per chunk
LAYERS = [8, 14, 19]
K = 16
M = K + 1                       # index 0: all-data translator; 1..16: members
POSITIONS = 128
POS_SEED = 2
PERM_SEED = 3
BOOT_SEED = 0
WINDOW_BATCH = 8
BATCH = 1024
VAL_EVERY = 16                  # validation windows: index % 16 == 0
GROUP = 4                       # translators per forward/backward group (memory)
EVAL_BATCH = 1024
CANDIDATES = {
    "S": dict(kind="SGD", lr=1.0, momentum=0.9, nesterov=True, clip=1.0),
    "A": dict(kind="Adam", lr=1e-3, betas=(0.9, 0.999), eps=1e-8, clip=None),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # kB -> GiB


# ---------------------------------------------------------------- text, counts, cache

def fitting_windows(tok):
    from datasets import load_dataset
    texts = load_dataset(DATASET, split="train")["text"]
    order = doc_order(len(texts), seed=0)
    front = [texts[i] for i in order[:-HELDOUT_DOCS]]
    win, used = windows_from_docs(tok, front, CTX, STATS_TOKENS)
    return win, used


def bootstrap_counts():
    rng = np.random.default_rng(BOOT_SEED)
    return np.stack([np.bincount(rng.integers(0, N_CHUNKS, size=N_CHUNKS), minlength=N_CHUNKS)
                     for _ in range(K)])                                      # [16, 32]


def check_counts(counts, ridge):
    xtx, xtr = ChunkStore(STATS).layer(14)
    c = torch.from_numpy(counts.astype(np.float64))
    out = {}
    for j in (0, 15):
        w = ridge_solve(torch.einsum("c,cpq->pq", c[j], xtx), torch.einsum("c,cpd->pd", c[j], xtr),
                        ridge.meta["lam_rel"])
        ref = ridge.w[j, 14]
        diff, scale = float((w - ref).abs().max()), float(ref.abs().max())
        assert diff < 1e-3 * scale, f"bootstrap counts differ from the ridge ensemble's (member {j})"
        out[j] = diff / scale
    return out


@torch.no_grad()
def build_cache(model, win, medians, n_windows):
    """h_8, h_14, h_19, h_L at 128 non-sink positions per window.  [4, N, d] float32, window [N]."""
    keep_layers = LAYERS + [model.config.num_hidden_layers]
    gen = torch.Generator().manual_seed(POS_SEED)
    d = model.config.hidden_size
    cache = torch.empty(len(keep_layers), n_windows * POSITIONS, d, dtype=torch.float32)
    window = np.empty(n_windows * POSITIONS, dtype=np.int64)
    pos = np.empty(n_windows * POSITIONS, dtype=np.int64)
    n, t0, sinks, seen = 0, time.time(), 0, 0
    for w0 in range(0, n_windows, WINDOW_BATCH):
        b = win[w0 : min(w0 + WINDOW_BATCH, n_windows)]
        with ResidualTap(model) as tap:
            model.gpt_neox(input_ids=b)
            h = tap.stacked()                                              # [L+1, B, T, d]
        keep = ~sink_mask(h, medians)                                      # last position eligible
        sinks += int((~keep).sum()); seen += keep.numel()
        hk = h[keep_layers]                                                # [4, B, T, d]
        for i in range(len(b)):
            cand = keep[i].nonzero()[:, 0]
            ti = cand[torch.randperm(len(cand), generator=gen)[:POSITIONS]].sort().values
            m = len(ti)
            cache[:, n : n + m] = hk[:, i, ti]
            window[n : n + m] = w0 + i
            pos[n : n + m] = ti.numpy()
            n += m
        del h, hk
        if (w0 // WINDOW_BATCH + 1) % 50 == 0:
            log(f"forward: {w0 + len(b)}/{n_windows} windows, {time.time() - t0:.0f}s, "
                f"peak RSS {peak_gb():.1f} GiB")
    log(f"cache: {n} positions from {n_windows} windows in {time.time() - t0:.0f}s; "
        f"sink positions {100 * sinks / seen:.2f}%")
    return cache[:, :n].clone() if n < cache.shape[1] else cache, window[:n], pos[:n]


# ---------------------------------------------------------------- reading and KL

class Reader:
    """The model's final LayerNorm and unembedding, frozen, float32."""

    def __init__(self, model):
        _, ln, unembed = lens_parts(model)
        self.w_ln, self.b_ln, self.eps = ln.weight.detach(), ln.bias.detach(), ln.eps
        self.u = unembed.weight.detach()                                   # [V, d]
        self.ub = None if unembed.bias is None else unembed.bias.detach()
        self.d = self.u.shape[1]

    def logits(self, est):
        return Fn.linear(Fn.layer_norm(est, (self.d,), self.w_ln, self.b_ln, self.eps), self.u, self.ub)

    @torch.no_grad()
    def model_dist(self, h_last):
        """log p_model [B, V], p_model [B, V], sum p log p [B]."""
        lp = self.logits(h_last).log_softmax(-1)
        p = lp.exp()
        return lp, p, (p * lp).sum(-1)

    def kl(self, est, p, negent):
        """KL(p_model ‖ reading of est).  est [G, B, d] -> [G, B]."""
        lq = self.logits(est).log_softmax(-1)                              # [G, B, V]
        return negent - torch.einsum("bv,gbv->gb", p, lq)


def estimate(h, w):
    """h + [h, 1] · W for every translator.  h [B, d], w [G, d+1, d] -> [G, B, d]."""
    return h + torch.matmul(with_intercept(h).unsqueeze(0), w)


@torch.no_grad()
def mean_kl(reader, cache, li, idx, w):
    """Mean KL over positions idx of every translator in w [G, d+1, d] at cached layer li."""
    tot = torch.zeros(w.shape[0], dtype=torch.float64)
    for s in range(0, len(idx), EVAL_BATCH):
        ix = idx[s : s + EVAL_BATCH]
        _, p, negent = reader.model_dist(cache[-1, ix])
        h = cache[li, ix]
        for g0 in range(0, w.shape[0], GROUP):
            tot[g0 : g0 + GROUP] += reader.kl(estimate(h, w[g0 : g0 + GROUP]), p, negent).double().sum(1)
    return tot / len(idx)


@torch.no_grad()
def mean_kl_fn(reader, cache, li, idx, est_fn):
    tot = 0.0
    for s in range(0, len(idx), EVAL_BATCH):
        ix = idx[s : s + EVAL_BATCH]
        _, p, negent = reader.model_dist(cache[-1, ix])
        tot += float(reader.kl(est_fn(cache[li, ix])[None], p, negent).double().sum())
    return tot / len(idx)


@torch.no_grad()
def mean_kl_of_mean_reading(reader, cache, li, idx, w_members):
    """KL(p_model ‖ mean over members of p_k), averaged over idx."""
    tot = 0.0
    for s in range(0, len(idx), EVAL_BATCH):
        ix = idx[s : s + EVAL_BATCH]
        lp_model, p, negent = reader.model_dist(cache[-1, ix])
        h = cache[li, ix]
        pbar = torch.zeros_like(p)
        for g0 in range(0, w_members.shape[0], GROUP):
            pbar += reader.logits(estimate(h, w_members[g0 : g0 + GROUP])).softmax(-1).sum(0)
        pbar /= w_members.shape[0]
        tot += float((p * (lp_model - pbar.log())).sum(-1).double().sum())
    return tot / len(idx)


# ---------------------------------------------------------------- training

def make_opt(name, params):
    c = CANDIDATES[name]
    if c["kind"] == "SGD":
        return torch.optim.SGD(params, lr=c["lr"], momentum=c["momentum"], nesterov=c["nesterov"],
                               weight_decay=0.0)
    return torch.optim.Adam(params, lr=c["lr"], betas=c["betas"], eps=c["eps"], weight_decay=0.0)


def train_step(reader, cache, ws, idx, weights):
    """Gradients of every translator's weighted KL on positions idx, one layer at a time.

    ws: per layer a leaf [G, d+1, d]; weights [G, B] float32. Returns losses [3, G] (before the step).
    """
    _, p, negent = reader.model_dist(cache[-1, idx])
    wsum = weights.sum(1)
    losses = torch.zeros(len(ws), weights.shape[0], dtype=torch.float64)
    for li, w in enumerate(ws):
        h = cache[li, idx]
        for g0 in range(0, w.shape[0], GROUP):
            g1 = min(g0 + GROUP, w.shape[0])
            kl = reader.kl(estimate(h, w[g0:g1]), p, negent)              # [G', B]
            loss = (kl * weights[g0:g1]).sum(1) / wsum[g0:g1].clamp_min(1e-12)
            loss.sum().backward()
            losses[li, g0:g1] = loss.detach().double()
            del kl, loss
    return losses


def clip_per_translator(ws, max_norm):
    for w in ws:
        g = w.grad
        norms = g.flatten(1).norm(dim=1)
        g.mul_((max_norm / (norms + 1e-6)).clamp(max=1.0)[:, None, None])


def run_training(name, reader, cache, perm, weights_all, n_translators, d1, d, report=None,
                 checkpoints=None, on_checkpoint=None):
    """One pass over perm in batches of 1024 with the candidate `name`. Returns the weights."""
    ws = [torch.zeros(n_translators, d1, d, dtype=torch.float32, requires_grad=True) for _ in LAYERS]
    opt = make_opt(name, ws)
    c = CANDIDATES[name]
    steps = len(perm) // BATCH
    t0 = time.time()
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = c["lr"] * (1 - s / steps)
        idx = torch.from_numpy(perm[BATCH * s : BATCH * (s + 1)])
        opt.zero_grad(set_to_none=True)
        losses = train_step(reader, cache, ws, idx, weights_all[:, idx])
        if c["clip"] is not None:
            clip_per_translator(ws, c["clip"])
        opt.step()
        if report is not None and (s % report == 0 or s == steps - 1):
            rate = (time.time() - t0) / (s + 1)
            log(f"{name} step {s}/{steps}: batch loss of the all-data translator, layers "
                f"{LAYERS}: " + " ".join(f"{float(x):.4f}" for x in losses[:, 0]) +
                f"  ({rate:.1f}s/step, ~{rate * (steps - s - 1) / 60:.0f} min left, peak RSS "
                f"{peak_gb():.1f} GiB)")
        if checkpoints and (s + 1) in checkpoints:
            on_checkpoint(s + 1, steps, [w.detach() for w in ws])
    return [w.detach() for w in ws], steps


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=None, help="first N windows only (smoke test)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--require-below-ridge", type=int, default=0,
                    help="addition of 2026-11-12 (main session): skip the final run unless the chosen "
                         "candidate's validation KL is below the ridge translator's at >= N layers")
    args = ap.parse_args()
    if args.windows is not None and os.path.abspath(args.out).startswith(os.path.abspath("results")):
        raise SystemExit("--windows is a smoke test: give an --out outside results/")
    torch.set_num_threads(min(args.threads, 16))
    doc_hash = hashlib.sha256(__doc__.encode()).hexdigest()[:16]
    log(f"docstring sha256 {doc_hash}")
    t_start = time.time()

    tok = AutoTokenizer.from_pretrained(MODEL, revision=pinned_revision(MODEL))
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=pinned_revision(MODEL), dtype=torch.float32).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    reader = Reader(model)

    # ---- ridge lens: medians, meta, the three all-data translators; counts check
    ridge = LensEnsemble.load(RIDGE)
    validate_lens_revision(ridge.meta, MODEL, pinned_revision(MODEL))
    medians = ridge.medians.clone()
    ridge_meta = dict(ridge.meta)
    counts = bootstrap_counts()
    rel = check_counts(counts, ridge)
    log(f"bootstrap counts reproduce ridge members 0 and 15 at layer 14: largest |Δw| / max|w| = "
        f"{rel[0]:.1e}, {rel[15]:.1e}")
    ridge3 = LensEnsemble(w_all=ridge.w_all[LAYERS].float(), w=ridge.w_all[LAYERS].float()[None],
                          medians=medians.float(), meta={})
    del ridge

    # ---- text
    win, used = fitting_windows(tok)
    assert len(win) == N_WINDOWS, f"{len(win)} windows, expected {N_WINDOWS}"
    assert used == ridge_meta["docs_used"] == DOCS_USED, (used, ridge_meta["docs_used"])
    n_win = N_CHUNKS * WPC if args.windows is None else min(args.windows, N_CHUNKS * WPC)
    log(f"fitting text: {len(win)} windows from {used} documents; using windows 0-{n_win - 1}")

    # ---- cache
    cache, window, pos = build_cache(model, win, medians.float(), n_win)
    n = cache.shape[1]
    chunk = window // WPC
    d = cache.shape[-1]
    d1 = d + 1
    log(f"N = {n} cached positions; cache {cache.numel() * 4 / 2 ** 30:.2f} GiB; peak RSS {peak_gb():.1f} GiB")

    perm = np.random.default_rng(PERM_SEED).permutation(n)
    is_val = window % VAL_EVERY == 0
    val_idx = torch.from_numpy(np.flatnonzero(is_val))
    perm_train = perm[~is_val[perm]]
    log(f"pilot: {len(val_idx)} validation positions (windows with index % 16 == 0), "
        f"{len(perm_train)} training positions, {len(perm_train) // BATCH} steps")

    # ---- pilot
    pilot = {"logit": [], "ridge": [], "S": [], "A": [], "checkpoints": {"S": [], "A": []}}
    zero = torch.zeros(1, d1, d)
    for li, layer in enumerate(LAYERS):
        pilot["logit"].append(float(mean_kl(reader, cache, li, val_idx, zero)[0]))
        pilot["ridge"].append(mean_kl_fn(reader, cache, li, val_idx,
                                         lambda h, li=li: ridge3.predict_point(h, li)))
    ones = torch.ones(1, n, dtype=torch.float32)
    q_steps = len(perm_train) // BATCH
    cps = sorted({max(1, round(f * q_steps)) for f in (0.25, 0.5, 0.75, 1.0)})
    for name in ("S", "A"):
        t0 = time.time()

        def on_cp(s, steps, ws, name=name):
            te = time.time()
            v = [float(mean_kl(reader, cache, li, val_idx, ws[li])[0]) for li in range(len(LAYERS))]
            pilot["checkpoints"][name].append(dict(step=s, steps=steps, val_kl=v))
            log(f"pilot {name}: after step {s}/{steps} ({100 * s / steps:.0f}%), mean validation KL "
                f"layers {LAYERS}: " + " ".join(f"{x:.4f}" for x in v) + f"  (eval {time.time() - te:.0f}s)")

        ws, _ = run_training(name, reader, cache, perm_train, ones, 1, d1, d, report=50,
                             checkpoints=set(cps), on_checkpoint=on_cp)
        pilot[name] = pilot["checkpoints"][name][-1]["val_kl"]
        log(f"pilot {name} done in {time.time() - t0:.0f}s")
        del ws
    print("\nPILOT — mean validation KL per layer (fitting text, windows with index % 16 == 0; "
          "candidates trained on the other positions)")
    print(f"{'layer':>5s} {'logit lens':>11s} {'ridge':>9s} {'S':>9s} {'A':>9s}")
    for li, layer in enumerate(LAYERS):
        print(f"{layer:5d} {pilot['logit'][li]:11.4f} {pilot['ridge'][li]:9.4f} {pilot['S'][li]:9.4f} "
              f"{pilot['A'][li]:9.4f}")
    sums = {c: sum(pilot[c]) for c in ("S", "A")}
    chosen = min(sums, key=lambda c: (sums[c], c != "S"))
    print(f"sum over layers: S {sums['S']:.4f}, A {sums['A']:.4f} -> chosen: {chosen} "
          f"({CANDIDATES[chosen]['kind']})", flush=True)
    pilot["chosen"] = chosen
    beats_logit = [pilot[chosen][li] < pilot["logit"][li] for li in range(len(LAYERS))]
    if not all(beats_logit):
        print(f"STOP: the chosen candidate's mean validation KL is not below the logit lens's at all "
              f"three layers ({beats_logit}); the ensemble is not trained.", flush=True)
        sys.exit(3)
    below_ridge = sum(pilot[chosen][li] < pilot["ridge"][li] for li in range(len(LAYERS)))
    print(f"chosen candidate below the ridge translator at {below_ridge} of 3 layers "
          f"(--require-below-ridge {args.require_below_ridge})", flush=True)
    if below_ridge < args.require_below_ridge:
        print(f"STOP (--require-below-ridge): the chosen candidate {chosen} is below the ridge all-data "
              f"translator's mean validation KL at only {below_ridge} of 3 layers, fewer than "
              f"{args.require_below_ridge}; final run skipped, no lens file written.", flush=True)
        sys.exit(4)

    # ---- final run: 17 translators, every cached position
    weights = torch.empty(M, n, dtype=torch.float32)
    weights[0] = 1.0
    weights[1:] = torch.from_numpy(counts[:, chunk].astype(np.float32))
    t0 = time.time()
    ws, steps = run_training(chosen, reader, cache, perm, weights, M, d1, d, report=50)
    t_final = time.time() - t0
    log(f"final run: {steps} steps in {t_final / 60:.1f} min")
    final_val = {"all_data": [], "members_mean_reading": []}
    for li, layer in enumerate(LAYERS):
        final_val["all_data"].append(float(mean_kl(reader, cache, li, val_idx, ws[li][:1])[0]))
        final_val["members_mean_reading"].append(mean_kl_of_mean_reading(reader, cache, li, val_idx,
                                                                         ws[li][1:]))
    print("\nFINAL — mean KL on the validation positions (now in-sample)")
    print(f"{'layer':>5s} {'all-data':>9s} {'mean reading of 16 members':>27s}")
    for li, layer in enumerate(LAYERS):
        print(f"{layer:5d} {final_val['all_data'][li]:9.4f} {final_val['members_mean_reading'][li]:27.4f}")

    w_all = torch.stack([w[0] for w in ws])                                 # [3, d+1, d]
    w_mem = torch.stack([w[1:] for w in ws], dim=1)                        # [16, 3, d+1, d]
    meta = dict(model=MODEL, revision=pinned_revision(MODEL), dataset=DATASET, layers=LAYERS, objective="tuned-lens KL(p_model || p_lens), "
                "weighted by bootstrap counts; residual form h + [h,1] W; frozen final LN + unembedding",
                optimiser=chosen, optimiser_config={k: list(v) if isinstance(v, tuple) else v
                                                    for k, v in CANDIDATES[chosen].items()},
                candidates={c: {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}
                            for c, cfg in CANDIDATES.items()},
                pilot=pilot, final_validation=final_val, steps=steps, batch=BATCH,
                positions_per_window=POSITIONS, n=n, windows=n_win, n_val=len(val_idx),
                bootstrap_counts=counts.tolist(), seeds=dict(positions=POS_SEED, permutation=PERM_SEED,
                                                             bootstrap=BOOT_SEED, doc_order=0),
                k=K, ridge_lens=RIDGE, docs_used=used, doc_order_seed=0, heldout_docs=HELDOUT_DOCS,
                ctx=CTX, require_below_ridge=args.require_below_ridge, smoke_windows=args.windows,
                docstring_sha256=doc_hash, torch=torch.__version__)
    LensEnsemble(w_all=w_all, w=w_mem, medians=medians, meta=meta).save(args.out)
    log(f"written {args.out}; total {(time.time() - t_start) / 60:.1f} min; peak RSS {peak_gb():.1f} GiB")


if __name__ == "__main__":
    main()

# Compute & Infrastructure Plan

## Hardware inventory (measured 2026-07-26)

```
GPU        : NVIDIA GB10 (DGX Spark, Grace-Blackwell, unified memory)
Memory     : 121 GB total unified, ~109 GB available
CPU        : 20 cores
Disk       : 916 GB total, 153 GB free  (83% used)  ← the binding constraint
Driver     : 580.95.05, CUDA 13.0
HF cache   : 173 GB already populated
```

### ⚠ Shared-machine discipline — another job is running

An existing job (`mechint-safety-intro-workshop/.venv`, PID 181456) holds ~3.1 GB of GPU memory.
**It must not be disturbed.** Rules for every run in this project:

1. **Cap our memory share.** Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and cap with
   `torch.cuda.set_per_process_memory_fraction(0.7)` — leaves ample headroom.
2. **Check before launching.** `nvidia-smi` first; abort if free memory < planned footprint + 10 GB.
3. **Checkpoint everything.** All long runs must be resumable, so they can be killed at any moment
   if the other job needs the device.
4. **`nice -n 10`** for CPU-side dataloading; 20 cores are shared.
5. Never call `torch.cuda.empty_cache()` aggressively in a loop, and never reset the GPU.

GB10 is a **single** unified-memory device — there is no second GPU to fall back to. Plan for
sequential, preemptible jobs rather than parallel fleets.

### ⚠ Disk is the real constraint

153 GB free with a 173 GB HF cache already on disk. **Naive activation caching will fill it.**

Storing activations for a 32-layer, `d=4096` model over 100k tokens in fp16:
`32 × 4096 × 100k × 2 B ≈ 26 GB` — and that is *one* model, *one* corpus slice.

**Solution: never store activations.** Stream them and accumulate **sufficient statistics**
(`XᵀX`, `Xᵀy` per layer), exactly the trick BLL uses. For a linear/ridge lens this is *exact* — the
posterior depends on the data only through these. Memory: `d² × 4 B ≈ 67 MB` per layer, `~2 GB` for
32 layers. Fully in RAM.

For the variational lens (P2), which needs SGD over minibatches, stream activations on the fly from a
re-run forward pass rather than caching — the forward pass is cheap relative to disk pressure, and
this keeps the pipeline disk-free.

**Budget:** cap project disk at **40 GB** (checkpoints, indices, results). Add a preflight check that
refuses to start if free disk < 30 GB.

---

## Environment setup

Isolated venv, no interference with existing projects:

```bash
cd /home/artem/Developer/bayesian-lens
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
# Blackwell (sm_121) needs a recent CUDA build — verify the correct index URL for CUDA 13
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install transformers accelerate datasets nnsight einops \
                      scikit-learn scipy pandas matplotlib seaborn zstandard
```

**⚠ ARM64 + Blackwell caveat.** GB10 is `aarch64` with `sm_121`. Wheel availability is the single
most likely Phase-0 blocker. Validate immediately:

```python
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_capability(0))   # expect (12, 1)
x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
print((x @ x).sum())                          # must not fall back to CPU or error
```

If `transformer-lens` is awkward on this platform, prefer **`nnsight`** or plain
`transformers` with forward hooks — the pipeline only needs residual-stream reads, which hooks give
directly. A working reference for the local platform already exists at
`/home/artem/Developer/TransformerLens/.venv` and `/home/artem/Developer/mechint-safety-intro-workshop/.venv`
— **inspect their installed torch version first and copy what already works** rather than
rediscovering it.

---

## Cost model

Lens training operates on residual-stream reads, so **the LLM forward pass is the dominant cost and
is paid once per corpus per model.**

Rough per-phase estimates (single GB10, bf16, conservative):

| Job | Model | Tokens | Est. wall-clock |
|---|---|---|---|
| Sufficient-statistics pass | 1.7B | 10 M | ~1–2 h |
| Sufficient-statistics pass | 8B | 10 M | ~4–8 h |
| Ridge/Bayesian-LL lens fit (P1/P3) | any | — | minutes (closed form from `XᵀX`) |
| Variational lens (P2), all layers | 1.7B | 50 M | ~6–12 h |
| Variational lens (P2), all layers | 8B | 50 M | ~1–2 days |
| Ensemble K=8 (P1) | 1.7B | 10 M ×8 | ~4 h (shares one forward pass via bootstrap reweighting) |
| **S2 continued pretraining** | 1.4B | ~500 M | **~2–4 days** ← most expensive |
| Evaluation sweep (S6) | 8B | ~1 M gen | ~4–8 h per baseline set |

**Key efficiency:** a bootstrap ensemble (P1) does **not** need `K` forward passes. Accumulate
per-example sufficient statistics once, then resample *weights* over examples to form `K` posteriors
in closed form. This makes `K=32` nearly as cheap as `K=1`. Exploit this.

**Total programme:** comfortably inside a few GPU-weeks on this single box, dominated by S2 and the
8B evaluation sweeps. This is a feasible single-machine project — the design deliberately avoids
anything requiring a cluster.

---

## Repository layout (proposed)

```
bayesian-lens/
├── README.md
├── docs/                      # this documentation set
├── src/bayeslens/
│   ├── hooks.py               # residual-stream + sublayer extraction
│   ├── stats.py               # streaming sufficient statistics (XᵀX, Xᵀy)
│   ├── lens/
│   │   ├── tuned.py           # point-estimate tuned lens (baseline / posterior mean)
│   │   ├── ensemble.py        # P1 bootstrap posterior
│   │   ├── variational.py     # P2 low-rank LoRA-lens
│   │   ├── bayes_ll.py        # P3 closed-form Bayesian last layer
│   │   └── swag.py            # P4
│   ├── uncertainty.py         # BALD decomposition; Laplace bridge; top-k restriction
│   ├── depth_stats.py         # ECD, LID, Δ, per-layer ΔU_epi, sublayer attribution
│   ├── decoding.py            # ESD + conformal abstention
│   └── baselines/             # MSP, SE/SEP, P(True), TriLens, HalluTracer, noise, geometry, BLL
├── experiments/               # s0_ … s10_ one script per spec in 04-experiments.md
├── configs/
└── results/
```

---

## Engineering guidance

- **Numerical care.** `U_epi` is a *difference of entropies* and is small relative to each term.
  Compute in float64 for the decomposition; use `logsumexp`; validate against a brute-force
  Monte-Carlo estimate on small cases. Silent catastrophic cancellation here would invalidate every
  downstream result and would be easy to miss.
- **Validate top-k truncation.** Compare `k ∈ {32, 128, 512, full}` on a small model; confirm the
  decomposition is stable before adopting truncation everywhere.
- **Validate the Laplace bridge** against Monte-Carlo sampling from the same posterior. Report the
  gap. Do not ship the closed form until it matches.
- **Preflight script** on every run: free GPU memory, free disk, other-process check.
- **Determinism:** fixed seeds, logged; record model revision hashes and dataset checksums.

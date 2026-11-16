"""Resource politeness for a shared DGX Spark.

This box runs other people's research. Every script in this project must call
``preflight()`` before touching the GPU. It refuses to start rather than
competing for a device someone else is using.

Usage::

    from bayeslens.guard import preflight
    preflight()                      # aborts if the box is busy
    preflight(need_gpu_gib=8)        # declare what you actually need
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

# --- Politeness budget -------------------------------------------------------
# Deliberately conservative. The models in this project (pythia-410m/1.4b) need
# only a few GiB; the cap exists to make a runaway allocation impossible.
MAX_GPU_FRACTION = 0.15      # of total device memory (~18 GiB of 121 GiB)
MIN_FREE_GPU_GIB = 12.0      # refuse to start if less than this is free
MIN_FREE_DISK_GIB = 25.0     # disk is the binding constraint on this box
MAX_GPU_UTIL_PCT = 90        # refuse if someone is already saturating compute
PROJECT_DISK_CAP_GIB = 15.0  # our own footprint ceiling

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class Resources:
    gpu_free_gib: float
    gpu_total_gib: float
    gpu_util_pct: int | None
    disk_free_gib: float
    project_gib: float
    other_procs: list[tuple[str, str, str]]  # (pid, name, mem)

    def report(self) -> str:
        lines = [
            f"  GPU free    : {self.gpu_free_gib:.1f} / {self.gpu_total_gib:.1f} GiB",
            f"  GPU util    : {self.gpu_util_pct if self.gpu_util_pct is not None else '?'} %",
            f"  Disk free   : {self.disk_free_gib:.1f} GiB",
            f"  Project size: {self.project_gib:.1f} / {PROJECT_DISK_CAP_GIB:.0f} GiB cap",
        ]
        if self.other_procs:
            lines.append("  Other GPU processes:")
            for pid, name, mem in self.other_procs:
                lines.append(f"    pid {pid:<8} {mem:>10}  {name}")
        else:
            lines.append("  Other GPU processes: none")
        return "\n".join(lines)


def _nvidia_query(query: str, extra: str = "") -> list[str]:
    cmd = ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"]
    if extra:
        cmd.insert(1, extra)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return [l.strip() for l in out.stdout.strip().splitlines() if l.strip()]
    except Exception:
        return []


def survey() -> Resources:
    """Read current machine state without allocating anything."""
    import torch

    free_b, total_b = torch.cuda.mem_get_info()

    util = None
    rows = _nvidia_query("gpu=utilization.gpu")
    if rows:
        try:
            util = int(rows[0])
        except ValueError:
            pass

    others = []
    for row in _nvidia_query("compute-apps=pid,process_name,used_memory"):
        parts = [p.strip() for p in row.split(",")]
        if len(parts) == 3 and parts[0] != str(os.getpid()):
            others.append((parts[0], parts[1], f"{parts[2]} MiB"))

    disk_free = shutil.disk_usage(_PROJECT_ROOT).free / 2**30

    project_gib = 0.0
    for root, _dirs, files in os.walk(_PROJECT_ROOT):
        for f in files:
            try:
                project_gib += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    project_gib /= 2**30

    return Resources(
        gpu_free_gib=free_b / 2**30,
        gpu_total_gib=total_b / 2**30,
        gpu_util_pct=util,
        disk_free_gib=disk_free,
        project_gib=project_gib,
        other_procs=others,
    )


def preflight(
    need_gpu_gib: float = 0.0,
    *,
    quiet: bool = False,
    allow_busy: bool = False,
) -> Resources:
    """Check the box is free enough to work on, then cap our own usage.

    Raises SystemExit rather than competing with another researcher's job.
    Pass ``allow_busy=True`` only for genuinely tiny/interactive checks.
    """
    import torch

    if not torch.cuda.is_available():
        sys.exit("PREFLIGHT FAIL: CUDA unavailable.")

    res = survey()
    if not quiet:
        print("Preflight — shared machine check")
        print(res.report())

    problems = []
    required = max(MIN_FREE_GPU_GIB, need_gpu_gib * 1.5)
    if res.gpu_free_gib < required:
        problems.append(
            f"only {res.gpu_free_gib:.1f} GiB GPU free, need {required:.1f} GiB "
            f"(another job is probably running — wait rather than compete)"
        )
    if res.disk_free_gib < MIN_FREE_DISK_GIB:
        problems.append(
            f"only {res.disk_free_gib:.1f} GiB disk free, need {MIN_FREE_DISK_GIB:.0f} GiB"
        )
    if res.project_gib > PROJECT_DISK_CAP_GIB:
        problems.append(
            f"project is {res.project_gib:.1f} GiB, over its {PROJECT_DISK_CAP_GIB:.0f} GiB cap"
        )
    if not allow_busy and res.gpu_util_pct is not None and res.gpu_util_pct > MAX_GPU_UTIL_PCT:
        problems.append(
            f"GPU is at {res.gpu_util_pct}% utilisation — someone else is mid-run; "
            f"defer (or pass allow_busy=True for a tiny check)"
        )

    if problems:
        print("\nPREFLIGHT FAIL — not starting:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        sys.exit(1)

    # Hard cap so a bug cannot eat the device.
    torch.cuda.set_per_process_memory_fraction(MAX_GPU_FRACTION)
    cap = MAX_GPU_FRACTION * res.gpu_total_gib
    if not quiet:
        print(f"  -> capped this process at {cap:.1f} GiB ({MAX_GPU_FRACTION:.0%} of device)\n")
    return res


if __name__ == "__main__":
    print(survey().report())

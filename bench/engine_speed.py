# DRAFT - research code, results unreviewed.
"""Engine speed: a thread sweep, and the optimisation log (parity and speed after each optimisation).

Usage:
  python -m bench.engine_speed threads   (writes results/phase2_threads.json)
  python -m bench.engine_speed steps     (writes results/phase2_optimisation_log.json)

Protocol: SmolLM2-360M; a 128-token prompt of random ids (seed 0); prefill speed = prompt tokens / prefill time;
decode speed = 64 / time for 64 single-token steps after that prompt. One warm-up run, then 5 timed runs; median,
min and max are reported, with the process's page faults during the timed runs (nonzero means paging may have
slowed them: the machine has 16 GiB and other programs running).
"""
import ctypes
import json
import statistics
import sys
import time
from datetime import datetime, timezone

import numpy as np

from bench import engine_parity, parity
from bench.machine import HEADER, specs
from tinyinfer.download import MANIFEST, model_dir
from tinyinfer.engine import DEFAULT_THREADS, Engine

MODEL = "SmolLM2-360M"
PROMPT, DECODE, WARMUP, RUNS = 128, 64, 1, 5
THREADS = [1, 2, 4, 6, 8, 12, 16]
STEPS = [
    ("scalar", "one scalar dot product per output, one thread, weights re-read for every prompt token",
     dict(threads=1, simd=False, blocked=False, fused=False)),
    ("avx2", "AVX2/FMA dot products, two 8-lane accumulators",
     dict(threads=1, simd=True, blocked=False, fused=False)),
    ("blocked", "16-row weight tiles reused for every prompt token; four tokens per weight-row load",
     dict(threads=1, simd=True, blocked=True, fused=False)),
    ("threads", f"{DEFAULT_THREADS} threads over weight tiles and attention heads",
     dict(threads=DEFAULT_THREADS, simd=True, blocked=True, fused=False)),
    ("fused_swiglu", "SwiGLU computed inside the gate/up tasks instead of a serial pass",
     dict(threads=DEFAULT_THREADS, simd=True, blocked=True, fused=True)),
]


class _Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS, first two fields
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [(f"f{i}", ctypes.c_size_t) for i in range(8)]


def page_faults():
    """Page faults of this process so far (Windows). Hard faults during timing mean the weights were paged out."""
    c = _Counters(cb=ctypes.sizeof(_Counters))
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.WinDLL("psapi").GetProcessMemoryInfo(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.PageFaultCount


def summary(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "runs": xs}


def speed(e, prompt):
    pre, dec, faults = [], [], 0
    for run in range(WARMUP + RUNS):
        f0 = page_faults()
        t = time.perf_counter()
        logits = e.forward(prompt, start=0)
        t1 = time.perf_counter()
        for _ in range(DECODE):
            logits = e.forward([int(logits.argmax())])
        t2 = time.perf_counter()
        if run >= WARMUP:
            pre.append(len(prompt) / (t1 - t))
            dec.append(DECODE / (t2 - t1))
            faults += page_faults() - f0
    return {"prefill_tokens_per_s": summary(pre), "decode_tokens_per_s": summary(dec), "page_faults_timed": faults}


def header():
    return {"_header": HEADER, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": engine_parity.git_revision(), "machine": specs(), "model": MODEL,
            "revision": MANIFEST[MODEL]["revision"], "protocol": {
                "prompt_tokens": PROMPT, "decode_tokens": DECODE, "warmup": WARMUP, "runs": RUNS, "seed": parity.SEED}}


def main(mode):
    prompt = np.random.default_rng(parity.SEED).integers(0, 49152, PROMPT)
    e = Engine.load(model_dir(MODEL), max_seq=1024)
    if mode == "threads":
        rows = []
        for n in THREADS:
            e.configure(threads=n)
            rows.append({"threads": n} | speed(e, prompt))
            print(n, rows[-1]["decode_tokens_per_s"]["median"], rows[-1]["page_faults_timed"], flush=True)
        result, name = header() | {"rows": rows}, "phase2_threads.json"
    else:
        prompts = parity.prompts(MODEL)
        truth = engine_parity.float64_truth(MODEL, prompts)
        rows = []
        for step, what, settings in STEPS:
            e.configure(**settings)
            diffs = engine_parity.max_diff(e, prompts, truth)
            rows.append({"step": step, "change": what, "settings": settings,
                         "max_abs_diff_vs_float64": max(diffs.values()), "per_prompt": diffs} | speed(e, prompt))
            print(step, rows[-1]["max_abs_diff_vs_float64"], rows[-1]["decode_tokens_per_s"]["median"], flush=True)
        result, name = header() | {"steps": rows}, "phase2_optimisation_log.json"
    out = engine_parity.ROOT / "results" / name
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "steps")

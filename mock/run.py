"""Run the mock experiment from any directory. See README.md for the protocol."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from statistics import median

import numpy as np
import xlsxwriter

HERE = Path(__file__).resolve().parent
METHODS = {
    "B00": ("Separate passes", "B00"),
    "K01": ("Fused", "B00"),
    "K03": ("Fused + interior path", "K01"),
    "P01": ("FP32 storage", "B00"),
    "K08": ("Fused + FP32 storage", "K01"),
    "L08": ("Width regression", "B00"),
}
MODES = ("cold", "reuse")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def validate_plan(p):
    if p["steps"] != 3200 or p["spinup"] != 1600 or p["output_every"] != 100:
        raise ValueError("This window protocol requires 2 × 1600 steps and 100-step frames")
    if list(p["cases"]) != ["nominal", "narrow", "wide"]:
        raise ValueError("Expected a nominal case followed by two fixed holdouts")
    training, test = p["training_widths"], list(p["cases"].values())
    if (len(set(training)) < 2 or set(training) & set(test) or len(set(test)) != 3
            or not 0 < min(training) < min(test) <= max(test) < max(training)):
        raise ValueError("Use distinct test widths inside the training interval")
    if not 1 <= p["trials"] <= 8 or p["workers"] < 1 or p["tip_speed"] <= 0:
        raise ValueError("Invalid trial count, worker count or speed")
    if not 1 <= p["tip_gap"] < p["grid"]/2-1:
        raise ValueError("Invalid gap")
    if p["limits"]["steady_mean_relative_error"] * 2 >= p["meaningful_torque_difference"]:
        raise ValueError("Ranking margin too small")


def command(p, case, method, mode, output, asset="-", steps=None):
    return list(map(str, ["./solver", p["grid"], steps or p["steps"], p["spinup"],
                          p["output_every"], p["tip_gap"], p["tip_speed"], p["relaxation_time"],
                          p["cases"][case], method, mode, output, asset, p["workers"],
                          p["trials"], *p["training_widths"]]))


def unpack(p, raw):
    t, n = p["steps"], p["grid"]
    fields = raw[2*t:].reshape(t//p["output_every"], n, n, 3)
    return raw[:2*t:2], raw[1:2*t:2], fields


def errors(p, ref, raw):
    mass, torque, field = unpack(p, raw)
    _, expected, base = unpack(p, ref)
    n = p["grid"]
    y, x = np.indices((n, n)) + 0.5 - n/2
    r = np.hypot(x, y)
    fluid = r < n/2 - 1
    gap = fluid & (r >= n/2 - 1 - p["tip_gap"])
    if not np.isfinite(raw).all() or not (field[:, fluid, 0] > 0).all():
        raise ValueError("Unstable trajectory")
    e = np.linalg.norm((field-base)[..., 1:], axis=-1)/p["tip_speed"]
    steady = slice(p["spinup"], None)
    return {
        "peak_mass_drift": float(np.max(abs(mass/fluid.sum() - 1))),
        "velocity_rms_over_tip": float(np.sqrt(np.mean(e[:, fluid]**2))),
        "gap_max_over_tip": float(e[:, gap].max()),
        "torque_relative_rms": float(np.linalg.norm(torque-expected)/np.linalg.norm(expected)),
        "steady_mean_relative_error": float(abs(torque[steady].mean()/expected[steady].mean()-1)),
    }


def verify_restart(p, bundle):
    results = []
    with tempfile.TemporaryDirectory(dir=bundle) as td:
        for method in sorted(METHODS.keys() - {"L08"}):
            for end in [500, 2100]:
                a, b, state = [Path(td)/f for f in ("direct", "resume", "checkpoint")]
                for mode, output in [("trace", a), ("resume", b)]:
                    subprocess.run(command(p, "nominal", method, mode, output, state, end),
                                   cwd=bundle, check=True, stdout=subprocess.DEVNULL)
                checks = {}
                for suffix in ("", ".states"):
                    direct, resume = (digest(Path(str(path)+suffix)) for path in (a, b))
                    if direct != resume:
                        raise RuntimeError(f"{method} step {end} restart mismatch")
                    checks["states_sha256" if suffix else "outputs_sha256"] = direct
                results.append(dict(method=method, start=end-100, end=end, **checks))
    write_rows(bundle/"restart.csv", sorted(results, key=lambda r:(r["method"], r["start"])))


def paired_bounds(base, candidate):
    # Enumerate the full empirical bootstrap distribution for small paired samples.
    ratios = np.asarray(candidate)/np.asarray(base)
    n = len(ratios)
    if n <= 6:
        indices = list(itertools.product(range(n), repeat=n))
    else:
        indices = np.random.default_rng(173).integers(n, size=(50000, n))
    samples = np.median(ratios[indices], axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def benchmark(p, bundle):
    rng = random.Random(p["seed"])
    obs, results, checksums = [], [], {}
    for case in p["cases"]:
        print("Measuring", case, flush=True)
        for mode in MODES:
            timings = {m: [] for m in METHODS}
            # Cold regenerates the model every trial. Reuse loads the final cold model.
            for trial in range(-int(mode=="reuse"), p["trials"]):
                order = list(METHODS)
                rng.shuffle(order)
                for method in order:
                    file = f"{case}-{method}.bin"
                    action = ("fit" if mode=="cold" else "predict") if method=="L08" else "run"
                    cmd = command(p, case, method, action, file, "width-model.bin")
                    start = time.perf_counter()
                    proc = subprocess.run(cmd, cwd=bundle, check=True, stdout=subprocess.PIPE)
                    elapsed = time.perf_counter() - start
                    sha = digest(bundle/file)
                    if checksums.setdefault(file, sha) != sha:
                        raise RuntimeError(f"Inconsistent repeat for {file}")
                    if trial >= 0:
                        timings[method].append(elapsed)
                    obs.append(dict(case=case, mode=mode, trial=trial, method=method,
                                    wall_s=elapsed, inside_process_s=float(proc.stdout),
                                    output_sha256=sha, command=" ".join(cmd)))
            write_rows(bundle/"trials.csv", obs)
            base = np.fromfile(bundle/f"{case}-B00.bin")
            for left, right in [("B00","K01"),("B00","K03"),("P01","K08")]:
                if checksums[f"{case}-{left}.bin"] != checksums[f"{case}-{right}.bin"]:
                    raise RuntimeError(f"Unexpected {left}/{right} divergence for {case}")
            for method, (label, parent) in METHODS.items():
                file = f"{case}-{method}.bin"
                data = np.fromfile(bundle/file)
                err = errors(p, base, data)
                failed = [k for k,v in err.items() if v>p["limits"][k]]
                lo, hi = paired_bounds(timings["B00"], timings[method])
                seconds = median(timings[method])
                mean = float(unpack(p,data)[1][p["spinup"]:].mean())
                results.append(dict(case=case, mode=mode, method=method, variant=label,
                                    parent=parent, original_s=median(timings["B00"]), seconds=seconds,
                                    speedup=median(timings["B00"])/seconds,
                                    parent_speedup=median(timings[parent])/seconds,
                                    ratio_low=lo, ratio_high=hi, steady_torque=mean, **err,
                                    accuracy=", ".join(failed) or "pass", output=file))
        if case=="nominal":
            # Select the sequential solver before examining either additional case.
            candidates = [r for r in results if r["mode"]=="reuse" and
                          r["method"]!="L08" and r["accuracy"]=="pass"]
            sequential = min(candidates,key=lambda r:r["seconds"])["method"]
    write_rows(bundle/"results.csv",results)
    return results, sequential


def ranking(p, results):
    rows = []
    delta = {}
    for method in METHODS:
        values = {r["case"]:r["steady_torque"] for r in results
                  if r["method"]==method and r["mode"]=="reuse"}
        delta[method] = values["wide"] / values["narrow"] - 1
        resolved = abs(delta["B00"]) >= p["meaningful_torque_difference"]
        decision = "unresolved" if not resolved else (
            "pass" if delta[method]*delta["B00"]>0 else "reversed")
        rows.append(dict(method=method, narrow=values["narrow"], wide=values["wide"],
                         relative_delta=delta[method], order=decision))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"runs"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    bundle = args.out.resolve()
    p = json.loads((HERE/"plan.json").read_text())
    validate_plan(p)
    bundle.mkdir(parents=True,exist_ok=False)
    for name in ["solver.cpp", "run.py", "plan.json", "report.py", "view.html", "requirements.txt"]:
        shutil.copy(HERE/name,bundle)
    source_plan = HERE/"Freezi_GPU_Test_Plan.md"
    if not source_plan.exists():
        source_plan = HERE.parent/source_plan.name
    shutil.copy(source_plan,bundle)
    build = ["g++","-std=c++17","-O3","-fopenmp","-Wall","-Wextra","-Wpedantic","solver.cpp","-o","solver"]
    info = dict(started=datetime.now(timezone.utc).isoformat(), build=build,
                platform=platform.platform(), python=sys.version, numpy=np.__version__, xlsxwriter=xlsxwriter.__version__,
                cpu=next((s.split(":")[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                          if s.startswith("model name")),platform.machine()),
                compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                sources={f.name:digest(f) for f in bundle.iterdir()})
    (bundle/"environment.json").write_text(json.dumps(info,indent=2))
    subprocess.run(build,cwd=bundle,check=True)
    verify_restart(p,bundle)
    results, sequential = benchmark(p,bundle)
    write_rows(bundle/"ranking.csv",ranking(p,results))
    print("Checking known-start windows on", sequential,flush=True)
    cmd = command(p,"nominal",sequential,"windows","-")
    with (bundle/"windows.csv").open("w") as f:
        subprocess.run(cmd,cwd=bundle,check=True,stdout=f)
    info["windows_command"] = cmd
    (bundle/"environment.json").write_text(json.dumps(info,indent=2))
    from report import generate
    generate(bundle)
    print(bundle/"report.html")


if __name__=="__main__":
    main()

"""Closure benchmark for ccd_linker.

For each (spec, perturbation mode, perturbation magnitude) cell, run N
independent trials: record the starting anchor coordinates as targets, displace
the molecule, run CCD, and log whether it closed, how many passes it took and
the final anchor RMSD.

    python scripts/benchmark.py --trials 200 --out results
"""
import argparse
import csv
import json
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import ccd_linker as cl

ROOT = os.path.join(HERE, "..")

# (label, spec file, mode, magnitude)  -- mode "rigid": (max rotation deg, max
# translation A); mode "torsion": (max torsion deviation deg,)
CASES = [
    ("synthetic-3joint", "specs/synthetic_3joint.json", "torsion", (60.0,)),
    ("synthetic-3joint", "specs/synthetic_3joint.json", "torsion", (180.0,)),
    ("synthetic-3joint", "specs/synthetic_3joint.json", "rigid", (180.0, 5.0)),
    ("synthetic-8joint", "specs/synthetic_8joint.json", "rigid", (10.0, 0.5)),
    ("synthetic-8joint", "specs/synthetic_8joint.json", "rigid", (30.0, 1.0)),
    ("synthetic-8joint", "specs/synthetic_8joint.json", "rigid", (60.0, 2.0)),
    ("synthetic-8joint", "specs/synthetic_8joint.json", "rigid", (180.0, 5.0)),
]

# the six PROTAC ternary-complex benchmark systems, each curated by
# scripts/curate_spec.py, plus the hand-curated MZ1 variant for continuity
LIGANDS = [
    ("MZ1-5T35", "specs/mz1_5t35_auto.json"),
    ("MZ1-5T35-manual", "specs/mz1_5t35.json"),
    ("RN6-6BOY", "specs/rn6_6boy.json"),
    ("FX8-6HAY", "specs/fx8_6hay.json"),
    ("RN3-6BN7", "specs/rn3_6bn7.json"),
    ("TKY-6W8I", "specs/tky_6w8i.json"),
    ("WEP-7KHH", "specs/wep_7khh.json"),
]
for _label, _path in LIGANDS:
    for _mag in ((10.0, 0.5), (30.0, 1.0), (60.0, 2.0), (180.0, 5.0)):
        CASES.append((_label, _path, "rigid", _mag))
    CASES.append((_label, _path, "torsion", (180.0,)))


_SPECS = {}


def get_spec(path):
    if path not in _SPECS:
        _SPECS[path] = cl.load_spec(os.path.join(ROOT, path))
    return _SPECS[path]


def one_trial(task):
    label, path, mode, mag, seed = task
    spec = get_spec(path)
    rng = np.random.default_rng(seed)
    targets = spec.coords[spec.anchors]
    if mode == "rigid":
        start, info = cl.random_rigid_displacement(spec.coords, rng, mag[0], mag[1])
    elif mode == "torsion":
        start, _ = cl.perturb_torsions(spec, rng, mag[0])
        info = {}
    else:
        raise ValueError(mode)
    res = cl.ccd_close(spec, start, targets)
    return {
        "case": label, "mode": mode, "magnitude": "/".join(str(m) for m in mag),
        "seed": seed, "converged": int(res.converged), "iterations": res.iterations,
        "bond_rotations": res.bond_rotations,
        "initial_rmsd": round(res.initial_rmsd, 4), "final_rmsd": round(res.rmsd, 4),
        "rotation_deg": round(info.get("rotation_deg", float("nan")), 2),
        "translation": round(info.get("translation", float("nan")), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--cases", default="",
                    help="comma-separated case indices to run (default: all)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    wanted = ([int(x) for x in args.cases.split(",")] if args.cases
              else list(range(len(CASES))))
    tasks = []
    for k in wanted:
        label, path, mode, mag = CASES[k]
        for t in range(args.trials):
            tasks.append((label, path, mode, mag, args.seed + 100000 * k + t))

    rows = [one_trial(t) for t in tasks]

    trials_csv = os.path.join(args.out, f"benchmark_trials{args.tag}.csv")
    with open(trials_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for k in wanted:
        label, path, mode, mag = CASES[k]
        key = "/".join(str(m) for m in mag)
        sel = [r for r in rows if r["case"] == label and r["mode"] == mode
               and r["magnitude"] == key]
        ok = [r for r in sel if r["converged"]]
        bad = [r for r in sel if not r["converged"]]
        spec = get_spec(path)
        summary.append({
            "case": label,
            "n_torsions": len(spec.rotatable_bonds),
            "mode": mode,
            "magnitude": key,
            "trials": len(sel),
            "success_rate": round(len(ok) / len(sel), 4),
            "median_initial_rmsd": round(statistics.median(r["initial_rmsd"] for r in sel), 3),
            "median_iterations_to_close": (round(statistics.median(r["iterations"] for r in ok), 1)
                                           if ok else ""),
            "median_bond_rotations_to_close": (round(statistics.median(r["bond_rotations"] for r in ok), 1)
                                               if ok else ""),
            "median_final_rmsd_closed": (round(statistics.median(r["final_rmsd"] for r in ok), 4)
                                         if ok else ""),
            "max_final_rmsd_closed": (round(max(r["final_rmsd"] for r in ok), 4) if ok else ""),
            "median_final_rmsd_failed": (round(statistics.median(r["final_rmsd"] for r in bad), 3)
                                         if bad else ""),
        })

    summary_csv = os.path.join(args.out, f"benchmark_summary{args.tag}.csv")
    with open(summary_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(args.out, f"benchmark_summary{args.tag}.json"), "w") as fh:
        json.dump({"trials_per_cell": args.trials, "seed": args.seed,
                   "rmsd_tolerance": 0.5, "max_iterations": 10000,
                   "cells": summary}, fh, indent=2)
    print(f"wrote {trials_csv} and {summary_csv}")
    for s in summary:
        print(s["case"], s["mode"], s["magnitude"], s["success_rate"],
              s["median_iterations_to_close"], s["median_final_rmsd_closed"])


if __name__ == "__main__":
    main()

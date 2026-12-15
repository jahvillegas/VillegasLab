"""Refusal test for layer one: cases where CCD must fail.

The closure benchmark measures whether a solvable problem gets solved.  This
driver measures the other half, the half layer three depends on: does the
closure refuse what no linker can bridge, and how often does it refuse
something it could have bridged?

Targets are placed deliberately rather than produced by displacing the
molecule.  Every trial is labelled with a ground truth derived from geometry,
not from the solver's own answer:

  infeasible    no conformation can satisfy the target.  Two provable sources:
                (1) the target triangle is not congruent to the anchor triangle
                    and its Kabsch floor exceeds the tolerance -- torsions move
                    the anchors rigidly, so that floor is unreachable;
                (2) the target centroid lies beyond the rigorous reach bound of
                    ccd_linker.reach_upper_bound.
                A converged result here is a false acceptance: a defect.

  feasible      a solution provably exists because the target was generated
                from a conformation the torsions can actually produce.
                A refusal here is a false refusal: it costs a valid
                protein arrangement in the Monte Carlo.

  indeterminate neither proof applies -- a congruent triangle inside the reach
                bound may still be unreachable in orientation.  These cells are
                reported as plain acceptance rates and are never scored as
                errors in either direction.

Conditions
----------
scale          target triangle scaled about its centroid by s (s = 1 control)
reach          congruent triangle translated along the root-to-anchor axis to a
               fraction f of the attainable span
dof-feasible   torsions frozen to n effective bonds, target generated from the
               retained torsions, so a solution exists at every n
dof-generic    the same frozen specs against a rigid-body displacement target
flip           congruent triangle, centroid fixed, rotated 180 degrees about its
               own major in-plane principal axis
control        positive control: target taken from a random torsion perturbation

    python scripts/refusal_test.py --trials 50 --out results_refusal
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import ccd_linker as cl

ROOT = os.path.join(HERE, "..")

SYSTEMS = [
    ("MZ1-5T35", "specs/mz1_5t35_auto.json"),
    ("RN6-6BOY", "specs/rn6_6boy.json"),
    ("FX8-6HAY", "specs/fx8_6hay.json"),
    ("RN3-6BN7", "specs/rn3_6bn7.json"),
    ("TKY-6W8I", "specs/tky_6w8i.json"),
    ("WEP-7KHH", "specs/wep_7khh.json"),
    ("synthetic-8joint", "specs/synthetic_8joint.json"),
]

SCALES = [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0]
REACH_F = [0.5, 0.7, 0.85, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4]
DOF_LEVELS = [8, 6, 5, 4, 3]

_CACHE = {}


def get_spec(path):
    if path not in _CACHE:
        _CACHE[path] = cl.load_spec(os.path.join(ROOT, path))
    return _CACHE[path]


# ---------------------------------------------------------------- target maths

def scaled_targets(base, s):
    """Scale the target triangle about its own centroid."""
    c = base.mean(axis=0)
    return c + (base - c) * s


def principal_axes(points):
    """Right-handed frame of a point set: major, minor, normal."""
    c = points.mean(axis=0)
    u, sv, vt = np.linalg.svd(points - c)
    return c, vt


def flipped_targets(base):
    """Rotate the triangle 180 deg about its major in-plane principal axis."""
    c, vt = principal_axes(base)
    axis = vt[0]
    R = cl.rotation_matrix(axis, math.pi)
    return c + (base - c) @ R.T


def translated_targets(spec, base, f, span, root_xyz):
    """Move the rigid triangle so its centroid sits at f * span from the root,
    along the crystal root-to-anchor direction."""
    c = base.mean(axis=0)
    direction = c - root_xyz
    direction = direction / np.linalg.norm(direction)
    new_c = root_xyz + direction * (f * span)
    return base + (new_c - c)


def frozen_spec(spec, n_eff):
    """Keep n_eff torsions spread along the chain, freeze the rest."""
    chain = cl.torsion_chain(spec)
    if chain is None or n_eff > len(chain):
        return None
    idx = sorted(set(np.linspace(0, len(chain) - 1, n_eff).round().astype(int)))
    if len(idx) < n_eff:
        return None
    keep = [chain[i] for i in idx]
    return cl.MoleculeSpec(coords=spec.coords, bonds=spec.bonds,
                           rotatable_bonds=keep, anchors=spec.anchors,
                           atom_names=spec.atom_names,
                           name=f"{spec.name} [{n_eff} torsions]",
                           rmsd_tolerance=spec.rmsd_tolerance,
                           max_iterations=spec.max_iterations)


# ------------------------------------------------------------------- one trial

def run_trial(spec, targets, rng, truth, cap, stall_k, stall_tol, start=None):
    """Perturb the starting conformation, close against ``targets``, label it."""
    if start is None:
        start, _ = cl.perturb_torsions(spec, rng, 180.0)
    floor = cl.kabsch_rmsd(start[spec.anchors], targets)
    res = cl.ccd_close(spec, start, targets, max_iterations=cap,
                       stall_passes=stall_k, stall_tol=stall_tol)
    return {
        "truth": truth,
        "accepted": int(res.converged),
        "stopped": res.stopped,
        "iterations": res.iterations,
        "initial_rmsd": round(res.initial_rmsd, 4),
        "final_rmsd": round(res.rmsd, 4),
        "kabsch_floor": round(floor, 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--cap", type=int, default=2000,
                    help="iteration cap for these runs (most are failures)")
    ap.add_argument("--stall-passes", type=int, default=50,
                    help="abort after this many passes without improvement")
    ap.add_argument("--stall-tol", type=float, default=1e-3)
    ap.add_argument("--reach-starts", type=int, default=24)
    ap.add_argument("--systems", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "results_refusal"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    wanted = args.systems.split(",") if args.systems else [s for s, _ in SYSTEMS]
    rows, geom_rows = [], []

    for tag, path in SYSTEMS:
        if tag not in wanted:
            continue
        spec = get_spec(path)
        tol = spec.rmsd_tolerance
        if not cl.anchors_are_rigid(spec):
            raise ValueError(f"{tag}: anchors are not mutually rigid; the "
                             "congruence and reach arguments do not apply")
        base = spec.coords[spec.anchors]
        bound, det = cl.reach_upper_bound(spec)
        root_xyz = spec.coords[det["root"]]
        rng = np.random.default_rng(args.seed + 977 * abs(hash(tag)) % 100000)
        span, _ = cl.max_reach(spec, rng, n_starts=args.reach_starts)
        geom_rows.append({
            "system": tag, "n_torsions": len(spec.rotatable_bonds),
            "root_atom": spec.atom_names[det["root"]],
            "crystal_root_to_centroid": round(det["crystal_distance"], 3),
            "attainable_span": round(span, 3),
            "rigorous_reach_bound": round(bound, 3),
            "span_over_bound": round(span / bound, 3),
            "anchor_triangle_area": round(0.5 * float(np.linalg.norm(np.cross(
                base[1] - base[0], base[2] - base[0]))), 2),
            "rmsd_tolerance": tol,
        })

        def record(cond, cell, truth, targets, trials=None, use_spec=None,
                   start_fn=None):
            sp = use_spec or spec
            r = np.random.default_rng(args.seed + hash((tag, cond, cell)) % 1000000)
            for t in range(trials or args.trials):
                tg = targets(r) if callable(targets) else targets
                st = start_fn(r) if start_fn else None
                row = run_trial(sp, tg, r, truth, args.cap, args.stall_passes,
                                args.stall_tol, start=st)
                row.update(system=tag, condition=cond, cell=str(cell), trial=t)
                rows.append(row)

        # --- condition: scale ------------------------------------------------
        for s in SCALES:
            tg = scaled_targets(base, s)
            floor = cl.kabsch_rmsd(base, tg)
            if floor > tol:
                truth = "infeasible"
            elif s == 1.0:
                truth = "feasible"           # the crystal conformation attains it
            else:
                truth = "indeterminate"
            record("scale", s, truth, tg)

        # --- condition: reach ------------------------------------------------
        for f in REACH_F:
            tg = translated_targets(spec, base, f, span, root_xyz)
            d = float(np.linalg.norm(tg.mean(axis=0) - root_xyz))
            truth = "infeasible" if d > bound else "indeterminate"
            record("reach", f, truth, tg)

        # --- condition: flip -------------------------------------------------
        record("flip", "180deg", "indeterminate", flipped_targets(base))

        # --- condition: positive control -------------------------------------
        def control_targets(r):
            xyz, _ = cl.perturb_torsions(spec, r, 180.0)
            return xyz[spec.anchors]
        record("control", "torsion-generated", "feasible", control_targets)

        # --- condition: DOF starvation ---------------------------------------
        for n_eff in DOF_LEVELS:
            red = frozen_spec(spec, n_eff)
            if red is None:
                continue

            def feas_targets(r, red=red):
                xyz, _ = cl.perturb_torsions(red, r, 180.0)
                return xyz[red.anchors]
            record("dof-feasible", n_eff, "feasible", feas_targets, use_spec=red)

            def gen_start(r, red=red):
                st, _ = cl.random_rigid_displacement(red.coords, r, 180.0, 5.0)
                return st
            record("dof-generic", n_eff, "indeterminate", base, use_spec=red,
                   start_fn=gen_start)

    trials_csv = os.path.join(args.out, f"refusal_trials{_sfx(args)}.csv")
    with open(trials_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["system", "condition", "cell", "trial",
                                           "truth", "accepted", "stopped",
                                           "iterations", "initial_rmsd",
                                           "final_rmsd", "kabsch_floor"])
        w.writeheader()
        w.writerows(rows)
    geom_csv = os.path.join(args.out, f"refusal_geometry{_sfx(args)}.csv")
    with open(geom_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(geom_rows[0]))
        w.writeheader()
        w.writerows(geom_rows)

    fa = [r for r in rows if r["truth"] == "infeasible" and r["accepted"]]
    fr = [r for r in rows if r["truth"] == "feasible" and not r["accepted"]]
    n_inf = sum(1 for r in rows if r["truth"] == "infeasible")
    n_fea = sum(1 for r in rows if r["truth"] == "feasible")
    print(f"{trials_csv}: {len(rows)} trials")
    print(f"provably infeasible {n_inf}: false acceptances {len(fa)}")
    print(f"provably feasible   {n_fea}: false refusals   {len(fr)}")
    if fa:
        print("DEFECT: accepted a provably infeasible target:", fa[:3])


def _sfx(args):
    return f"_{args.systems.replace(',', '-')}" if args.systems else ""


if __name__ == "__main__":
    main()

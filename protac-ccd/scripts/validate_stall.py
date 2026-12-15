"""Check that the stall detector does not change known-feasible results.

Pairs each trial: identical spec, identical starting conformation, identical
targets, run once with the part-1/2 settings (cap 10,000, no stall detection)
and once with the reduced cap and stall detector used by the refusal test.
Any trial that converges in one configuration and not the other is reported.
"""
import argparse, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import ccd_linker as cl
ROOT = os.path.join(HERE, "..")

SYSTEMS = [("MZ1-5T35", "specs/mz1_5t35_auto.json"),
           ("RN6-6BOY", "specs/rn6_6boy.json"),
           ("FX8-6HAY", "specs/fx8_6hay.json"),
           ("RN3-6BN7", "specs/rn3_6bn7.json"),
           ("TKY-6W8I", "specs/tky_6w8i.json"),
           ("WEP-7KHH", "specs/wep_7khh.json"),
           ("synthetic-8joint", "specs/synthetic_8joint.json")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--stall-passes", type=int, default=50)
    ap.add_argument("--stall-tol", type=float, default=1e-3)
    ap.add_argument("--systems", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "results_refusal"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    wanted = a.systems.split(",") if a.systems else [s for s, _ in SYSTEMS]

    rows = []
    for tag, path in SYSTEMS:
        if tag not in wanted:
            continue
        spec = cl.load_spec(os.path.join(ROOT, path))
        tgt = spec.coords[spec.anchors]
        for mode in ("rigid", "torsion"):
            rng = np.random.default_rng(a.seed + hash((tag, mode)) % 100000)
            for t in range(a.trials):
                if mode == "rigid":
                    start, _ = cl.random_rigid_displacement(spec.coords, rng, 180.0, 5.0)
                else:
                    start, _ = cl.perturb_torsions(spec, rng, 180.0)
                ref = cl.ccd_close(spec, start, tgt, max_iterations=10000)
                new = cl.ccd_close(spec, start, tgt, max_iterations=a.cap,
                                   stall_passes=a.stall_passes, stall_tol=a.stall_tol)
                rows.append({"system": tag, "mode": mode, "trial": t,
                             "ref_converged": int(ref.converged),
                             "stall_converged": int(new.converged),
                             "ref_iterations": ref.iterations,
                             "stall_iterations": new.iterations,
                             "ref_rmsd": round(ref.rmsd, 4),
                             "stall_rmsd": round(new.rmsd, 4),
                             "stall_stopped": new.stopped})
    sfx = f"_{a.systems}" if a.systems else ""
    out = os.path.join(a.out, f"stall_validation{sfx}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dis = [r for r in rows if r["ref_converged"] != r["stall_converged"]]
    print(f"{out}: {len(rows)} paired trials, {len(dis)} disagreements")
    for r in dis[:10]:
        print("  ", r)


if __name__ == "__main__":
    main()

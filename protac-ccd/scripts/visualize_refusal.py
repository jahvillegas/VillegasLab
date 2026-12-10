"""Write a viewable PDB for a refused closure.

Same two-file idea as visualize_closure.py, for a target the linker cannot
reach: the trajectory shows CCD driving the anchors as close as the geometry
allows and then stalling, and the overlay puts the best-effort conformation
next to the unreachable targets.

    python scripts/visualize_refusal.py --spec specs/mz1_5t35_auto.json \
        --condition scale --value 1.5 --out viz
"""
import argparse, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import ccd_linker as cl
import refusal_test as rt
from visualize_closure import role_bfactors, subsample


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--condition", choices=["scale", "reach", "flip"], required=True)
    ap.add_argument("--value", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--stall-passes", type=int, default=50)
    ap.add_argument("--reach-starts", type=int, default=24)
    ap.add_argument("--max-models", type=int, default=60)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "viz"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    spec = cl.load_spec(a.spec)
    base = spec.coords[spec.anchors]
    rng = np.random.default_rng(a.seed)
    bound, det = cl.reach_upper_bound(spec)
    root_xyz = spec.coords[det["root"]]

    if a.condition == "scale":
        targets = rt.scaled_targets(base, a.value)
        what = f"target triangle scaled by s = {a.value}"
    elif a.condition == "flip":
        targets = rt.flipped_targets(base)
        what = "target triangle rotated 180 deg about its major principal axis"
    else:
        span, _ = cl.max_reach(spec, rng, n_starts=a.reach_starts)
        targets = rt.translated_targets(spec, base, a.value, span, root_xyz)
        what = (f"target triangle translated to f = {a.value} of the attainable "
                f"span ({span:.1f} A)")

    floor = cl.kabsch_rmsd(base, targets)
    d = float(np.linalg.norm(targets.mean(axis=0) - root_xyz))
    provable = ("Kabsch floor exceeds the tolerance" if floor > spec.rmsd_tolerance
                else "centroid beyond the rigorous reach bound" if d > bound
                else "not provably infeasible")

    start, _ = cl.perturb_torsions(spec, rng, 180.0)
    res = cl.ccd_close(spec, start, targets, max_iterations=a.cap,
                       stall_passes=a.stall_passes, record_frames=True)

    header = [
        spec.name,
        f"REFUSAL TEST -- {what}",
        f"Kabsch floor {floor:.3f} A, tolerance {spec.rmsd_tolerance} A",
        f"target centroid {d:.2f} A from root atom {spec.atom_names[det['root']]}; "
        f"rigorous reach bound {bound:.2f} A",
        f"ground truth: {provable}",
        f"result: {'ACCEPTED' if res.converged else 'REFUSED'} ({res.stopped}) after "
        f"{res.iterations} passes, best anchor RMSD {res.rmsd:.3f} A",
        "B-factor: 100 anchor, 75 rotatable-bond atom, 50 moved by a torsion, 0 fixed",
    ]
    bf = role_bfactors(spec)
    tag = a.tag or (os.path.splitext(os.path.basename(a.spec))[0]
                    + f"_refused_{a.condition}{a.value if a.condition != 'flip' else ''}")

    frames, labels = subsample([spec.coords] + res.frames,
                               ["model 1: crystal conformation"] + res.frame_labels,
                               a.max_models)
    traj = os.path.join(a.out, f"{tag}_trajectory.pdb")
    cl.write_multimodel_pdb(traj, spec, frames, labels=labels, chain="X",
                            bfactors=bf, remarks=header)

    overlay = os.path.join(a.out, f"{tag}_overlay.pdb")
    lines = ["REMARK   " + h for h in header]
    lines.append("REMARK   chain A crystal, chain C best-effort conformation, "
                 "chain T unreachable targets")
    serial = 1
    for chain, xyz, rn in (("A", spec.coords, "REF"), ("C", res.coords, "CCD")):
        body = cl._pdb_atom_lines(xyz, spec.atom_names, None, rn, chain, 1, serial)
        lines += [l[:60] + "{:6.2f}".format(bf[k]) + l[66:] for k, l in enumerate(body)]
        lines += cl._conect_lines(spec.bonds, serial)
        serial += len(xyz)
    lines += cl._pdb_atom_lines(targets, [f"T{k+1}" for k in range(len(targets))],
                                ["N"] * len(targets), "TGT", "T", 1, serial)
    lines.append("END")
    with open(overlay, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{tag}: {'ACCEPTED' if res.converged else 'REFUSED'} ({res.stopped}), "
          f"best RMSD {res.rmsd:.3f} A vs floor {floor:.3f} A -> "
          f"{os.path.basename(traj)}, {os.path.basename(overlay)}")


if __name__ == "__main__":
    main()

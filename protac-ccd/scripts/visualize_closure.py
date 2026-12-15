"""Write viewable PDB files for a ccd_linker closure.

For each spec it produces two files:

  <case>_trajectory.pdb   multi-MODEL animation -- model 1 is the crystal
                          conformation, model 2 the displaced start, then one
                          model per CCD pass until closure.
  <case>_overlay.pdb      a single model holding three copies side by side:
                          chain A crystal (reference), chain B displaced start,
                          chain C the closed result, plus chain T, three single
                          atoms marking the permanent anchor targets.

B-factors encode the role of each atom, so colouring by B-factor shows the
mechanism directly: 100 = anchor, 50 = atom moved by at least one torsion,
0 = atom held fixed, and the two atoms of each rotatable bond are set to 75.

    python scripts/visualize_closure.py --spec specs/mz1_5t35_auto.json \
        --rotation 180 --translation 5 --seed 3 --out viz
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import ccd_linker as cl


def role_bfactors(spec):
    b = np.zeros(len(spec.coords))
    moved = set()
    for bond in spec.rotatable_bonds:
        moved |= set(spec.moving_sets[bond].tolist())
    for i in moved:
        b[i] = 50.0
    for i, j in spec.rotatable_bonds:
        b[i] = b[j] = 75.0
    for a in spec.anchors:
        b[a] = 100.0
    return b


def subsample(frames, labels, max_models):
    if len(frames) <= max_models:
        return frames, labels
    idx = sorted(set(np.linspace(0, len(frames) - 1, max_models).round().astype(int)))
    return [frames[i] for i in idx], [labels[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--rotation", type=float, default=180.0)
    ap.add_argument("--translation", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-models", type=int, default=60)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "viz"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    spec = cl.load_spec(args.spec)
    tag = args.tag or os.path.splitext(os.path.basename(args.spec))[0]
    targets = spec.coords[spec.anchors]
    bf = role_bfactors(spec)

    rng = np.random.default_rng(args.seed)
    start, info = cl.random_rigid_displacement(spec.coords, rng, args.rotation,
                                               args.translation)
    res = cl.ccd_close(spec, start, targets, record_frames=True)

    header = [
        f"{spec.name}",
        f"CCD closure, {len(spec.rotatable_bonds)} rotatable bonds, "
        f"anchors {[spec.atom_names[a] for a in spec.anchors]}",
        f"displacement {info['rotation_deg']:.1f} deg / {info['translation']:.2f} A, "
        f"seed {args.seed}",
        f"initial anchor RMSD {res.initial_rmsd:.3f} A, final {res.rmsd:.3f} A, "
        f"{'converged' if res.converged else 'NOT converged'} in {res.iterations} passes",
        "B-factor: 100 anchor, 75 rotatable-bond atom, 50 moved by a torsion, 0 fixed",
    ]

    frames = [spec.coords] + res.frames
    labels = ["model 1: crystal conformation (targets taken from here)"] + res.frame_labels
    frames, labels = subsample(frames, labels, args.max_models)
    traj = os.path.join(args.out, f"{tag}_trajectory.pdb")
    cl.write_multimodel_pdb(traj, spec, frames, labels=labels, resname="LIG",
                            chain="X", bfactors=bf, remarks=header)

    # overlay: three chains in one model, plus the anchor targets as chain T
    overlay = os.path.join(args.out, f"{tag}_overlay.pdb")
    lines = ["REMARK   " + h for h in header]
    lines.append("REMARK   chain A crystal, chain B displaced start, chain C closed, "
                 "chain T anchor targets")
    serial = 1
    for chain, xyz, rn in (("A", spec.coords, "REF"), ("B", start, "DIS"),
                           ("C", res.coords, "CCD")):
        body = cl._pdb_atom_lines(xyz, spec.atom_names, None, rn, chain, 1, serial)
        body = [ln[:60] + "{:6.2f}".format(bf[k]) + ln[66:] for k, ln in enumerate(body)]
        lines += body
        lines += cl._conect_lines(spec.bonds, serial)
        serial += len(xyz)
    tgt_names = [f"T{k+1}" for k in range(len(targets))]
    lines += cl._pdb_atom_lines(targets, tgt_names, ["N"] * len(targets), "TGT",
                                "T", 1, serial)
    lines.append("END")
    with open(overlay, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"{tag}: {'closed' if res.converged else 'FAILED'} "
          f"{res.initial_rmsd:.2f} -> {res.rmsd:.3f} A in {res.iterations} passes; "
          f"{len(frames)} models -> {os.path.basename(traj)}, {os.path.basename(overlay)}")


if __name__ == "__main__":
    main()

"""Build a synthetic branched chain and write it as a ccd_linker spec file.

The chain is a sequence of n_joints+1 backbone atoms with ideal internal
coordinates, capped by a rigid three-atom tip whose atoms serve as the anchors.
Every backbone bond except the terminal ones is rotatable, so the tip is a rigid
body carried by n_joints torsions.

This is a *generator*: it produces a JSON spec that the library then reads.  The
library contains no synthetic-molecule constants.

    python scripts/make_synthetic_spec.py --joints 3 --out specs/synthetic_3joint.json
"""
import argparse
import json
import math

import numpy as np


def place(a, b, c, bond, angle_deg, torsion_deg):
    """Natural extension reference frame: place D given A, B, C."""
    angle = math.radians(angle_deg)
    tors = math.radians(torsion_deg)
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-bond * math.cos(angle),
                   bond * math.sin(angle) * math.cos(tors),
                   bond * math.sin(angle) * math.sin(tors)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def build(n_joints, bond=1.53, angle=111.0, torsion=-65.0):
    """Backbone of n_joints+3 atoms plus a 3-atom rigid tip."""
    n_backbone = n_joints + 3
    xyz = [np.array([0.0, 0.0, 0.0]),
           np.array([bond, 0.0, 0.0]),
           np.array([bond - bond * math.cos(math.radians(angle)),
                     bond * math.sin(math.radians(angle)), 0.0])]
    for k in range(3, n_backbone):
        t = torsion + 37.0 * k          # vary torsions so the chain is not planar
        xyz.append(place(xyz[k - 3], xyz[k - 2], xyz[k - 1], bond, angle, t))
    bonds = [[k, k + 1] for k in range(n_backbone - 1)]

    # rigid tip: three atoms on the last backbone atom
    last = n_backbone - 1
    tip = []
    for k, t in enumerate((60.0, 180.0, 300.0)):
        tip.append(place(xyz[last - 2], xyz[last - 1], xyz[last], 1.47, 110.0, t))
    tip_idx = [n_backbone + k for k in range(3)]
    xyz.extend(tip)
    bonds.extend([[last, i] for i in tip_idx])

    # rotatable: the interior backbone bonds, n_joints of them
    rot = [[k, k + 1] for k in range(1, 1 + n_joints)]
    return np.array(xyz), bonds, rot, tip_idx


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--joints", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rmsd-tolerance", type=float, default=0.5)
    ap.add_argument("--max-iterations", type=int, default=10000)
    args = ap.parse_args()

    xyz, bonds, rot, anchors = build(args.joints)
    spec = {
        "name": f"synthetic chain, {args.joints} joints",
        "coords": [[round(float(v), 6) for v in p] for p in xyz],
        "atom_names": [f"B{i}" for i in range(len(xyz) - 3)] + ["T1", "T2", "T3"],
        "bonds": bonds,
        "rotatable_bonds": rot,
        "anchors": anchors,
        "rmsd_tolerance": args.rmsd_tolerance,
        "max_iterations": args.max_iterations,
    }
    with open(args.out, "w") as fh:
        json.dump(spec, fh, indent=2)
    print(f"wrote {args.out}: {len(xyz)} atoms, {len(rot)} rotatable bonds, "
          f"anchors {anchors}")


if __name__ == "__main__":
    main()

"""Propose a ccd_linker spec for a ligand in a PDB file.

Connectivity is inferred from covalent radii; rotatable bonds are the acyclic
(bridge) single bonds between two non-terminal heavy atoms.  Bonds that are
short for their element pair -- double bonds, amides, aryl-aryl conjugation --
are listed separately as *flagged* rather than silently included or excluded.

The output is a draft spec for the user to edit: choosing which torsions are
genuinely free and which atoms are the anchors is a decision about the
molecule, and ccd_linker deliberately has no opinion about either.

    python scripts/propose_spec.py --pdb data/5t35.pdb --chain D \
        --resname 759 --resseq 301 --out specs/mz1_5t35_draft.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ccd_linker as cl

from linker_spec import (COVALENT_RADII, SINGLE_BOND_MIN, infer_bonds,
                         bridges)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--resname")
    ap.add_argument("--resseq", type=int)
    ap.add_argument("--altloc")
    ap.add_argument("--hydrogens", action="store_true")
    ap.add_argument("--tolerance", type=float, default=0.45)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    coords, names, elements, _ = cl.read_residue_coords(
        args.pdb, args.chain, args.resname, args.resseq, args.altloc, args.hydrogens)
    bonds = infer_bonds(coords, elements, args.tolerance)
    br = bridges(len(coords), bonds)
    degree = {i: 0 for i in range(len(coords))}
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1

    free, flagged = [], []
    for (i, j) in bonds:
        if (i, j) not in br:
            continue                       # in a ring
        if degree[i] < 2 or degree[j] < 2:
            continue                       # terminal: rotation moves nothing
        ei, ej = elements[i].upper(), elements[j].upper()
        key = tuple(sorted((ei, ej)))
        d = float(np.linalg.norm(coords[i] - coords[j]))
        entry = {"bond": [i, j], "atoms": [names[i], names[j]],
                 "elements": [ei, ej], "length": round(d, 3)}
        if d < SINGLE_BOND_MIN.get(key, 0.0):
            entry["flag"] = "short for a single bond (double/amide/conjugated?)"
            flagged.append(entry)
        else:
            free.append(entry)

    draft = {
        "name": f"{args.resname or 'ligand'} from {os.path.basename(args.pdb)} chain {args.chain}",
        "source": {"pdb": os.path.relpath(args.pdb, os.path.dirname(os.path.abspath(args.out))),
                   "chain": args.chain, "resname": args.resname, "resseq": args.resseq,
                   "altloc": args.altloc, "include_hydrogens": bool(args.hydrogens)},
        "atom_names": names,
        "elements": elements,
        "bonds": [[i, j] for i, j in bonds],
        "rotatable_bonds": [e["bond"] for e in free],
        "anchors": [],
        "rmsd_tolerance": 0.5,
        "max_iterations": 10000,
        "_review": {
            "note": "EDIT ME: confirm rotatable_bonds, then choose three anchors.",
            "free_candidates": free,
            "flagged_candidates": flagged,
            "ring_bonds_excluded": sorted([list(b) for b in bonds if b not in br]),
        },
    }
    with open(args.out, "w") as fh:
        json.dump(draft, fh, indent=2)
    print(f"{len(coords)} atoms, {len(bonds)} bonds, "
          f"{len(free)} free candidates, {len(flagged)} flagged -> {args.out}")


if __name__ == "__main__":
    main()

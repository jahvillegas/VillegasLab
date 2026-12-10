"""Curate a ccd_linker spec for a PROTAC-like ligand in a PDB file.

scripts/propose_spec.py lists every acyclic single-bond candidate.  This script
goes one step further and makes the two choices a PROTAC closure needs:

  warheads        -- cut the molecule at every candidate torsion and treat each
                     resulting rigid fragment as a node of a tree.  The two
                     cores are the pair of fragments that maximises the size of
                     the smaller one, subject to at least --min-torsions free
                     bonds lying between them.  That picks two substantial,
                     anchorable rigid bodies separated by a real linker, rather
                     than the two ends of the longest chain (which tend to be
                     small terminal rings) or simply the two biggest fragments
                     (which can both sit on the same warhead).

  rotatable bonds -- the free single bonds on the tree path between those two
                     cores, oriented so that the anchor side is always distal.
                     Torsions off that path (terminal appendages, substituents
                     on either warhead) cannot change the core-to-core geometry
                     and are reported but held fixed.

  anchors         -- three atoms of the anchor-side core, chosen to maximise
                     the triangle area so the three points are well spread and
                     clearly non-collinear.  Atoms lying on a rotation axis are
                     excluded, so every anchor is moved by every torsion.

Both choices are written into a spec file that you can edit; the library still
reads everything from the spec and knows nothing about any molecule.

    python scripts/curate_spec.py --pdb data/6boy.pdb --chain B \
        --resname RN6 --resseq 502 --out specs/rn6_6boy.json
"""
import argparse
import itertools
import json
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import ccd_linker as cl
from linker_spec import (COVALENT_RADII, SINGLE_BOND_MIN, infer_bonds,
                         bridges, fragment_tree, tree_path, best_triangle)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--resname")
    ap.add_argument("--resseq", type=int)
    ap.add_argument("--altloc")
    ap.add_argument("--tolerance", type=float, default=0.45)
    ap.add_argument("--anchor-end", choices=["auto", "first", "last"], default="auto",
                    help="which end of the linker path carries the anchors")
    ap.add_argument("--min-torsions", type=int, default=6,
                    help="minimum free bonds required between the two cores; "
                         "six is the degree-of-freedom floor for three anchors")
    ap.add_argument("--rmsd-tolerance", type=float, default=0.5)
    ap.add_argument("--max-iterations", type=int, default=10000)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    coords, names, elements, _ = cl.read_residue_coords(
        args.pdb, args.chain, args.resname, args.resseq, args.altloc, False)
    n = len(coords)
    bonds = infer_bonds(coords, elements, args.tolerance)
    br = bridges(n, bonds)
    degree = {i: 0 for i in range(n)}
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1

    candidates, flagged = [], []
    for (i, j) in bonds:
        if (i, j) not in br or degree[i] < 2 or degree[j] < 2:
            continue
        key = tuple(sorted((elements[i].upper(), elements[j].upper())))
        d = float(np.linalg.norm(coords[i] - coords[j]))
        if d < SINGLE_BOND_MIN.get(key, 0.0):
            flagged.append(((i, j), round(d, 3)))
        else:
            candidates.append((i, j))

    frag, nf, tree = fragment_tree(n, bonds, candidates)
    sizes = [sum(1 for f in frag if f == k) for k in range(nf)]
    best = None
    for fa, fb in itertools.combinations(range(nf), 2):
        try:
            _pf, pb = tree_path(tree, fa, fb)
        except ValueError:
            continue
        if len(pb) < args.min_torsions:
            continue
        key = (min(sizes[fa], sizes[fb]), sizes[fa] + sizes[fb], len(pb))
        if best is None or key > best[0]:
            best = (key, fa, fb)
    if best is None:
        raise ValueError(f"no fragment pair separated by >= {args.min_torsions} torsions; "
                         "lower --min-torsions or check the bond perception")
    core_a, core_b = best[1], best[2]
    path_frags, path_bonds = tree_path(tree, core_a, core_b)

    end_a, end_b = path_frags[0], path_frags[-1]
    if args.anchor_end == "first":
        anchor_frag, orient = end_a, "first"
    elif args.anchor_end == "last":
        anchor_frag, orient = end_b, "last"
    else:                       # auto: the bulkier of the two cores
        anchor_frag = end_a if sizes[end_a] >= sizes[end_b] else end_b
        orient = "first" if anchor_frag == end_a else "last"

    # (orientation first: the anchor selection below needs the axis atoms)
    # Orient every rotatable bond (i, j) so that j -- and therefore the whole
    # distal set -- lies on the anchor side.  Then all anchors ride on every
    # torsion, which is the precondition ccd_linker checks.
    ordered = []
    for (i, j) in (path_bonds if orient == "last" else path_bonds[::-1]):
        ordered.append((i, j) if orient == "last" else (j, i))

    # Exclude atoms that sit on a rotation axis: they are not moved by their
    # own bond, so every anchor is driven by every torsion.
    on_axis = {a for bond in ordered for a in bond}
    cand_atoms = [k for k in range(n) if frag[k] == anchor_frag and k not in on_axis]
    if len(cand_atoms) < 3:
        raise ValueError("anchor fragment has fewer than three off-axis atoms")
    anchors, area = best_triangle(coords, cand_atoms)

    spec = {
        "name": args.name or f"{args.resname} from {os.path.basename(args.pdb)} chain {args.chain}",
        "source": {"pdb": os.path.relpath(os.path.abspath(args.pdb),
                                          os.path.dirname(os.path.abspath(args.out))).replace("\\", "/"),
                   "chain": args.chain, "resname": args.resname, "resseq": args.resseq,
                   "include_hydrogens": False},
        "atom_names": names,
        "bonds": [[i, j] for i, j in bonds],
        "rotatable_bonds": [[i, j] for i, j in ordered],
        "anchors": list(anchors),
        "rmsd_tolerance": args.rmsd_tolerance,
        "max_iterations": args.max_iterations,
        "_provenance": {
            "connectivity": "inferred from Cordero covalent radii (heavy atoms only)",
            "rotatable_bonds": (f"{len(ordered)} free single bonds on the path between the two "
                                f"largest rigid fragments ({sizes[core_a]} and {sizes[core_b]} "
                                f"atoms); oriented so the anchors are distal"),
            "anchors": (f"{[names[a] for a in anchors]} -- max-area triangle "
                        f"({area:.1f} A^2) among the off-axis atoms of the warhead "
                        f"core carrying them ({sizes[anchor_frag]} atoms)"),
            "held_fixed": {
                "ring_bonds": len([b for b in bonds if b not in br]),
                "short_for_single_bond": [[list(b), d] for b, d in flagged],
                "off_path_torsions": [list(b) for b in candidates
                                      if frozenset(b) not in
                                      {frozenset(x) for x in path_bonds}],
            },
            "edit_me": "every list above is user input; edit and re-run",
        },
    }
    with open(args.out, "w") as fh:
        json.dump(spec, fh, indent=2)

    chk = cl.load_spec(args.out)
    rep = chk.anchor_reachability()
    print(f"{os.path.basename(args.out)}: {n} atoms, {len(bonds)} bonds, "
          f"{len(ordered)} rotatable, anchors {[names[a] for a in anchors]} "
          f"(area {area:.1f} A^2), all-anchors-distal="
          f"{rep['all_anchors_distal_to_all_bonds']}, "
          f"off-path torsions held fixed: {len(spec['_provenance']['held_fixed']['off_path_torsions'])}")


if __name__ == "__main__":
    main()

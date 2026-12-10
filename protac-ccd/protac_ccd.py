#!/usr/bin/env python3
"""protac_ccd -- cyclic coordinate descent closure of a PROTAC linker.

A standalone command-line program.  Nothing in it is specific to any molecule:
a run is defined by a JSON control file (the "spec") that you generate from your
own PDB, naming your own anchor atoms.

Subcommands
-----------
  ligands     list the candidate ligands and chains in a PDB file
  make-spec   build the JSON control file from a PDB + three anchor atoms
  attach      add the target protein and the E3 ligase to a control file
  info        report the geometry of a spec (torsions, reach, anchor triangle)
  close       run one closure and write the closed structure as a PDB
  sample      run many closures against one target and report how many
              DISTINCT closed conformations exist for that target
  move        one rigid-body move of the target protein, then close the linker
  scan        many rigid-body moves: which fraction can the linker span?
  selftest    check the closure mathematics on a spec, no PDB needed

Run `protac_ccd.py <subcommand> --help` for the options of each.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "src"), os.path.join(HERE, "..", "src")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import ccd_linker as cl
import linker_spec as ls
import protein_bodies as pb


# ---------------------------------------------------------------- helpers

def _resolve_atoms(names, atom_names, what):
    """Accept atom names (preferred) or 0-based indices."""
    out = []
    for ref in names:
        if ref in atom_names:
            out.append(atom_names.index(ref))
            continue
        try:
            k = int(ref)
        except ValueError:
            raise SystemExit(
                f"error: {what} atom {ref!r} is not in the residue.\n"
                f"       available atoms: {' '.join(atom_names)}")
        if not 0 <= k < len(atom_names):
            raise SystemExit(f"error: {what} index {k} out of range")
        out.append(k)
    return out


def _load(spec_path):
    try:
        return cl.load_spec(spec_path)
    except Exception as exc:
        raise SystemExit(f"error: could not read spec {spec_path}: {exc}")


def _targets(args, spec):
    """Build the three target points from whichever option was given."""
    if getattr(args, "targets", None):
        v = [float(x) for x in args.targets]
        if len(v) != 9:
            raise SystemExit("error: --targets needs 9 numbers (x y z per anchor)")
        return np.array(v, float).reshape(3, 3), "explicit coordinates"
    if getattr(args, "targets_pdb", None):
        coords, names, _el, _ix = cl.read_residue_coords(
            args.targets_pdb, args.targets_chain, args.targets_resname,
            args.targets_resseq, None, False)
        if args.targets_atoms:
            idx = _resolve_atoms(args.targets_atoms, names, "target")
        else:
            idx = [names.index(spec.atom_names[a]) for a in spec.anchors]
        return coords[idx], f"anchor positions in {os.path.basename(args.targets_pdb)}"
    return spec.coords[spec.anchors], "the spec's own (crystal) anchor positions"


def _start(args, spec, rng):
    """Build the starting conformation."""
    mode = args.start
    if mode == "crystal":
        return np.array(spec.coords, copy=True), "deposited conformation"
    xyz, _before = cl.extend_linker(spec)
    if mode == "extended":
        return xyz, "fully extended linker (every rotatable torsion at 180 deg)"
    xyz, _ = cl.perturb_torsions(spec, rng, args.randomize, coords=xyz)
    return xyz, (f"fully extended, then every torsion randomised by up to "
                 f"+/-{args.randomize:g} deg")


def _role_bfactors(spec):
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


# ---------------------------------------------------------------- make-spec

def cmd_make_spec(args):
    coords, names, elements, _ = cl.read_residue_coords(
        args.pdb, args.chain, args.resname, args.resseq, args.altloc,
        args.include_hydrogens)
    n = len(coords)
    bonds = ls.infer_bonds(coords, elements, args.tolerance)
    free, flagged = ls.candidate_torsions(coords, elements, bonds,
                                          strict=not args.allow_conjugated)
    anchors = _resolve_atoms(args.anchors, names, "anchor")
    if len(set(anchors)) != 3:
        raise SystemExit("error: --anchors needs three distinct atoms")

    frag, nf, tree = ls.fragment_tree(n, bonds, free)
    fa = {frag[a] for a in anchors}
    if len(fa) != 1:
        groups = {}
        for i in range(n):
            groups.setdefault(frag[i], []).append(names[i])
        msg = ["error: the three anchor atoms are not mutually rigid -- they lie in",
               "       different rigid fragments, so a torsion would change the",
               "       anchor triangle and the closure would be ill-posed.",
               "       Your anchors fall in these fragments:"]
        for f in sorted(fa):
            msg.append(f"         fragment {f}: "
                       + " ".join(nm for nm in groups[f] if nm in args.anchors))
        big = max(groups, key=lambda f: len(groups[f]))
        msg.append("       Pick all three from one fragment, for example from the "
                   f"largest ({len(groups[big])} atoms):")
        msg.append("         " + " ".join(groups[big]))
        raise SystemExit("\n".join(msg))
    anchor_frag = fa.pop()

    if args.root_atom:
        root_idx = _resolve_atoms([args.root_atom], names, "root")[0]
        root_frag = frag[root_idx]
        if root_frag == anchor_frag:
            raise SystemExit("error: --root-atom is in the same rigid fragment as "
                             "the anchors; there would be no torsions between them")
    else:
        root_frag = ls.farthest_fragment(tree, anchor_frag)

    path_frags, path_bonds = ls.tree_path(tree, root_frag, anchor_frag)
    if not path_bonds:
        raise SystemExit("error: no rotatable bonds lie between the root and the "
                         "anchors; nothing could move")
    ordered = [(i, j) for (i, j) in path_bonds]       # j already on the anchor side

    on_axis = {a for bond in ordered for a in bond}
    bad = [names[a] for a in anchors if a in on_axis]
    if bad:
        cand = [names[k] for k in range(n)
                if frag[k] == anchor_frag and k not in on_axis]
        raise SystemExit(
            f"error: anchor atom(s) {' '.join(bad)} lie on a rotation axis, so the\n"
            f"       last torsion cannot move them. Choose from: {' '.join(cand)}")

    tri = ls.triangle_area(coords[anchors])
    if tri < args.min_triangle_area:
        raise SystemExit(
            f"error: the anchor triangle area is {tri:.2f} A^2, below "
            f"--min-triangle-area {args.min_triangle_area:g}.\n"
            "       Three anchors that close together constrain the warhead "
            "orientation only weakly.\n"
            "       Pick atoms further apart, or lower the threshold if this is "
            "deliberate.")

    spec = {
        "name": args.name or f"{args.resname or 'ligand'} from "
                             f"{os.path.basename(args.pdb)} chain {args.chain}",
        "source": {"pdb": os.path.relpath(
                        os.path.abspath(args.pdb),
                        os.path.dirname(os.path.abspath(args.out))).replace("\\", "/"),
                   "chain": args.chain, "resname": args.resname,
                   "resseq": args.resseq, "altloc": args.altloc,
                   "include_hydrogens": bool(args.include_hydrogens)},
        "atom_names": names,
        "elements": elements,
        "bonds": [[i, j] for i, j in bonds],
        "rotatable_bonds": [[i, j] for i, j in ordered],
        "anchors": [names[a] for a in anchors],
        "rmsd_tolerance": args.rmsd_tolerance,
        "max_iterations": args.max_iterations,
        "_provenance": {
            "anchors": "chosen by the user on the command line",
            "connectivity": f"inferred from covalent radii, tolerance "
                            f"{args.tolerance} A",
            "rotatable_bonds": f"{len(ordered)} free single bonds on the path from "
                               f"the root fragment to the anchor fragment",
            "root_atom": names[ordered[0][0]],
            "held_fixed": {
                "ring_bonds": len(bonds) - len(ls.bridges(n, bonds)),
                "short_for_single_bond": [[list(b), d] for b, d in flagged],
                "off_path_torsions": [list(b) for b in free
                                      if frozenset(b) not in
                                      {frozenset(x) for x in path_bonds}],
            },
            "edit_me": "every list above is user input; edit this file and re-run",
        },
    }
    with open(args.out, "w") as fh:
        json.dump(spec, fh, indent=2)

    chk = cl.load_spec(args.out)
    bound, det = cl.reach_upper_bound(chk)
    print(f"wrote {args.out}")
    print(f"  residue        {args.resname or '?'} {args.resseq or ''} chain "
          f"{args.chain}: {n} heavy atoms, {len(bonds)} bonds")
    print(f"  anchors        {' '.join(names[a] for a in anchors)}  "
          f"(triangle area {tri:.1f} A^2)")
    print(f"  rotatable      {len(ordered)} torsions, root atom "
          f"{names[ordered[0][0]]}")
    print(f"  held fixed     {len(flagged)} conjugated/amide, "
          f"{len(spec['_provenance']['held_fixed']['off_path_torsions'])} off-path")
    print(f"  anchors rigid  {cl.anchors_are_rigid(chk)}   "
          f"reach bound {bound:.1f} A (crystal {det['crystal_distance']:.1f} A)")


# -------------------------------------------------------------------- info

def cmd_info(args):
    spec = _load(args.spec)
    bound, det = cl.reach_upper_bound(spec)
    base = spec.coords[spec.anchors]
    print(f"{spec.name}")
    print(f"  atoms            {len(spec.coords)}")
    print(f"  rotatable bonds  {len(spec.rotatable_bonds)}")
    print(f"  anchors          {' '.join(spec.atom_names[a] for a in spec.anchors)}"
          f"  (triangle area {ls.triangle_area(base):.1f} A^2)")
    print(f"  anchors rigid    {cl.anchors_are_rigid(spec)}")
    print(f"  root atom        {spec.atom_names[det['root']]} "
          f"({len(cl.fixed_atoms(spec))} atoms never move)")
    print(f"  root -> anchors  {det['crystal_distance']:.2f} A in this structure")
    print(f"  reach bound      {bound:.2f} A (rigorous upper limit)")
    ext, before = cl.extend_linker(spec)
    print(f"  fully extended   "
          f"{np.linalg.norm(ext[spec.anchors].mean(0) - spec.coords[det['root']]):.2f} A")
    if args.span:
        rng = np.random.default_rng(args.seed)
        span, _ = cl.max_reach(spec, rng, n_starts=args.span_starts)
        print(f"  attainable span  {span:.2f} A (multi-start maximum, "
              f"{args.span_starts} starts)")
    print(f"  tolerance        {spec.rmsd_tolerance} A, cap "
          f"{spec.max_iterations} passes")


# ------------------------------------------------------------------- close

def cmd_close(args):
    spec = _load(args.spec)
    rng = np.random.default_rng(args.seed)
    targets, tdesc = _targets(args, spec)
    start, sdesc = _start(args, spec, rng)
    if args.displace > 0 or args.displace_translation > 0:
        start, _info = cl.random_rigid_displacement(
            start, rng, args.displace, args.displace_translation)
        sdesc += f", then displaced {args.displace:g} deg / " \
                 f"{args.displace_translation:g} A"

    floor = cl.kabsch_rmsd(start[spec.anchors], targets)
    bound, det = cl.reach_upper_bound(spec)
    reach = float(np.linalg.norm(targets.mean(0) - start[det["root"]]))

    res = cl.ccd_close(spec, start, targets,
                       rmsd_tolerance=args.rmsd_tolerance,
                       max_iterations=args.max_iterations,
                       stall_passes=args.stall_passes,
                       record_frames=bool(args.trajectory))
    tol = args.rmsd_tolerance or spec.rmsd_tolerance

    print(f"start            {sdesc}")
    print(f"targets          {tdesc}")
    print(f"geometric floor  {floor:.3f} A "
          + ("(above tolerance: NO closure exists)" if floor > tol else ""))
    print(f"target distance  {reach:.2f} A from root, bound {bound:.2f} A "
          + ("(beyond reach: NO closure exists)" if reach > bound else ""))
    print(f"initial RMSD     {res.initial_rmsd:.3f} A")
    print(f"result           {'CLOSED' if res.converged else 'REFUSED'} "
          f"({res.stopped}) after {res.iterations} passes, "
          f"{res.bond_rotations} bond rotations")
    print(f"final RMSD       {res.rmsd:.3f} A  (tolerance {tol} A)")

    if args.out:
        header = [spec.name,
                  f"start: {sdesc}", f"targets: {tdesc}",
                  f"{'CLOSED' if res.converged else 'REFUSED'} ({res.stopped}) "
                  f"in {res.iterations} passes, anchor RMSD {res.rmsd:.3f} A",
                  "B-factor: 100 anchor, 75 rotatable-bond atom, 50 moved, 0 fixed"]
        cl.write_pdb(args.out, spec, res.coords, bfactors=_role_bfactors(spec),
                     remarks=header)
        print(f"wrote            {args.out}")
    if args.trajectory:
        cl.write_multimodel_pdb(args.trajectory, spec,
                                [start] + res.frames,
                                labels=["model 1: starting conformation"]
                                       + res.frame_labels,
                                bfactors=_role_bfactors(spec),
                                remarks=[spec.name, f"start: {sdesc}"])
        print(f"wrote            {args.trajectory}")
    return 0 if res.converged else 1


# ------------------------------------------------------------------ sample

def cmd_sample(args):
    """Many randomised starts against ONE target: how many distinct solutions?"""
    spec = _load(args.spec)
    rng = np.random.default_rng(args.seed)
    targets, tdesc = _targets(args, spec)
    tol = args.rmsd_tolerance or spec.rmsd_tolerance

    extended, _ = cl.extend_linker(spec)
    closed, rows = [], []
    for t in range(args.trials):
        start, _ = cl.perturb_torsions(spec, rng, args.randomize, coords=extended)
        res = cl.ccd_close(spec, start, targets, rmsd_tolerance=tol,
                           max_iterations=args.max_iterations,
                           stall_passes=args.stall_passes)
        rows.append({"trial": t, "converged": int(res.converged),
                     "stopped": res.stopped, "passes": res.iterations,
                     "initial_rmsd": round(res.initial_rmsd, 4),
                     "final_rmsd": round(res.rmsd, 4)})
        if res.converged:
            closed.append(res.coords)

    print(f"targets          {tdesc}")
    print(f"start            fully extended, torsions randomised +/-"
          f"{args.randomize:g} deg each trial")
    print(f"trials           {args.trials}")
    print(f"closed           {len(closed)}  ({len(closed)/args.trials:.0%})")
    if not closed:
        print("no closure found -- this target may be unreachable for this linker")
        return 1

    reps, labels = cl.cluster_conformers(closed, cutoff=args.rmsd_cluster)
    sizes = [labels.count(c) for c in range(len(reps))]
    pair = [cl.conformer_rmsd(closed[a], closed[b])
            for a in range(len(closed)) for b in range(a + 1, len(closed))]
    print(f"distinct         {len(reps)} conformations at a "
          f"{args.rmsd_cluster:g} A cutoff  (cluster sizes "
          f"{', '.join(str(s) for s in sorted(sizes, reverse=True)[:8])}"
          f"{' ...' if len(sizes) > 8 else ''})")
    if pair:
        print(f"pairwise RMSD    min {min(pair):.2f} A, median "
              f"{float(np.median(pair)):.2f} A, max {max(pair):.2f} A")
    anchor_sp = [cl.conformer_rmsd(closed[a], closed[b], spec.anchors)
                 for a in range(len(closed)) for b in range(a + 1, len(closed))]
    if anchor_sp:
        print(f"anchor spread    max {max(anchor_sp):.3f} A  (all within tolerance "
              f"of the same target)")

    if args.out:
        frames = [closed[r] for r in reps][:args.max_models]
        cl.write_multimodel_pdb(
            args.out, spec, frames,
            labels=[f"distinct conformation {k + 1} of {len(reps)}"
                    for k in range(len(frames))],
            bfactors=_role_bfactors(spec),
            remarks=[spec.name,
                     f"{len(reps)} distinct closed conformations for ONE target",
                     f"from {len(closed)} successful closures in {args.trials} trials",
                     f"clustered at {args.rmsd_cluster:g} A all-atom RMSD"])
        print(f"wrote            {args.out} ({len(frames)} models)")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote            {args.csv}")
    return 0


# ---------------------------------------------------------------- selftest

def cmd_selftest(args):
    spec = _load(args.spec)
    rng = np.random.default_rng(args.seed)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")

    print(f"self-test on {spec.name}")
    check("anchors are mutually rigid", cl.anchors_are_rigid(spec))

    # closed-form angle beats a dense scan
    origin = spec.coords[spec.rotatable_bonds[0][1]]
    axis = origin - spec.coords[spec.rotatable_bonds[0][0]]
    mov = spec.coords[spec.anchors]
    tgt = mov + rng.normal(size=mov.shape)
    ang, _ = cl.optimal_rotation_angle(mov, tgt, origin, axis)
    best = min(float(np.sum((cl.rotate_subset(mov, range(3), origin, axis, a)
                             - tgt) ** 2))
               for a in np.linspace(-np.pi, np.pi, 20000, endpoint=False))
    got = float(np.sum((cl.rotate_subset(mov, range(3), origin, axis, ang) - tgt) ** 2))
    check("closed-form angle matches a 20,000-point scan", got <= best + 1e-6,
          f"({got:.6f} vs {best:.6f})")

    ext, _before = cl.extend_linker(spec)
    after = cl.torsion_angles(spec, ext)
    check("extension sets every torsion to 180 deg",
          max(abs(abs(a) - 180.0) for a in after) < 1e-6)
    drift = max(abs(np.linalg.norm(spec.coords[i] - spec.coords[j])
                    - np.linalg.norm(ext[i] - ext[j])) for i, j in spec.bonds)
    check("extension preserves every bond length", drift < 1e-6, f"(max {drift:.2e} A)")

    bound, det = cl.reach_upper_bound(spec)
    worst = 0.0
    for _ in range(100):
        xyz, _ = cl.perturb_torsions(spec, rng, 180.0)
        worst = max(worst, float(np.linalg.norm(
            xyz[spec.anchors].mean(0) - spec.coords[det["root"]])))
    check("no conformation exceeds the reach bound", worst <= bound + 1e-9,
          f"(max {worst:.2f} of {bound:.2f} A)")

    targets = spec.coords[spec.anchors]
    start, _ = cl.perturb_torsions(spec, rng, 180.0)
    res = cl.ccd_close(spec, start, targets, max_iterations=2000, stall_passes=50)
    check("closes a target it can reach", res.converged,
          f"({res.rmsd:.3f} A in {res.iterations} passes)")

    base = spec.coords[spec.anchors]
    bad = base.mean(0) + (base - base.mean(0)) * 2.0
    floor = cl.kabsch_rmsd(base, bad)
    r2 = cl.ccd_close(spec, start, bad, max_iterations=2000, stall_passes=50)
    check("refuses a geometrically impossible target",
          (not r2.converged) and r2.rmsd >= floor - 1e-6,
          f"(best {r2.rmsd:.3f} A, floor {floor:.3f} A)")

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


# ------------------------------------------------- layer two: the proteins

def _protein_block(spec_path):
    with open(spec_path) as fh:
        d = json.load(fh)
    return d.get("proteins")


def _load_bodies(spec, spec_path):
    """Read the fixed and mobile proteins declared in the spec."""
    block = _protein_block(spec_path)
    if not block:
        raise SystemExit(
            "error: this control file has no proteins in it.\n"
            "       Add them first, for example:\n"
            "         python protac_ccd.py attach --spec <spec> \\\n"
            "             --fixed-chains B C D --mobile-chains A --out <spec>")
    base = os.path.dirname(os.path.abspath(spec_path))
    out = {}
    for role in ("fixed", "mobile"):
        b = block[role]
        path = b["pdb"]
        if not os.path.isabs(path):
            path = os.path.join(base, path)
        out[role] = pb.read_protein(path, b["chains"], b.get("name", role))
    return out


def _ends(spec):
    """Which end of the ligand is which: root atom and anchor centroid."""
    _bound, det = cl.reach_upper_bound(spec)
    return spec.coords[det["root"]], spec.coords[spec.anchors].mean(axis=0)


def cmd_attach(args):
    spec = _load(args.spec)
    with open(args.spec) as fh:
        d = json.load(fh)
    src = d.get("source", {})
    fixed_pdb = args.fixed_pdb or src.get("pdb")
    mobile_pdb = args.mobile_pdb or src.get("pdb")
    if not fixed_pdb or not mobile_pdb:
        raise SystemExit("error: give --fixed-pdb and --mobile-pdb, or use a spec "
                         "that records its source PDB")
    base = os.path.dirname(os.path.abspath(args.spec))
    fixed = pb.read_protein(fixed_pdb if os.path.isabs(fixed_pdb)
                            else os.path.join(base, fixed_pdb),
                            args.fixed_chains, args.fixed_name)
    mobile = pb.read_protein(mobile_pdb if os.path.isabs(mobile_pdb)
                             else os.path.join(base, mobile_pdb),
                             args.mobile_chains, args.mobile_name)

    # Sanity check: the fixed protein must hold the root end of the linker and
    # the mobile protein the anchor end, otherwise moving it moves nothing.
    root_xyz, anchor_xyz = _ends(spec)
    d_fixed_root = pb.min_interbody_distance(fixed.coords, root_xyz[None, :])
    d_fixed_anc = pb.min_interbody_distance(fixed.coords, anchor_xyz[None, :])
    d_mob_root = pb.min_interbody_distance(mobile.coords, root_xyz[None, :])
    d_mob_anc = pb.min_interbody_distance(mobile.coords, anchor_xyz[None, :])
    swapped = (d_fixed_anc < d_fixed_root) and (d_mob_root < d_mob_anc)
    if swapped:
        raise SystemExit(
            "error: the two proteins look swapped.\n"
            f"       The fixed protein is nearer the anchor end "
            f"({d_fixed_anc:.1f} A) than the root end ({d_fixed_root:.1f} A).\n"
            "       The MOBILE protein must be the one bonded to the anchor end,\n"
            "       because that is the end the linker swings. Exchange "
            "--fixed-chains and --mobile-chains.")

    d["proteins"] = {
        "_comment": ("fixed = the protein holding the root end of the linker; "
                     "mobile = the protein holding the anchor end, which is "
                     "given the rigid-body move. Edit chains to use a different "
                     "copy in the asymmetric unit."),
        "fixed": {"pdb": os.path.relpath(os.path.abspath(
                      fixed_pdb if os.path.isabs(fixed_pdb)
                      else os.path.join(base, fixed_pdb)), base).replace("\\", "/"),
                  "chains": list(args.fixed_chains),
                  "name": args.fixed_name or "fixed protein"},
        "mobile": {"pdb": os.path.relpath(os.path.abspath(
                       mobile_pdb if os.path.isabs(mobile_pdb)
                       else os.path.join(base, mobile_pdb)), base).replace("\\", "/"),
                   "chains": list(args.mobile_chains),
                   "name": args.mobile_name or "mobile protein"},
    }
    out = args.out or args.spec
    with open(out, "w") as fh:
        json.dump(d, fh, indent=2)
    print(f"wrote {out}")
    print(f"  fixed    {args.fixed_name or 'protein'} chains "
          f"{','.join(args.fixed_chains)}: {len(fixed)} atoms "
          f"(holds the root end, {d_fixed_root:.1f} A away)")
    print(f"  mobile   {args.mobile_name or 'protein'} chains "
          f"{','.join(args.mobile_chains)}: {len(mobile)} atoms "
          f"(holds the anchor end, {d_mob_anc:.1f} A away)")
    print(f"  contact  closest approach between them is "
          f"{pb.min_interbody_distance(fixed.coords, mobile.coords):.2f} A "
          f"in this structure")


def _write_complex(path, spec, ligand_xyz, fixed, mobile, remarks):
    lines = ["REMARK   " + r for r in remarks]
    serial = 1
    lines += fixed.pdb_lines(serial)
    serial += len(fixed)
    lig = cl._pdb_atom_lines(ligand_xyz, spec.atom_names, None, "LIG", "L", 1,
                             serial)
    lines += lig
    lines += cl._conect_lines(spec.bonds, serial)
    serial += len(ligand_xyz)
    lines += mobile.pdb_lines(serial)
    lines.append("END")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _one_move(spec, bodies, rng, args, tol):
    """Rigid-body move of the mobile protein, then close the linker onto it."""
    mobile, fixed = bodies["mobile"], bodies["fixed"]
    anchors0 = spec.coords[spec.anchors]
    pivot = (mobile.coords.mean(axis=0) if args.pivot == "protein"
             else anchors0.mean(axis=0))
    R, t, info = pb.random_rigid_move(rng, args.rotation, args.translation, pivot)

    # The warhead sits in the mobile protein's pocket, so the targets ride with it.
    targets = anchors0 @ R.T + t
    start = (cl.extend_linker(spec)[0] if args.start == "extended"
             else np.array(spec.coords, copy=True))
    res = cl.ccd_close(spec, start, targets, rmsd_tolerance=tol,
                       max_iterations=args.max_iterations,
                       stall_passes=args.stall_passes)
    out = {"rotation_deg": round(info["rotation_deg"], 2),
           "translation": round(info["translation"], 3),
           "accepted": int(res.converged), "stopped": res.stopped,
           "passes": res.iterations, "final_rmsd": round(res.rmsd, 4)}
    if not res.converged:
        return out, None, None, None

    # Carry the protein with the linker end it is bonded to.
    R2, t2 = pb.rigid_transform(anchors0, res.coords[spec.anchors])
    placed = mobile.transformed(R2, t2)
    out["pose_deviation"] = round(float(np.sqrt(np.mean(np.sum(
        ((mobile.coords @ R.T + t) - placed.coords) ** 2, axis=1)))), 3)
    out["min_protein_distance"] = round(
        pb.min_interbody_distance(fixed.coords, placed.coords), 2)
    return out, res, placed, targets


def cmd_move(args):
    spec = _load(args.spec)
    bodies = _load_bodies(spec, args.spec)
    tol = args.rmsd_tolerance or spec.rmsd_tolerance
    rng = np.random.default_rng(args.seed)
    row, res, placed, _targets = _one_move(spec, bodies, rng, args, tol)

    print(f"fixed            {bodies['fixed'].name} ({len(bodies['fixed'])} atoms)")
    print(f"mobile           {bodies['mobile'].name} ({len(bodies['mobile'])} atoms)")
    print(f"move             {row['rotation_deg']:.1f} deg, "
          f"{row['translation']:.2f} A about the "
          f"{'protein centroid' if args.pivot == 'protein' else 'warhead'}")
    print(f"result           {'ACCEPTED' if row['accepted'] else 'REJECTED'} "
          f"({row['stopped']}) after {row['passes']} passes")
    print(f"final RMSD       {row['final_rmsd']:.3f} A  (tolerance {tol} A)")
    if not row["accepted"]:
        print("the linker cannot span this arrangement, so the move is rejected")
        return 1
    print(f"pose deviation   {row['pose_deviation']:.3f} A from the requested pose")
    print(f"closest contact  {row['min_protein_distance']:.2f} A between the two "
          f"proteins (reported only, not used to accept or reject)")
    if args.out:
        _write_complex(args.out, spec, res.coords, bodies["fixed"], placed,
                       [spec.name,
                        f"layer two: rigid-body move {row['rotation_deg']:.1f} deg / "
                        f"{row['translation']:.2f} A, linker closed by CCD",
                        f"anchor RMSD {row['final_rmsd']:.3f} A in "
                        f"{row['passes']} passes",
                        f"chains of {bodies['fixed'].name} = fixed protein; "
                        f"chain L = linker; "
                        f"chains of {bodies['mobile'].name} = moved protein",
                        "no energy function, no scoring, no minimisation"])
        print(f"wrote            {args.out}")
    return 0


def cmd_scan(args):
    spec = _load(args.spec)
    bodies = _load_bodies(spec, args.spec)
    tol = args.rmsd_tolerance or spec.rmsd_tolerance
    rng = np.random.default_rng(args.seed)
    rows, kept = [], 0
    os.makedirs(args.out_dir, exist_ok=True) if args.out_dir else None
    for k in range(args.trials):
        row, res, placed, _t = _one_move(spec, bodies, rng, args, tol)
        row["trial"] = k
        rows.append(row)
        if row["accepted"] and args.out_dir and kept < args.max_write:
            _write_complex(os.path.join(args.out_dir, f"accepted_{kept:03d}.pdb"),
                           spec, res.coords, bodies["fixed"], placed,
                           [spec.name, f"accepted move {k}: "
                            f"{row['rotation_deg']:.1f} deg / "
                            f"{row['translation']:.2f} A"])
            kept += 1
    acc = [r for r in rows if r["accepted"]]
    print(f"moves            {args.trials} random rigid-body moves of "
          f"{bodies['mobile'].name}")
    print(f"magnitude        up to {args.rotation:g} deg and "
          f"{args.translation:g} A about the "
          f"{'protein centroid' if args.pivot == 'protein' else 'warhead'}")
    print(f"accepted         {len(acc)}  ({len(acc)/args.trials:.1%}) -- the "
          f"linker can span these")
    print(f"rejected         {args.trials - len(acc)}  the linker cannot reach")
    if acc:
        p = [r["passes"] for r in acc]
        d = [r["min_protein_distance"] for r in acc]
        print(f"passes to close  median {int(np.median(p))}, max {max(p)}")
        print(f"closest contact  median {np.median(d):.2f} A, min {min(d):.2f} A "
              f"(diagnostic only)")
    if args.csv:
        keys = ["trial", "rotation_deg", "translation", "accepted", "stopped",
                "passes", "final_rmsd", "pose_deviation", "min_protein_distance"]
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"wrote            {args.csv}")
    if args.out_dir:
        print(f"wrote            {kept} accepted complexes in {args.out_dir}")
    return 0


def cmd_ligands(args):
    """List HETATM residues and protein chains, so a new structure can be set up."""
    import collections
    skip = {"HOH", "WAT", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "MPD", "ACT",
            "CL", "NA", "MG", "ZN", "CA", "K", "IOD", "BR", "NO3", "FMT", "DMS",
            "TRS", "EPE", "IMD", "CAC", "NH4", "FLC", "CIT", "MES"}
    het = collections.Counter()
    prot = collections.Counter()
    names = {}
    model = 1
    for line in open(args.pdb):
        if line.startswith("MODEL"):
            try:
                model = int(line[10:14])
            except ValueError:
                model += 1
        elif line.startswith("ENDMDL"):
            break
        elif line.startswith("HETATM") and line[76:78].strip() != "H":
            key = (line[17:20].strip(), line[21], line[22:26].strip())
            het[key] += 1
        elif line.startswith("ATOM"):
            prot[line[21]] += 1
        elif line.startswith("HETNAM"):
            k = line[11:14].strip()
            names[k] = (names.get(k, "") + " " + line[15:].strip()).strip()

    print(f"{os.path.basename(args.pdb)}")
    print(f"  protein chains   " + ", ".join(
        f"{c} ({n} atoms)" for c, n in sorted(prot.items())))
    big = [(k, v) for k, v in het.items()
           if v >= args.min_atoms and k[0] not in skip]
    if not big:
        print(f"  no HETATM residue with at least {args.min_atoms} heavy atoms")
        return 1
    print(f"  candidate ligands (>= {args.min_atoms} heavy atoms, solvent removed):")
    for (res, ch, seq), n in sorted(big, key=lambda x: -x[1]):
        label = names.get(res, "")
        print(f"    --resname {res} --chain {ch} --resseq {seq}   {n:>3d} atoms"
              + (f"   {label[:46]}" if label else ""))
    res, ch, seq = sorted(big, key=lambda x: -x[1])[0][0]
    coords, atom_names, _el, _ix = cl.read_residue_coords(args.pdb, ch, res, int(seq))
    print(f"  atom names in {res} {seq} chain {ch} (pick three for --anchors):")
    for k in range(0, len(atom_names), 12):
        print("    " + " ".join(f"{a:<5s}" for a in atom_names[k:k + 12]))
    return 0


# -------------------------------------------------------------------- main

def build_parser():
    p = argparse.ArgumentParser(
        prog="protac_ccd.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    lg = sub.add_parser("ligands", help="list candidate ligands and chains in a PDB")
    lg.add_argument("--pdb", required=True)
    lg.add_argument("--min-atoms", type=int, default=20,
                    help="ignore HETATM residues smaller than this")
    lg.set_defaults(func=cmd_ligands)

    m = sub.add_parser("make-spec", help="build the JSON control file from a PDB")
    m.add_argument("--pdb", required=True)
    m.add_argument("--chain", required=True)
    m.add_argument("--resname", help="residue name of the ligand, e.g. 759")
    m.add_argument("--resseq", type=int, help="residue number, e.g. 301")
    m.add_argument("--altloc")
    m.add_argument("--anchors", nargs=3, required=True, metavar="ATOM",
                   help="three atom NAMES from the PDB (your choice)")
    m.add_argument("--out", required=True)
    m.add_argument("--root-atom", help="atom at the far end; default is the "
                                       "fragment furthest from the anchors")
    m.add_argument("--name", default="")
    m.add_argument("--tolerance", type=float, default=0.45,
                   help="covalent-radius slack for bond perception (A)")
    m.add_argument("--allow-conjugated", action="store_true",
                   help="also treat amide/conjugated bonds as rotatable")
    m.add_argument("--include-hydrogens", action="store_true")
    m.add_argument("--rmsd-tolerance", type=float, default=0.5)
    m.add_argument("--max-iterations", type=int, default=10000)
    m.add_argument("--min-triangle-area", type=float, default=2.0)
    m.set_defaults(func=cmd_make_spec)

    i = sub.add_parser("info", help="report the geometry of a spec")
    i.add_argument("--spec", required=True)
    i.add_argument("--span", action="store_true",
                   help="also compute the attainable span (slower)")
    i.add_argument("--span-starts", type=int, default=24)
    i.add_argument("--seed", type=int, default=0)
    i.set_defaults(func=cmd_info)

    def target_opts(q):
        q.add_argument("--targets", nargs=9, metavar="X",
                       help="nine numbers: x y z for each of the three targets")
        q.add_argument("--targets-pdb", help="take target points from this PDB")
        q.add_argument("--targets-chain")
        q.add_argument("--targets-resname")
        q.add_argument("--targets-resseq", type=int)
        q.add_argument("--targets-atoms", nargs=3, metavar="ATOM")

    c = sub.add_parser("close", help="run one closure, write the closed PDB")
    c.add_argument("--spec", required=True)
    c.add_argument("--start", choices=["extended", "crystal", "random"],
                   default="extended",
                   help="starting conformation (default: fully extended)")
    c.add_argument("--randomize", type=float, default=180.0,
                   help="torsion randomisation for --start random (degrees)")
    target_opts(c)
    c.add_argument("--displace", type=float, default=0.0,
                   help="rigidly rotate the start by up to this many degrees")
    c.add_argument("--displace-translation", type=float, default=0.0)
    c.add_argument("--out", help="write the closed structure here")
    c.add_argument("--trajectory", help="write a multi-model PDB of the search")
    c.add_argument("--rmsd-tolerance", type=float)
    c.add_argument("--max-iterations", type=int, default=10000)
    c.add_argument("--stall-passes", type=int, default=50,
                   help="give up after this many passes with no improvement")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(func=cmd_close)

    s = sub.add_parser("sample",
                       help="many starts, one target: count distinct solutions")
    s.add_argument("--spec", required=True)
    s.add_argument("--trials", type=int, default=50)
    target_opts(s)
    s.add_argument("--randomize", type=float, default=180.0)
    s.add_argument("--rmsd-cluster", type=float, default=1.0,
                   help="all-atom RMSD below which two closures are the same")
    s.add_argument("--out", help="multi-model PDB of the distinct conformations")
    s.add_argument("--csv", help="per-trial results")
    s.add_argument("--max-models", type=int, default=50)
    s.add_argument("--rmsd-tolerance", type=float)
    s.add_argument("--max-iterations", type=int, default=2000)
    s.add_argument("--stall-passes", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_sample)

    a = sub.add_parser("attach", help="add the two proteins to a control file")
    a.add_argument("--spec", required=True)
    a.add_argument("--fixed-chains", nargs="+", required=True,
                   help="chains of the protein holding the ROOT end of the linker")
    a.add_argument("--mobile-chains", nargs="+", required=True,
                   help="chains of the protein holding the ANCHOR end, which moves")
    a.add_argument("--fixed-pdb", help="default: the PDB the spec came from")
    a.add_argument("--mobile-pdb")
    a.add_argument("--fixed-name", default="")
    a.add_argument("--mobile-name", default="")
    a.add_argument("--out", help="default: overwrite the spec")
    a.set_defaults(func=cmd_attach)

    def move_opts(q):
        q.add_argument("--spec", required=True)
        q.add_argument("--rotation", type=float, default=15.0,
                       help="maximum rigid-body rotation, degrees")
        q.add_argument("--translation", type=float, default=2.0,
                       help="maximum rigid-body translation, angstrom")
        q.add_argument("--pivot", choices=["protein", "warhead"], default="protein",
                       help="rotate about the protein centroid or its warhead")
        q.add_argument("--start", choices=["extended", "crystal"],
                       default="extended")
        q.add_argument("--rmsd-tolerance", type=float)
        q.add_argument("--max-iterations", type=int, default=2000)
        q.add_argument("--stall-passes", type=int, default=50)
        q.add_argument("--seed", type=int, default=0)

    mv = sub.add_parser("move", help="one rigid-body move, then close the linker")
    move_opts(mv)
    mv.add_argument("--out", help="write the whole complex here")
    mv.set_defaults(func=cmd_move)

    sc = sub.add_parser("scan", help="many moves: what fraction can the linker span?")
    move_opts(sc)
    sc.add_argument("--trials", type=int, default=100)
    sc.add_argument("--csv")
    sc.add_argument("--out-dir", help="write the accepted complexes here")
    sc.add_argument("--max-write", type=int, default=10)
    sc.set_defaults(func=cmd_scan)

    t = sub.add_parser("selftest", help="check the mathematics on a spec")
    t.add_argument("--spec", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=cmd_selftest)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())

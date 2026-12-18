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
              with --score, also whether the lower-energy ones clash less
  cgenff      build the mol2 to upload to CGenFF, or check what came back
  score       energy of a ternary complex (Villegas et al. 2023 section 2.3)
  mc          Monte Carlo with simulated annealing on top of that energy
  selftest    check the closure, energy and search mathematics, no PDB needed

Run `protac_ccd.py <subcommand> --help` for the options of each.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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


def _discover_parameters(args):
    """Work out which parameter files to use, so the user need not repeat them.

    Order of preference: what the command line says, then what the spec itself
    recorded when ``attach`` was run, then whatever is sitting in ``params/``
    and ``cgenff/`` next to the program.  Every choice made for the user is
    printed, because a parameter file picked up silently is the kind of thing
    that makes two runs disagree for no visible reason.
    """
    notes = []
    cgenff = getattr(args, "cgenff", None)
    prm = list(getattr(args, "charmm_prm", None) or [])

    recorded = {}
    try:
        with open(args.spec) as fh:
            recorded = json.load(fh).get("parameters", {}) or {}
    except Exception:                                       # noqa: BLE001
        recorded = {}
    base = os.path.dirname(os.path.abspath(args.spec))

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    if not cgenff and recorded.get("cgenff"):
        cand = resolve(recorded["cgenff"])
        if os.path.exists(cand):
            cgenff = cand
            notes.append(f"cgenff           {os.path.relpath(cand)} (from the spec)")
    if not prm and recorded.get("charmm_prm"):
        for p in recorded["charmm_prm"]:
            cand = resolve(p)
            if os.path.exists(cand):
                prm.append(cand)
        if prm:
            notes.append("charmm-prm       "
                         + ", ".join(os.path.basename(p) for p in prm)
                         + " (from the spec)")

    here = os.path.dirname(os.path.abspath(__file__))
    if not cgenff:
        resname = None
        try:
            with open(args.spec) as fh:
                resname = (json.load(fh).get("source", {}) or {}).get("resname")
        except Exception:                                   # noqa: BLE001
            pass
        for folder in (os.path.join(here, "cgenff"), os.path.join(base, "cgenff")):
            if resname and os.path.isdir(folder):
                for ext in (".str", ".STR"):
                    cand = os.path.join(folder, f"{resname}{ext}")
                    if os.path.exists(cand):
                        cgenff = cand
                        notes.append(f"cgenff           {os.path.relpath(cand)} "
                                     f"(found for residue {resname})")
                        break
            if cgenff:
                break
    if not prm:
        import glob as _g
        for folder in (os.path.join(here, "params"), os.path.join(base, "params")):
            if not os.path.isdir(folder):
                continue
            # prefer the current CGenFF file over the back-compatibility one
            found = sorted(_g.glob(os.path.join(folder, "par_all36_cgenff.prm")))
            if not found:
                found = sorted(_g.glob(os.path.join(folder, "par_all36_cgenff*.prm")))
            if found:
                prm = [found[0]]
                notes.append(f"charmm-prm       {os.path.relpath(found[0])} "
                             "(found in params/)")
                break
    return cgenff, prm, notes


def _best_anchor_triangle(coords, frag, min_area):
    """The widest triangle available inside any one rigid fragment.

    Three anchors must be mutually rigid, so they have to come from a single
    rigid fragment, and the wider the triangle they span the more tightly they
    fix the warhead's orientation.  Searching the largest few fragments for the
    maximum-area triple is therefore a better default than a guess: on RN6 it
    finds 14.9 A^2 where a plausible hand pick gave 1.05.

    The choice is still the user's to check, since nothing here knows which end
    of the molecule is the warhead that has to reach the moving protein.
    """
    import itertools
    groups = {}
    for i in range(len(coords)):
        groups.setdefault(frag[i], []).append(i)
    best = (0.0, None, 0)
    for members in sorted(groups.values(), key=len, reverse=True)[:4]:
        if len(members) < 3:
            continue
        # a big fragment makes the exhaustive triple search expensive, so when
        # it is large take the convex-hull-ish extremes by pairwise distance
        pool = members
        if len(members) > 24:
            pts = np.asarray([coords[i] for i in members])
            centre = pts.mean(axis=0)
            order = np.argsort(-np.linalg.norm(pts - centre, axis=1))
            pool = [members[k] for k in order[:24]]
        for tri in itertools.combinations(pool, 3):
            p = np.asarray([coords[i] for i in tri])
            area = 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))
            if area > best[0]:
                best = (area, list(tri), len(members))
    if best[1] is None or best[0] < min_area:
        return None, best[0], best[2]
    return best[1], best[0], best[2]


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
    frag, nf, tree = ls.fragment_tree(n, bonds, free)

    if getattr(args, "auto_anchors", False):
        anchors, tri_area, frag_size = _best_anchor_triangle(
            coords, frag, args.min_triangle_area)
        if anchors is None:
            raise SystemExit(
                "error: no rigid fragment offers three atoms with a triangle "
                f"area of at least {args.min_triangle_area:g} A^2.\n"
                "       Pick anchors by hand with --anchors, or lower "
                "--min-triangle-area.")
        print(f"auto-anchors     {' '.join(names[a] for a in anchors)}  "
              f"({tri_area:.1f} A^2, from a rigid fragment of {frag_size} atoms)")
        print("                 chosen by maximising the triangle area; check "
              "they sit on the warhead you mean")
    else:
        if not args.anchors:
            raise SystemExit("error: give three atoms with --anchors, or use "
                             "--auto-anchors to pick the widest triangle")
        anchors = _resolve_atoms(args.anchors, names, "anchor")
    if len(set(anchors)) != 3:
        raise SystemExit("error: --anchors needs three distinct atoms")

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

def cmd_cgenff(args):
    """Prepare the upload file for CGenFF, or validate what came back.

    CGenFF parameters cannot be generated locally: its charges come from a
    bond-charge increment table that lives in the program and in no distributed
    force field file.  Everything either side of the upload is automated here,
    so the manual part is one drag and drop per molecule, once.
    """
    try:
        import ligand_prep as lp
    except ImportError as exc:
        raise SystemExit(f"error: could not import ligand_prep: {exc}")

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(here, "cgenff")
    os.makedirs(out_dir, exist_ok=True)

    if args.check:
        spec = _load(args.spec) if args.spec else None
        names = list(spec.atom_names) if spec is not None else []
        try:
            info = lp.check_stream_file(args.check, names, args.resname)
        except Exception as exc:                            # noqa: BLE001
            raise SystemExit(f"error: {exc}")
        print(f"{os.path.basename(args.check)}")
        print(f"  residue          {info['resname']}")
        print(f"  CGenFF version   {info['version'] or 'not declared'}")
        print(f"  atoms            {info['atoms']}"
              + (f", spec needs {info['spec_atoms']}" if names else ""))
        print(f"  net charge       {info['net_charge']:+.4f} e")
        print(f"  distinct types   {len(info['types'])}")
        if info["lone_pairs"]:
            print(f"  lone pairs       {', '.join(info['lone_pairs'])} "
                  "(massless halogen sites, handled automatically)")
        for nm, p, c in info["penalties"]:
            flag = ("  EXTENSIVE VALIDATION REQUIRED" if p > 100 else
                    "  validation recommended" if p > 50 or c > 50 else "")
            print(f"  penalties        {nm}: parameter {p:.1f}, charge {c:.1f}{flag}")
        if info["absent"]:
            print(f"  PROBLEM          {len(info['absent'])} spec atom(s) are not "
                  f"in the stream file: {', '.join(info['absent'][:8])}")
            print("                   the stream file must come from the same "
                  "ligand definition the spec was built from")
            return 1
        if names:
            print("  every spec atom is present, so this file is ready to score with")
        dest = os.path.join(out_dir, f"{info['resname']}.str")
        if os.path.abspath(dest) != os.path.abspath(args.check):
            import shutil
            shutil.copy(args.check, dest)
            print(f"  filed as         {os.path.relpath(dest)} "
                  "(so 'score' finds it by residue name)")
        return 0

    resnames = list(args.resname_list or ([args.resname] if args.resname else []))
    if not resnames and args.spec:
        try:
            with open(args.spec) as fh:
                rn = (json.load(fh).get("source", {}) or {}).get("resname")
            if rn:
                resnames = [rn]
        except Exception:                                   # noqa: BLE001
            pass
    if not resnames:
        raise SystemExit(
            "error: name the ligand(s) with --resname or --resname-list, or give "
            "a --spec to take the residue name from")

    cache = os.path.join(here, "data", ".components")
    written = []
    for rn in resnames:
        try:
            comp = lp.fetch_component(rn, cache_dir=cache)
        except lp.LigandPrepError as exc:
            print(f"{rn}: {exc}")
            continue
        path = os.path.join(out_dir, f"{rn.upper()}.mol2")
        stats = lp.write_mol2(path, rn, comp)
        written.append(path)
        print(f"{rn.upper()}: wrote {os.path.relpath(path)}  "
              f"{stats['atoms']} atoms ({stats['heavy']} heavy, "
              f"{stats['hydrogens']} H), {stats['bonds']} bonds, "
              f"{stats['aromatic_atoms']} aromatic atoms")
    if not written:
        return 1
    print()
    for line in lp.upload_instructions(written, os.path.relpath(out_dir)):
        print(line)
    return 0


class _ComplexState:
    """One arrangement of the complex: where the mobile protein is, and the
    linker conformation that holds it there.

    ``R`` and ``t`` carry the pose back to the crystal frame the energy bodies
    were built in, so every score is computed from the original protonated
    coordinates rather than from a pose that has been transformed four thousand
    times in a row.  That keeps rounding out of the trajectory.
    """

    __slots__ = ("mobile", "anchors", "ligand", "R", "t")

    def __init__(self, mobile, anchors, ligand, R, t):
        self.mobile = mobile        # geometric heavy atoms, current pose
        self.anchors = anchors      # (3, 3) anchor positions, current pose
        self.ligand = ligand        # (n_atoms, 3) linker heavy atoms
        self.R = R                  # crystal frame -> current pose
        self.t = t


def _complex_mover(spec, bodies, args, tol):
    """The mover the Monte Carlo drives: perturb, then re-close the linker.

    Returns ``(None, info)`` when the linker cannot span the proposed
    arrangement.  The Monte Carlo rejects such a step outright rather than
    scoring it, which is what the published protocol does.
    """
    anchors0 = spec.coords[spec.anchors]
    mobile0 = bodies["mobile"]

    def mover(state, rng):
        pivot = (state.mobile.coords.mean(axis=0) if args.pivot == "protein"
                 else state.anchors.mean(axis=0))
        R, t, info = pb.random_rigid_move(rng, args.rotation, args.translation,
                                          pivot)
        targets = state.anchors @ R.T + t
        start = (cl.extend_linker(spec)[0] if args.start == "extended"
                 else np.array(state.ligand, copy=True))
        res = cl.ccd_close(spec, start, targets, rmsd_tolerance=tol,
                           max_iterations=args.max_iterations,
                           stall_passes=args.stall_passes)
        info = {"rotation_deg": round(info["rotation_deg"], 3),
                "translation": round(info["translation"], 4),
                "passes": res.iterations,
                "final_rmsd": round(float(res.rmsd), 4),
                "closed": bool(res.converged)}
        if not res.converged:
            return None, info
        R2, t2 = pb.rigid_transform(anchors0, res.coords[spec.anchors])
        moved = mobile0.transformed(R2, t2)
        info["min_protein_distance"] = round(
            pb.min_interbody_distance(bodies["fixed"].coords, moved.coords), 2)
        return _ComplexState(moved, res.coords[spec.anchors], res.coords,
                             R2, t2), info

    return mover


def _complex_scorer(energy, conformers: int = 1, beta: float = 0.5,
                    spec=None, tol=None, args=None, seed: int = 0):
    """The scorer the Monte Carlo drives.

    With ``conformers`` at 1 the state is scored as it stands.  Above 1 the
    linker is re-closed that many times onto the same anchors, from randomised
    torsions so the conformations really differ, and the paper's Boltzmann
    weighted average over them is used instead.  That is section 2.3's own
    prescription, and it costs one closure plus one energy call per conformer
    per step, so the default is 1 and the paper's 100 is opt-in.
    """
    extended = cl.extend_linker(spec)[0] if (conformers > 1 and spec is not None) \
        else None

    def scorer(state):
        if conformers <= 1:
            return float(energy.score(state.ligand, R=state.R, t=state.t).total)
        # Seeded from the state itself, so re-scoring the same arrangement
        # returns the same number and the search stays reproducible.
        rng = np.random.default_rng(
            [seed, int(np.frombuffer(
                hashlib.sha256(np.ascontiguousarray(state.ligand, float)
                               .tobytes()).digest()[:8], dtype=np.uint64)[0]
                % (2 ** 63))])
        frames = [state.ligand]
        for _ in range(conformers - 1):
            start, _ = cl.perturb_torsions(spec, rng, 180.0, coords=extended)
            res = cl.ccd_close(spec, start, state.anchors, rmsd_tolerance=tol,
                               max_iterations=args.max_iterations,
                               stall_passes=args.stall_passes)
            if res.converged:
                frames.append(res.coords)
        mean, _e, _w = energy.boltzmann_average(frames, R=state.R, t=state.t,
                                                beta=beta)
        return float(mean)

    return scorer


def _energy_setup(args, spec, announce: bool = True):
    """Build the energy for a spec, turning setup failures into messages.

    Shared by ``score``, ``scan --score`` and ``mc`` so all three resolve the
    parameter files the same way and report the same approximations.
    """
    try:
        import scoring as sg
    except ImportError as exc:
        raise SystemExit(f"error: could not import the scoring module: {exc}")

    cgenff, prm, how = _discover_parameters(args)
    if announce and how:
        for line in how:
            print(line)
    try:
        setup = sg.build_energy(
            spec, args.spec, cgenff=cgenff,
            charmm_rtf=getattr(args, "charmm_rtf", []), charmm_prm=prm,
            fixed_psf=getattr(args, "fixed_psf", None),
            fixed_pdb=getattr(args, "fixed_pdb", None),
            mobile_psf=getattr(args, "mobile_psf", None),
            mobile_pdb=getattr(args, "mobile_pdb", None),
            cutoff=args.cutoff, pair_cap=args.pair_cap,
            ligand_cap=args.ligand_cap)
    except (sg.ScoringSetupError, OSError) as exc:
        raise SystemExit(f"error: {exc}")
    except Exception as exc:                                # noqa: BLE001
        # charmm_params raises MissingParameters, a KeyError, when an atom or a
        # type has no entry.  That is a user-facing problem with the files
        # supplied, not a bug, so it gets a message rather than a traceback.
        name = type(exc).__name__
        if name in ("MissingParameters", "PreparationError"):
            raise SystemExit(f"error: {str(exc).strip(chr(39))}")
        raise
    if announce:
        print(setup.describe())
    return setup


def cmd_score(args):
    """Energy of one ternary complex, every term of the paper reported apart."""
    import time

    spec = _load(args.spec)
    setup = _energy_setup(args, spec)
    e = setup.energy

    if args.ligand_pdb:
        coords, names, _el, _ix = cl.read_residue_coords(
            args.ligand_pdb, "L", None, None, None, False)
        if len(coords) != len(spec.coords):
            raise SystemExit(
                f"error: {args.ligand_pdb} has {len(coords)} atoms, the spec has "
                f"{len(spec.coords)}")
        lig = coords
        where = args.ligand_pdb
    else:
        lig = np.array(spec.coords, copy=True)
        where = "the spec's own coordinates"

    print(f"\nconformation      {where}")
    t0 = time.perf_counter()
    terms = e.score(lig)
    dt = time.perf_counter() - t0
    print(f"{'':18s}{'vdW':>14s}{'electrostatic':>16s}")
    print(f"protein-protein   {terms.vdw_protein_protein:14.3f}"
          f"{terms.elec_protein_protein:16.3f}")
    print(f"protein-ligand    {terms.vdw_protein_ligand:14.3f}"
          f"{terms.elec_protein_ligand:16.3f}")
    print(f"ligand internal   {terms.vdw_ligand_internal:14.3f}"
          f"{terms.elec_ligand_internal:16.3f}")
    print(f"ligand dihedral   {terms.dihedral:14.3f}")
    print(f"PROTAC conformational   {terms.ligand_conformational_raw:10.3f} raw "
          f"-> {terms.ligand_conformational:.3f} after the "
          f"{args.ligand_cap:g} kcal/mol cap")
    print(f"intermolecular    {terms.intermolecular:14.3f} kcal/mol")
    print(f"TOTAL             {terms.total:14.3f} kcal/mol")
    print(f"pairs inside the cutoff {terms.n_pairs}, terms hitting the cap "
          f"{terms.n_capped}")
    print(f"one energy call   {dt*1000:.2f} ms")

    if args.engine in ("openmm", "both"):
        try:
            import energy_openmm as eo
            omm = eo.OpenMMEnergy(e.fixed, e.mobile, e.ligand,
                                  cutoff=args.cutoff, pair_cap=args.pair_cap,
                                  ligand_cap=args.ligand_cap)
            t0 = time.perf_counter()
            b = omm.terms(lig)
            dto = time.perf_counter() - t0
            rel = abs(terms.total - b["total"]) / max(1.0, abs(terms.total))
            print(f"\nOpenMM engine")
            print(f"  intermolecular  {b['intermolecular']:14.3f} kcal/mol")
            print(f"  PROTAC conf     {b['ligand_conformational']:14.3f} kcal/mol")
            print(f"  TOTAL           {b['total']:14.3f} kcal/mol")
            print(f"  disagreement with numpy: {rel:.2e} relative")
            print(f"  one energy call {dto*1000:.2f} ms "
                  f"({dto/max(dt,1e-9):.0f}x the numpy cost)")
        except Exception as exc:                            # noqa: BLE001
            print(f"\nOpenMM engine unavailable: {exc}")

    if args.conformers:
        frames = sg.read_conformers(args.conformers, len(spec.coords))
        t0 = time.perf_counter()
        avg, energies, w = e.boltzmann_average(frames, beta=args.beta)
        dte = time.perf_counter() - t0
        print(f"\nensemble of {len(frames)} conformers from "
              f"{os.path.basename(args.conformers)}")
        print(f"  lowest            {energies.min():14.3f} kcal/mol")
        print(f"  plain mean        {energies.mean():14.3f} kcal/mol")
        print(f"  Boltzmann average {avg:14.3f} kcal/mol  (beta {args.beta:g})")
        print(f"  effective conformers carrying the weight "
              f"{1.0/float(np.sum(w**2)):.1f} of {len(frames)}")
        print(f"  {dte*1000:.0f} ms for the ensemble "
              f"({dte/len(frames)*1000:.2f} ms per conformer)")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            d = terms.as_dict()
            wr.writerow(sorted(d))
            wr.writerow([d[k] for k in sorted(d)])
        print(f"\nwrote {args.csv}")
    return 0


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

    # ---- the scoring layer, on a system built here so no PDB is needed ----
    try:
        import energy as en
    except ImportError:
        en = None
    if en is not None:
        srng = np.random.default_rng(args.seed + 1)
        F = en.Body(srng.uniform(-5, 2, (60, 3)), srng.normal(0, 0.3, 60),
                    srng.uniform(0.02, 0.2, 60), srng.uniform(1.4, 2.1, 60), "F")
        Mb = en.Body(srng.uniform(0, 6, (45, 3)), srng.normal(0, 0.3, 45),
                     srng.uniform(0.02, 0.2, 45), srng.uniform(1.4, 2.1, 45), "M")
        nl = 12
        cL = np.cumsum(srng.normal(0, 1.2, (nl, 3)), axis=0)
        lbonds = [(i, i + 1) for i in range(nl - 1)]
        Lg = en.LigandBody(
            cL, srng.normal(0, 0.2, nl), srng.uniform(0.02, 0.2, nl),
            srng.uniform(1.4, 2.0, nl), "L", bonds=lbonds,
            dihedral_terms=[(a, b, c, d, 0.3, 2, 180.0)
                            for a, b, c, d in en.proper_dihedrals(lbonds, nl)])
        ee = en.PaperEnergy(F, Mb, Lg)

        # the Lennard-Jones minimum is a value known exactly in advance
        A1 = en.Body(np.zeros((1, 3)), np.zeros(1), np.array([0.1]),
                     np.array([1.0]), "a")
        B1 = en.Body(np.array([[2.0, 0.0, 0.0]]), np.zeros(1), np.array([0.1]),
                     np.array([1.0]), "b")
        e1 = en.PaperEnergy(A1, B1, en.LigandBody(
            np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0), "n"))
        v1, _, _, _ = e1.protein_protein()
        check("Lennard-Jones minimum is -epsilon at Rmin", abs(v1 + 0.1) < 1e-12,
              f"({v1:+.12f} against -0.100000000000)")

        # epsilon = r makes the Coulomb term fall as 1/r^2
        def coul(r):
            a = en.Body(np.zeros((1, 3)), np.array([1.0]), np.zeros(1),
                        np.zeros(1), "a")
            b = en.Body(np.array([[r, 0.0, 0.0]]), np.array([1.0]), np.zeros(1),
                        np.zeros(1), "b")
            return en.PaperEnergy(a, b, en.LigandBody(
                np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0), "n")
            ).protein_protein()[1]
        ratio = coul(2.0) / coul(4.0)
        check("distance dependent dielectric gives a 1/r^2 Coulomb term",
              abs(ratio - 4.0) < 1e-9, f"(doubling r divides the term by {ratio:.6f})")

        same = (ee.score(cL).total, ee.score(cL).total)
        check("the same complex scores identically twice",
              same[0] == same[1], f"({same[0]:.12f})")

        try:
            import energy_openmm as eo
            omm = eo.OpenMMEnergy(F, Mb, Lg)
            a = ee.score(cL).total
            b = omm.terms(cL)["total"]
            rel = abs(a - b) / max(1.0, abs(a))
            check("the numpy and OpenMM engines agree", rel < 1e-6,
                  f"({a:.6f} against {b:.6f}, {rel:.1e} relative)")
        except Exception as exc:                            # noqa: BLE001
            print(f"  [skip] OpenMM engine not available ({str(exc)[:60]})")

    # ---- the Monte Carlo, on an analytic landscape ------------------------
    # No PDB, no force field, no linker: if these fail the search is wrong.
    try:
        import monte_carlo as mcm
    except ImportError as exc:
        print(f"  [skip] Monte Carlo module not available ({str(exc)[:60]})")
    else:
        sch = mcm.Schedule()
        check("cooling schedule is the paper's 4000 / 3000 / 1000",
              sch.steps == 4000 and sch.t_start == 3000.0 and sch.tau == 1000.0)
        check("temperature falls by a factor of e per time constant",
              abs(sch.temperature(1000) - 3000.0 / math.e) < 1e-9,
              f"({sch.temperature(1000):.3f})")
        check("a downhill move is always accepted",
              all(mcm.accept(-1.0, 1.0, u) for u in (0.0, 0.5, 1 - 1e-12)))

        delta, temp, draws = 4.0, 2.0, 40000
        r2 = np.random.default_rng(12345)
        rate = sum(mcm.accept(delta, temp, float(r2.random()))
                   for _ in range(draws)) / draws
        want = math.exp(-delta / temp)
        check("uphill acceptance follows exp(-dE/T)", abs(rate - want) < 0.01,
              f"({rate:.4f} vs {want:.4f})")

        centre = np.array([3.0, -2.0])
        res = mcm.anneal(
            np.array([20.0, 20.0]),
            lambda x: float(np.sum((np.asarray(x) - centre) ** 2)),
            lambda x, g: (np.asarray(x) + g.normal(scale=0.5, size=2), {}),
            schedule=mcm.Schedule(steps=3000, t_start=50.0, tau=500.0),
            rng=np.random.default_rng(0))
        check("the search finds the minimum of a known landscape",
              res.best_energy < 1.0,
              f"(reached {res.best_energy:.4f} from {res.start_energy:.1f})")
        check("the best energy never rises along a run",
              all(b <= a for a, b in zip([r.best for r in res.trace],
                                         [r.best for r in res.trace][1:])))

        nulls = mcm.anneal(5.0, float, lambda _x, _g: (None, {}),
                           schedule=mcm.Schedule(steps=25),
                           rng=np.random.default_rng(0))
        check("a move that cannot close is rejected, not scored",
              nulls.accepted == 0 and nulls.closure_failures == 25
              and nulls.best_energy == 5.0)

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
    # Record the parameter files alongside the proteins, so that a later
    # `score --spec <this>` needs no further arguments.  Paths are stored
    # relative to the spec, which keeps the package movable.
    base = os.path.dirname(os.path.abspath(out))
    if args.cgenff or args.charmm_prm:
        block = dict(d.get("parameters", {}) or {})
        if args.cgenff:
            block["cgenff"] = os.path.relpath(
                os.path.abspath(args.cgenff), base).replace("\\", "/")
        if args.charmm_prm:
            block["charmm_prm"] = [
                os.path.relpath(os.path.abspath(p), base).replace("\\", "/")
                for p in args.charmm_prm]
        block["_comment"] = ("parameter files for 'score'; override them on the "
                             "command line at any time")
        d["parameters"] = block
    with open(out, "w") as fh:
        json.dump(d, fh, indent=2)
    print(f"wrote {out}")
    if d.get("parameters"):
        print("  parameters recorded, so 'score --spec "
              f"{os.path.basename(out)}' needs nothing further")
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

    # --score turns this into the sanity check Dr. Villegas asked for on
    # 17 December 2026: random moves with no accepting or rejecting, scored, to
    # see whether the arrangements that come out lower in energy are the ones
    # with less clashing.  Nothing here feeds the energy back into the search.
    energy = None
    anchors0 = spec.coords[spec.anchors]
    if getattr(args, "score", False):
        energy = _energy_setup(args, spec).energy
        print()

    for k in range(args.trials):
        row, res, placed, _t = _one_move(spec, bodies, rng, args, tol)
        row["trial"] = k
        if energy is not None and row["accepted"]:
            R2, t2 = pb.rigid_transform(anchors0, res.coords[spec.anchors])
            terms = energy.score(res.coords, R=R2, t=t2)
            clash = energy.clashes(res.coords, R=R2, t=t2,
                                   threshold=args.clash_threshold)
            row["energy"] = round(terms.total, 3)
            row["intermolecular"] = round(terms.intermolecular, 3)
            row["protac_conformational"] = round(terms.ligand_conformational, 3)
            row["clashes"] = clash["total"]
            row["clashes_protein_protein"] = clash["protein_protein"]
            row["closest_any"] = (round(clash["closest_any"], 3)
                                  if np.isfinite(clash["closest_any"]) else "")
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

    scored = [r for r in acc if "energy" in r]
    if scored:
        e = np.array([r["energy"] for r in scored], float)
        c = np.array([r["clashes"] for r in scored], float)
        print()
        print(f"scored           {len(scored)} arrangements, "
              f"{args.clash_threshold:g} A clash threshold")
        print(f"energy           min {e.min():.1f}, median {np.median(e):.1f}, "
              f"max {e.max():.1f} kcal/mol")
        print(f"clashing pairs   min {int(c.min())}, median {int(np.median(c))}, "
              f"max {int(c.max())}")
        if len(scored) >= 3 and e.std() > 0 and c.std() > 0:
            r_p = float(np.corrcoef(e, c)[0, 1])
            order_e = np.argsort(np.argsort(e))
            order_c = np.argsort(np.argsort(c))
            r_s = float(np.corrcoef(order_e, order_c)[0, 1])
            print(f"correlation      Pearson {r_p:+.3f}, Spearman {r_s:+.3f} "
                  f"between energy and clashing pairs")
            lo = e <= np.percentile(e, 25)
            hi = e >= np.percentile(e, 75)
            print(f"lowest quarter   median {int(np.median(c[lo]))} clashing pairs")
            print(f"highest quarter  median {int(np.median(c[hi]))} clashing pairs")
            print("a positive correlation is the expected result: the "
                  "arrangements that score lower are the ones that clash less")
        else:
            print("too few scored arrangements, or no spread, to correlate")

    if args.csv:
        keys = ["trial", "rotation_deg", "translation", "accepted", "stopped",
                "passes", "final_rmsd", "pose_deviation", "min_protein_distance"]
        if scored:
            keys += ["energy", "intermolecular", "protac_conformational",
                     "clashes", "clashes_protein_protein", "closest_any"]
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"wrote            {args.csv}")
    if args.out_dir:
        print(f"wrote            {kept} accepted complexes in {args.out_dir}")
    return 0


def cmd_mc(args):
    """Monte Carlo with simulated annealing on top of the energy function."""
    import time
    try:
        import monte_carlo as mc
    except ImportError as exc:
        raise SystemExit(f"error: could not import the Monte Carlo module: {exc}")

    spec = _load(args.spec)
    bodies = _load_bodies(spec, args.spec)
    tol = args.rmsd_tolerance or spec.rmsd_tolerance
    setup = _energy_setup(args, spec)
    energy = setup.energy

    schedule = mc.Schedule(steps=args.steps, t_start=args.t_start, tau=args.tau)
    mover = _complex_mover(spec, bodies, args, tol)
    scorer = _complex_scorer(energy, conformers=args.conformers, beta=args.beta,
                             spec=spec, tol=tol, args=args, seed=args.seed)

    anchors0 = spec.coords[spec.anchors]
    start = _ComplexState(bodies["mobile"], anchors0,
                          np.array(spec.coords, copy=True), None, None)
    crystal_energy = float(energy.score(start.ligand).total)
    # Measured now, before any displacement moves ``start`` out from under it.
    crystal_clash = energy.clashes(start.ligand,
                                   threshold=args.clash_threshold)

    # Starting at the crystal pose asks the search to improve on the answer,
    # which it cannot.  Displacing first asks the question that matters: from a
    # bad arrangement, does the Monte Carlo bring the energy back down?
    displaced_from = None
    if args.displace > 0.0 or args.displace_translation > 0.0:
        class _D:                      # the mover reads these four attributes
            rotation = args.displace
            translation = args.displace_translation
            pivot = args.pivot
            start = args.start
            max_iterations = args.max_iterations
            stall_passes = args.stall_passes
        kick = _complex_mover(spec, bodies, _D, tol)
        kick_rng = np.random.default_rng([args.seed, 0xD15])
        for _attempt in range(200):
            moved, _info = kick(start, kick_rng)
            if moved is not None:
                start = moved
                break
        else:
            raise SystemExit(
                "error: could not find a displaced starting arrangement the "
                "linker can span; try a smaller --displace")
        displaced_from = float(energy.score(start.ligand, R=start.R,
                                            t=start.t).total)

    print()
    print(f"search           {schedule.describe()}")
    print(f"runs             {args.runs} independent, seed {args.seed}")
    print(f"move             up to {args.rotation:g} deg and "
          f"{args.translation:g} A about the "
          f"{'protein centroid' if args.pivot == 'protein' else 'warhead'}")
    print(f"scoring          " + (
        "one closure per step" if args.conformers <= 1 else
        f"Boltzmann average over {args.conformers} conformers per step, "
        f"beta {args.beta:g}"))
    print(f"acceptance       Metropolis, a step whose linker will not close is "
          f"rejected outright")

    t0 = time.perf_counter()
    results = mc.anneal_many(start, scorer, mover, runs=args.runs,
                             schedule=schedule, seed=args.seed)
    dt = time.perf_counter() - t0
    s = mc.summarise(results)
    best = mc.best_of(results)

    print()
    if displaced_from is None:
        print(f"start            {s['start']:.3f} kcal/mol  (the crystal pose)")
    else:
        print(f"crystal pose     {crystal_energy:.3f} kcal/mol  (for reference, "
              f"not where the search began)")
        print(f"start            {s['start']:.3f} kcal/mol  after a "
              f"{args.displace:g} deg / {args.displace_translation:g} A "
              f"displacement")
    print(f"best overall     {s['best']:.3f} kcal/mol  (run {best.trace[0].run})")
    print(f"best per run     median {s['best_median']:.3f}, "
          f"worst {s['best_worst']:.3f} kcal/mol")
    print(f"final per run    median {s['final_median']:.3f} kcal/mol")
    print(f"improvement      {s['start'] - s['best']:+.3f} kcal/mol from the start")
    print(f"acceptance       median {s['acceptance_median']:.1%} of proposed steps")
    print(f"not closable     median {int(s['closure_failure_median'])} of "
          f"{int(s['steps'])} steps per run")
    print(f"time             {dt:.1f} s for "
          f"{int(s['runs'] * s['steps'])} steps "
          f"({dt / max(1.0, s['runs'] * s['steps']) * 1000:.1f} ms per step)")

    terms = energy.score(best.best_state.ligand, R=best.best_state.R,
                         t=best.best_state.t)
    clash = energy.clashes(best.best_state.ligand, R=best.best_state.R,
                           t=best.best_state.t, threshold=args.clash_threshold)
    start_clash = energy.clashes(start.ligand, R=start.R, t=start.t,
                                 threshold=args.clash_threshold)
    print()
    print(f"best structure   intermolecular {terms.intermolecular:.3f}, "
          f"PROTAC conformational {terms.ligand_conformational:.3f}")
    print(f"clashing pairs   {clash['total']} at {args.clash_threshold:g} A, "
          f"from {start_clash['total']} at the start and "
          f"{crystal_clash['total']} in the crystal pose")

    if args.out:
        _write_complex(args.out, spec, best.best_state.ligand, bodies["fixed"],
                       best.best_state.mobile,
                       [spec.name,
                        f"layer four: simulated annealing, {args.runs} runs of "
                        f"{args.steps} steps",
                        f"energy {terms.total:.3f} kcal/mol "
                        f"(Villegas et al. 2023 section 2.3)",
                        (f"start {s['start']:.3f} kcal/mol at the crystal pose"
                         if displaced_from is None else
                         f"start {s['start']:.3f} kcal/mol after a "
                         f"{args.displace:g} deg / {args.displace_translation:g} A "
                         f"displacement; crystal pose {crystal_energy:.3f}"),
                        f"chains of {bodies['fixed'].name} = fixed protein; "
                        f"chain L = linker; "
                        f"chains of {bodies['mobile'].name} = moved protein"])
        print(f"wrote            {args.out}")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run", "step", "temperature", "current", "proposed",
                        "best", "accepted", "outcome", "rotation_deg",
                        "translation", "passes", "final_rmsd"])
            for res in results:
                for r in res.trace:
                    w.writerow([r.run, r.step, round(r.temperature, 4),
                                round(r.current, 4),
                                "" if r.proposed is None else round(r.proposed, 4),
                                round(r.best, 4), int(r.accepted), r.outcome,
                                r.info.get("rotation_deg", ""),
                                r.info.get("translation", ""),
                                r.info.get("passes", ""),
                                r.info.get("final_rmsd", "")])
        print(f"wrote            {args.csv}")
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
    m.add_argument("--anchors", nargs=3, metavar="ATOM",
                   help="three atom NAMES from the PDB (your choice)")
    m.add_argument("--auto-anchors", action="store_true",
                   help="pick the widest triangle inside a rigid fragment "
                        "instead; prints what it chose, for you to check")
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
    a.add_argument("--cgenff", metavar="FILE.str",
                   help="record the PROTAC's CGenFF stream file in the spec, so "
                        "'score' needs no parameter arguments")
    a.add_argument("--charmm-prm", nargs="*", default=[], metavar="FILE.prm",
                   help="record the CHARMM parameter files in the spec")
    a.set_defaults(func=cmd_attach)

    def energy_opts(q):
        """Parameter and energy options shared by score, scan and mc."""
        q.add_argument("--cgenff", metavar="FILE.str",
                       help="CGenFF stream file for the PROTAC.  Optional: the "
                            "spec's own 'parameters' block is used if it has "
                            "one, then cgenff/<resname>.str beside the program")
        q.add_argument("--charmm-rtf", nargs="*", default=[], metavar="FILE.rtf",
                       help="CHARMM topology files, e.g. top_all22_prot.rtf")
        q.add_argument("--charmm-prm", nargs="*", default=[], metavar="FILE.prm",
                       help="CHARMM parameter files, e.g. par_all22_prot.prm "
                            "and par_all36_cgenff.prm.  Without these, OpenMM's "
                            "charmm36.xml stands in and the run says so")
        q.add_argument("--fixed-psf", help="CHARMM PSF for the fixed protein")
        q.add_argument("--mobile-psf", help="CHARMM PSF for the mobile protein")
        q.add_argument("--fixed-pdb", help="coordinates matching --fixed-psf")
        q.add_argument("--mobile-pdb", help="coordinates matching --mobile-psf")
        q.add_argument("--cutoff", type=float, default=8.0,
                       help="nonbonded cutoff in Angstrom (paper: 8)")
        q.add_argument("--pair-cap", type=float, default=1000.0,
                       help="cap per pairwise term in kcal/mol (paper: 1000)")
        q.add_argument("--ligand-cap", type=float, default=30.0,
                       help="cap on the PROTAC conformational energy (paper: 30)")
        q.add_argument("--clash-threshold", type=float, default=2.5,
                       help="distance below which an atom pair counts as "
                            "clashing, for the diagnostic only")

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
    sc.add_argument("--score", action="store_true",
                    help="score every arrangement and report whether the ones "
                         "lower in energy are the ones that clash less.  No "
                         "accepting or rejecting: this is the sanity check "
                         "before the Monte Carlo, not a search")
    energy_opts(sc)
    sc.set_defaults(func=cmd_scan)

    mcp = sub.add_parser(
        "mc", help="Monte Carlo with simulated annealing on top of the energy")
    move_opts(mcp)
    energy_opts(mcp)
    mcp.add_argument("--steps", type=int, default=4000,
                     help="steps per run (paper section 2.3: 4000)")
    mcp.add_argument("--runs", type=int, default=10,
                     help="independent runs to aggregate (paper: 10)")
    mcp.add_argument("--t-start", type=float, default=3000.0,
                     help="starting temperature (paper: 3000)")
    mcp.add_argument("--tau", type=float, default=1000.0,
                     help="cooling time constant (paper: 1000)")
    mcp.add_argument("--conformers", type=int, default=1,
                     help="linker conformers per step.  1 scores the closure as "
                          "it stands; above 1 uses the paper's Boltzmann "
                          "weighted average, at one closure and one energy call "
                          "per conformer per step (paper: 100)")
    mcp.add_argument("--beta", type=float, default=0.5,
                     help="conjugate parameter for the ensemble average "
                          "(paper section 2.3: 0.5)")
    mcp.add_argument("--displace", type=float, default=0.0, metavar="DEG",
                     help="displace the mobile protein by up to this many "
                          "degrees before the search starts, so the run has "
                          "something to recover from rather than beginning at "
                          "the answer")
    mcp.add_argument("--displace-translation", type=float, default=0.0,
                     metavar="ANG",
                     help="translation component of that initial displacement")
    mcp.add_argument("--out", help="write the lowest energy complex here")
    mcp.add_argument("--csv", help="write the full step by step trace here")
    # move_opts carries layer two's exploratory defaults.  The paper's Monte
    # Carlo uses smaller steps, so override them here rather than in move_opts,
    # which 'move' and 'scan' also use.
    mcp.set_defaults(func=cmd_mc, rotation=10.0, translation=0.5,
                     start="crystal")

    cg = sub.add_parser("cgenff",
                        help="build the CGenFF upload file, or check what came back")
    cg.add_argument("--resname", help="PDB ligand code, e.g. 759")
    cg.add_argument("--resname-list", nargs="*", metavar="CODE",
                    help="several ligand codes at once")
    cg.add_argument("--spec", help="take the residue name, and the atom list to "
                                   "validate against, from this spec")
    cg.add_argument("--check", metavar="FILE.str",
                    help="validate a returned stream file and file it under the "
                         "residue name")
    cg.add_argument("--out-dir", help="default: cgenff/ beside the program")
    cg.set_defaults(func=cmd_cgenff)

    sr = sub.add_parser("score",
                        help="energy of a ternary complex (Villegas et al. 2023)")
    sr.add_argument("--spec", required=True,
                    help="control file with a 'proteins' block (see attach)")
    energy_opts(sr)
    sr.add_argument("--ligand-pdb",
                    help="conformation to score; default is the spec's own")
    sr.add_argument("--conformers", metavar="FILE.pdb",
                    help="multi-MODEL PDB from 'sample': score the ensemble and "
                         "report the Boltzmann weighted average")
    sr.add_argument("--beta", type=float, default=0.5,
                    help="conjugate parameter for the ensemble average "
                         "(paper section 2.3: 0.5)")
    sr.add_argument("--engine", choices=("numpy", "openmm", "both"),
                    default="numpy",
                    help="which implementation to use; 'both' also reports "
                         "their disagreement and relative speed")
    sr.add_argument("--csv", help="write the per-term breakdown here")
    sr.set_defaults(func=cmd_score)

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

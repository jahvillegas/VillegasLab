"""
ccd_linker -- cyclic coordinate descent on linker coordinates.

Layer one of a PROTAC ternary-complex modelling pipeline: closed-form CCD that
rotates a user-supplied list of rotatable bonds so that a user-supplied set of
anchor atoms returns to fixed target points.  No proteins, no energy function,
no force field.  numpy for geometry, Biopython for structure I/O.

Nothing in this module is specific to any molecule.  Atom coordinates,
connectivity, rotatable bonds and anchor atoms all arrive through MoleculeSpec,
which is built from a JSON specification file (see spec_schema() for the
format).  Adding a new molecule means writing a new spec file, not editing
source.

Rotation step
-------------
Canutescu & Dunbrack, Protein Sci 12:963-972 (2003), derived directly:

Rotating about an axis through O with unit direction t, an anchor M_i with
target F_i has

    O_i = O + ((M_i - O) . t) t          foot of perpendicular from M_i
    R_i = |M_i - O_i|                    perpendicular (lever-arm) distance
    r_i = (M_i - O_i) / R_i              unit vector in the rotation plane
    s_i = t x r_i                        its in-plane normal
    p_i = (F_i - O_i) - ((F_i - O_i) . t) t    target, projected into the plane

    M_i(a) = O_i + R_i cos(a) r_i + R_i sin(a) s_i

The axial component of F_i - M_i is invariant under the rotation, so

    S(a) = sum_i |F_i - M_i(a)|^2
         = const - 2 sum_i R_i [ (p_i . r_i) cos(a) + (p_i . s_i) sin(a) ]

Minimising S means maximising b cos(a) + c sin(a) with

    b = sum_i R_i (p_i . r_i)
    c = sum_i R_i (p_i . s_i)

    a* = atan2(c, b)

The R_i factor is a genuine part of the least-squares optimum: each anchor
enters the objective weighted by its own lever arm, so anchors far from the
axis dominate the choice of angle.  Dropping it solves a different problem.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "MoleculeSpec",
    "CCDResult",
    "optimal_rotation_angle",
    "rotate_subset",
    "anchor_rmsd",
    "ccd_close",
    "random_rigid_displacement",
    "perturb_torsions",
    "load_spec",
    "spec_schema",
    "write_pdb",
    "write_multimodel_pdb",
    "kabsch_rmsd",
    "fixed_atoms",
    "torsion_chain",
    "anchors_are_rigid",
    "reach_upper_bound",
    "max_reach",
    "dihedral",
    "extend_linker",
    "conformer_rmsd",
    "cluster_conformers",
]

# --------------------------------------------------------------------------
# geometry primitives
# --------------------------------------------------------------------------

_EPS = 1e-12


def anchor_rmsd(anchors: np.ndarray, targets: np.ndarray) -> float:
    """RMSD between anchor positions and their target points (Angstrom)."""
    d = np.asarray(anchors, float) - np.asarray(targets, float)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def optimal_rotation_angle(
    moving: np.ndarray,
    targets: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
) -> Tuple[float, float]:
    """Closed-form angle minimising sum |target - rotated moving|^2.

    Parameters
    ----------
    moving   (n, 3) current positions of the anchor atoms that this rotation moves
    targets  (n, 3) their fixed target points
    origin   (3,)   any point on the rotation axis
    axis     (3,)   axis direction (need not be normalised)

    Returns
    -------
    (angle, amplitude)
        angle in radians, right-handed about ``axis``; amplitude is
        sqrt(b^2 + c^2), the reduction in sum-of-squares achievable
        (0 when every anchor lies on the axis, in which case angle is 0).
    """
    moving = np.atleast_2d(np.asarray(moving, float))
    targets = np.atleast_2d(np.asarray(targets, float))
    if moving.shape != targets.shape:
        raise ValueError("moving and targets must have the same shape")
    origin = np.asarray(origin, float)
    axis = np.asarray(axis, float)
    norm = np.linalg.norm(axis)
    if norm < _EPS:
        raise ValueError("rotation axis has zero length")
    t = axis / norm

    b = 0.0
    c = 0.0
    for m, f in zip(moving, targets):
        # foot of the perpendicular from the anchor onto the axis
        foot = origin + np.dot(m - origin, t) * t
        rvec = m - foot
        R = float(np.linalg.norm(rvec))
        if R < _EPS:                      # anchor sits on the axis: unmoved
            continue
        r_hat = rvec / R
        s_hat = np.cross(t, r_hat)
        fv = f - foot
        p = fv - np.dot(fv, t) * t        # target projected into the rotation plane
        b += R * float(np.dot(p, r_hat))
        c += R * float(np.dot(p, s_hat))

    amplitude = math.hypot(b, c)
    if amplitude < _EPS:
        return 0.0, 0.0
    return math.atan2(c, b), amplitude


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Right-handed rotation matrix about ``axis`` (Rodrigues)."""
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < _EPS:
        raise ValueError("rotation axis has zero length")
    k = axis / n
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def rotate_subset(
    coords: np.ndarray,
    indices: Sequence[int],
    origin: np.ndarray,
    axis: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Rotate ``coords[indices]`` about the axis; return a new array."""
    out = np.array(coords, float, copy=True)
    if len(indices) == 0 or abs(angle) < _EPS:
        return out
    R = rotation_matrix(axis, angle)
    idx = np.asarray(indices, int)
    origin = np.asarray(origin, float)
    out[idx] = (out[idx] - origin) @ R.T + origin
    return out


# --------------------------------------------------------------------------
# molecule specification
# --------------------------------------------------------------------------


def spec_schema() -> str:
    """Human-readable description of the JSON spec format."""
    return """
JSON specification (every field is molecule-specific user input):

{
  "name":            "free text label",
  "source":          {"pdb": "path/to/file.pdb",      # optional: coordinates
                      "chain": "D",                   #   from a PDB file
                      "resname": "759",
                      "resseq": 301,
                      "altloc": "A",                  # optional, default: first
                      "include_hydrogens": false},
  "coords":          [[x, y, z], ...],                # alternative to "source"
  "atom_names":      ["C1", "N2", ...],               # optional labels
  "bonds":           [[i, j], ...],                   # connectivity, 0-based
                                                      # indices into the atom list
  "rotatable_bonds": [[i, j], ...],                   # subset of "bonds",
                                                      # applied in this order
  "anchors":         [a1, a2, a3],                    # atom indices (any number,
                                                      # three in the standard use)
  "moving_sets":     {"i-j": [k, ...]},               # optional explicit override
  "rmsd_tolerance":  0.5,                             # Angstrom
  "max_iterations":  10000                            # passes over rotatable_bonds
}

Atom indices refer to the order in which atoms are read: for "source", the
order of the ATOM/HETATM records of the selected residue after filtering;
for "coords", the order given.  Rotatable bonds are named "i-j" in
"moving_sets" with the same orientation as in "rotatable_bonds".
"""


@dataclass
class MoleculeSpec:
    """Everything the closure needs to know about one molecule."""

    coords: np.ndarray
    bonds: List[Tuple[int, int]]
    rotatable_bonds: List[Tuple[int, int]]
    anchors: List[int]
    atom_names: List[str] = field(default_factory=list)
    name: str = "molecule"
    rmsd_tolerance: float = 0.5
    max_iterations: int = 10000
    moving_sets: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, float)
        if self.coords.ndim != 2 or self.coords.shape[1] != 3:
            raise ValueError("coords must be (n_atoms, 3)")
        n = len(self.coords)
        self.bonds = [tuple(int(x) for x in b) for b in self.bonds]
        self.rotatable_bonds = [tuple(int(x) for x in b) for b in self.rotatable_bonds]
        self.anchors = [int(a) for a in self.anchors]
        for i, j in self.bonds:
            if not (0 <= i < n and 0 <= j < n) or i == j:
                raise ValueError(f"bond ({i}, {j}) out of range for {n} atoms")
        bondset = {frozenset(b) for b in self.bonds}
        for b in self.rotatable_bonds:
            if frozenset(b) not in bondset:
                raise ValueError(f"rotatable bond {b} is not in the connectivity list")
        for a in self.anchors:
            if not 0 <= a < n:
                raise ValueError(f"anchor index {a} out of range for {n} atoms")
        if len(set(self.anchors)) != len(self.anchors):
            raise ValueError("anchor atoms must be distinct")
        if not self.atom_names:
            self.atom_names = [f"A{i}" for i in range(n)]
        supplied = {tuple(int(x) for x in k): np.asarray(v, int)
                    for k, v in self.moving_sets.items()}
        self.moving_sets = {}
        for bond in self.rotatable_bonds:
            if bond in supplied:
                self.moving_sets[bond] = supplied[bond]
            else:
                self.moving_sets[bond] = self._distal_atoms(*bond)

    # -- connectivity -------------------------------------------------------

    def adjacency(self) -> Dict[int, List[int]]:
        adj: Dict[int, List[int]] = {i: [] for i in range(len(self.coords))}
        for i, j in self.bonds:
            adj[i].append(j)
            adj[j].append(i)
        return adj

    def _distal_atoms(self, i: int, j: int) -> np.ndarray:
        """Atoms on the j side of bond i-j (these move when the bond rotates)."""
        adj = self.adjacency()
        # Breadth-first from j without ever traversing the bond j-i itself.
        # If i is still reached, there is a second path: the bond is in a ring.
        seen = {j}
        stack = [j]
        comp = [j]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if u == j and v == i:
                    continue
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
                    comp.append(v)
        if i in comp:
            raise ValueError(
                f"bond ({i}, {j}) is part of a ring; rotating it would break the "
                "molecule.  Remove it from rotatable_bonds."
            )
        comp.remove(j)                     # j is on the axis, so it does not move
        return np.array(sorted(comp), int)

    # -- diagnostics --------------------------------------------------------

    def anchor_reachability(self) -> Dict[str, object]:
        """Which rotatable bonds actually move which anchors.

        A rotatable bond that moves no anchor can never change the RMSD;
        a closure whose anchors are not all distal to every bond cannot in
        general be driven to zero by torsions alone.
        """
        per_bond = {}
        for bond in self.rotatable_bonds:
            moved = [a for a in self.anchors if a in set(self.moving_sets[bond].tolist())]
            per_bond[f"{bond[0]}-{bond[1]}"] = moved
        effective = [b for b, m in per_bond.items() if m]
        rigid = all(len(m) == len(self.anchors) for m in per_bond.values())
        return {
            "anchors_moved_per_bond": per_bond,
            "n_effective_bonds": len(effective),
            "all_anchors_distal_to_all_bonds": rigid,
        }


# --------------------------------------------------------------------------
# structure I/O
# --------------------------------------------------------------------------


def read_residue_coords(
    pdb_path: str,
    chain: str,
    resname: Optional[str] = None,
    resseq: Optional[int] = None,
    altloc: Optional[str] = None,
    include_hydrogens: bool = False,
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, int]]:
    """Read one residue (typically a HETATM ligand) with Biopython.

    Returns (coords, atom_names, elements, name_to_index).
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("mol", pdb_path)
    model = next(structure.get_models())
    if chain not in model:
        raise KeyError(f"chain {chain!r} not in {pdb_path}")
    hits = []
    for residue in model[chain]:
        if resname is not None and residue.get_resname().strip() != resname:
            continue
        if resseq is not None and residue.get_id()[1] != int(resseq):
            continue
        hits.append(residue)
    if not hits:
        raise KeyError(f"no residue matching resname={resname} resseq={resseq} in chain {chain}")
    if len(hits) > 1:
        raise KeyError(f"{len(hits)} residues match; narrow the selection with resseq")
    residue = hits[0]

    coords, names, elements = [], [], []
    for atom in residue:
        if atom.element == "H" and not include_hydrogens:
            continue
        if atom.is_disordered():
            if altloc is not None:
                if not atom.disordered_has_altloc(altloc):
                    continue
                atom = atom.disordered_get(altloc)
            else:
                atom = atom.disordered_get()
        coords.append(atom.get_coord())
        names.append(atom.get_name().strip())
        elements.append(atom.element.strip() or atom.get_name().strip()[0])
    arr = np.asarray(coords, float)
    return arr, names, elements, {n: i for i, n in enumerate(names)}


def load_spec(path_or_dict, base_dir: Optional[str] = None) -> MoleculeSpec:
    """Build a MoleculeSpec from a JSON file (or an already-parsed dict)."""
    if isinstance(path_or_dict, (str, os.PathLike)):
        base_dir = base_dir or os.path.dirname(os.path.abspath(str(path_or_dict)))
        with open(path_or_dict) as fh:
            d = json.load(fh)
    else:
        d = dict(path_or_dict)
        base_dir = base_dir or "."

    atom_names: List[str] = list(d.get("atom_names", []))
    if "source" in d and d["source"]:
        src = d["source"]
        pdb = src["pdb"]
        if not os.path.isabs(pdb):
            pdb = os.path.join(base_dir, pdb)
        coords, names, _elements, _idx = read_residue_coords(
            pdb,
            chain=src["chain"],
            resname=src.get("resname"),
            resseq=src.get("resseq"),
            altloc=src.get("altloc"),
            include_hydrogens=bool(src.get("include_hydrogens", False)),
        )
        if atom_names and list(atom_names) != list(names):
            raise ValueError("atom_names in the spec disagree with the PDB record order")
        atom_names = names
    elif "coords" in d:
        coords = np.asarray(d["coords"], float)
    else:
        raise ValueError('spec needs either "source" or "coords"')

    def _resolve(ref) -> int:
        """Accept either an integer index or an atom name."""
        if isinstance(ref, str):
            if ref not in atom_names:
                raise KeyError(f"atom name {ref!r} not found in the molecule")
            return atom_names.index(ref)
        return int(ref)

    bonds = [(_resolve(a), _resolve(b)) for a, b in d["bonds"]]
    rot = [(_resolve(a), _resolve(b)) for a, b in d["rotatable_bonds"]]
    anchors = [_resolve(a) for a in d["anchors"]]
    moving = {}
    for key, val in d.get("moving_sets", {}).items():
        i, j = key.split("-")
        moving[(int(i), int(j))] = [int(x) for x in val]

    return MoleculeSpec(
        coords=coords,
        bonds=bonds,
        rotatable_bonds=rot,
        anchors=anchors,
        atom_names=atom_names,
        name=d.get("name", "molecule"),
        rmsd_tolerance=float(d.get("rmsd_tolerance", 0.5)),
        max_iterations=int(d.get("max_iterations", 10000)),
        moving_sets=moving,
    )


# --------------------------------------------------------------------------
# perturbation
# --------------------------------------------------------------------------


def random_rigid_displacement(
    coords: np.ndarray,
    rng: np.random.Generator,
    max_rotation_deg: float = 180.0,
    max_translation: float = 2.0,
    about: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Rigid-body rotation about a random axis plus a random translation.

    The rotation angle is drawn uniformly on [0, max_rotation_deg] about a
    uniformly random axis; the translation is a uniformly random direction with
    magnitude uniform on [0, max_translation].  Internal geometry is untouched.
    """
    coords = np.asarray(coords, float)
    pivot = np.asarray(about, float) if about is not None else coords.mean(axis=0)

    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = math.radians(rng.uniform(0.0, max_rotation_deg))
    R = rotation_matrix(axis, angle)

    tdir = rng.normal(size=3)
    tdir /= np.linalg.norm(tdir)
    tmag = rng.uniform(0.0, max_translation)

    out = (coords - pivot) @ R.T + pivot + tdir * tmag
    return out, {"rotation_deg": math.degrees(angle), "translation": tmag}


def perturb_torsions(
    spec: "MoleculeSpec",
    rng: np.random.Generator,
    max_angle_deg: float = 180.0,
    coords: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[float]]:
    """Randomise the rotatable torsions, leaving bond lengths and angles fixed.

    The resulting conformation is reachable from the start by torsion moves, so
    the anchors are guaranteed to be closable; useful for checking the rotation
    mathematics independently of reachability.
    """
    xyz = np.array(spec.coords if coords is None else coords, float, copy=True)
    applied = []
    for bond in spec.rotatable_bonds:
        i, j = bond
        angle = math.radians(rng.uniform(-max_angle_deg, max_angle_deg))
        xyz = rotate_subset(xyz, spec.moving_sets[bond], xyz[j], xyz[j] - xyz[i], angle)
        applied.append(math.degrees(angle))
    return xyz, applied


# --------------------------------------------------------------------------
# cyclic coordinate descent
# --------------------------------------------------------------------------


@dataclass
class CCDResult:
    converged: bool
    iterations: int               # passes over the rotatable-bond list
    bond_rotations: int           # individual bond rotations applied
    rmsd: float                   # final anchor RMSD, Angstrom
    initial_rmsd: float
    coords: np.ndarray
    rmsd_history: List[float] = field(default_factory=list)
    frames: List[np.ndarray] = field(default_factory=list)
    frame_labels: List[str] = field(default_factory=list)
    stopped: str = "cap"


def ccd_close(
    spec: MoleculeSpec,
    coords: np.ndarray,
    targets: np.ndarray,
    rmsd_tolerance: Optional[float] = None,
    max_iterations: Optional[int] = None,
    record_history: bool = False,
    record_frames: bool = False,
    stall_passes: Optional[int] = None,
    stall_tol: float = 1e-3,
) -> CCDResult:
    """Close the molecule: rotate each rotatable bond in turn, cyclically,
    until the anchor atoms sit on their target points.

    Parameters
    ----------
    spec     molecule definition (rotatable bonds, anchors, connectivity)
    coords   (n_atoms, 3) starting coordinates, e.g. after a displacement
    targets  (n_anchors, 3) fixed target points, in the order of spec.anchors

    With ``record_frames`` the conformation after every pass is kept in
    ``result.frames`` (with ``result.frame_labels``), which
    ``write_multimodel_pdb`` turns into a viewable trajectory.

    ``stall_passes`` (k) aborts the attempt once the anchor RMSD has improved by
    less than ``stall_tol`` over the last k passes.  CCD is monotone, so a run
    that has stopped improving will not recover; the stall exit turns a doomed
    attempt from the full iteration cap into a few passes.  It is off by
    default, so results without it are unchanged.  ``result.stopped`` records
    which exit was taken: "converged", "stalled" or "cap".
    """
    tol = spec.rmsd_tolerance if rmsd_tolerance is None else float(rmsd_tolerance)
    max_it = spec.max_iterations if max_iterations is None else int(max_iterations)

    xyz = np.array(coords, float, copy=True)
    targets = np.asarray(targets, float)
    if targets.shape != (len(spec.anchors), 3):
        raise ValueError(
            f"targets must be ({len(spec.anchors)}, 3) to match spec.anchors"
        )
    anchors = np.asarray(spec.anchors, int)

    initial = anchor_rmsd(xyz[anchors], targets)
    history = [initial] if record_history else []
    frames = [np.array(xyz, copy=True)] if record_frames else []
    labels = [f"pass 0 (start)  anchor RMSD {initial:.3f} A"] if record_frames else []
    current = initial
    if current <= tol:
        return CCDResult(True, 0, 0, current, initial, xyz, history, frames,
                         labels, "converged")

    # Precompute, for each rotatable bond, which anchors it moves.  A bond that
    # moves no anchor cannot change the RMSD and is skipped.
    plan = []
    for bond in spec.rotatable_bonds:
        moving = set(spec.moving_sets[bond].tolist())
        sel = [k for k, a in enumerate(spec.anchors) if a in moving]
        if sel:
            plan.append((bond, spec.moving_sets[bond], np.asarray(sel, int)))

    n_rot = 0
    window: List[float] = [initial]
    for it in range(1, max_it + 1):
        for bond, moving_idx, sel in plan:
            i, j = bond
            origin = xyz[j]
            axis = xyz[j] - xyz[i]
            angle, amplitude = optimal_rotation_angle(
                xyz[anchors[sel]], targets[sel], origin, axis
            )
            if amplitude < _EPS or abs(angle) < 1e-10:
                continue
            xyz = rotate_subset(xyz, moving_idx, origin, axis, angle)
            n_rot += 1
            current = anchor_rmsd(xyz[anchors], targets)
            if record_history:
                history.append(current)
            if current <= tol:
                if record_frames:
                    frames.append(np.array(xyz, copy=True))
                    labels.append(f"pass {it} (converged)  anchor RMSD {current:.3f} A")
                return CCDResult(True, it, n_rot, current, initial, xyz, history,
                                 frames, labels, "converged")
        if record_frames:
            frames.append(np.array(xyz, copy=True))
            labels.append(f"pass {it}  anchor RMSD {current:.3f} A")
        if stall_passes is not None:
            window.append(current)
            if len(window) > stall_passes:
                window.pop(0)
                if window[0] - window[-1] < stall_tol:
                    return CCDResult(False, it, n_rot, current, initial, xyz,
                                     history, frames, labels, "stalled")
    return CCDResult(False, max_it, n_rot, current, initial, xyz, history, frames,
                     labels, "cap")


# --------------------------------------------------------------------------
# PDB output
# --------------------------------------------------------------------------


def _pdb_atom_lines(coords, atom_names, elements=None, resname="LIG",
                    chain="X", resseq=1, serial_start=1, occupancy=1.00,
                    bfactor=0.00):
    lines = []
    for k, (xyz, nm) in enumerate(zip(coords, atom_names)):
        el = (elements[k] if elements else
              "".join(ch for ch in nm if ch.isalpha())[:1] or "C").upper()
        name = nm if len(nm) >= 4 else " " + nm.ljust(3)
        lines.append(
            "HETATM{:>5d} {:<4s}{:1s}{:>3s} {:1s}{:>4d}{:1s}   "
            "{:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}          {:>2s}".format(
                serial_start + k, name[:4], " ", resname[:3], chain, resseq, " ",
                float(xyz[0]), float(xyz[1]), float(xyz[2]),
                occupancy, bfactor, el[:2]))
    return lines


def _conect_lines(bonds, serial_start=1):
    neighbours: Dict[int, List[int]] = {}
    for i, j in bonds:
        neighbours.setdefault(i, []).append(j)
        neighbours.setdefault(j, []).append(i)
    lines = []
    for i in sorted(neighbours):
        nb = sorted(neighbours[i])
        for chunk in range(0, len(nb), 4):
            part = nb[chunk:chunk + 4]
            lines.append("CONECT{:>5d}".format(serial_start + i)
                         + "".join("{:>5d}".format(serial_start + j) for j in part))
    return lines


def write_pdb(path, spec, coords=None, resname="LIG", chain="X", resseq=1,
              bfactors=None, remarks=()):
    """Write one conformation of ``spec`` as a PDB file, with CONECT records."""
    xyz = spec.coords if coords is None else np.asarray(coords, float)
    bf = [0.0] * len(xyz) if bfactors is None else list(bfactors)
    lines = ["REMARK   " + str(r) for r in remarks]
    for k, line in enumerate(_pdb_atom_lines(xyz, spec.atom_names, None, resname,
                                             chain, resseq)):
        lines.append(line[:60] + "{:6.2f}".format(bf[k]) + line[66:])
    lines += _conect_lines(spec.bonds)
    lines.append("END")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def write_multimodel_pdb(path, spec, frames, labels=None, resname="LIG",
                         chain="X", resseq=1, bfactors=None, remarks=()):
    """Write a list of conformations as consecutive MODEL records.

    Viewers animate the models in order, so a CCD trajectory can be watched
    pass by pass.  ``labels`` are written as REMARK lines inside each model.
    """
    lines = ["REMARK   " + str(r) for r in remarks]
    for m, frame in enumerate(frames, start=1):
        lines.append("MODEL     {:>4d}".format(m))
        if labels is not None:
            lines.append("REMARK   " + str(labels[m - 1]))
        body = _pdb_atom_lines(frame, spec.atom_names, None, resname, chain, resseq)
        if bfactors is not None:
            body = [ln[:60] + "{:6.2f}".format(bfactors[k]) + ln[66:]
                    for k, ln in enumerate(body)]
        lines += body
        lines.append("ENDMDL")
    lines += _conect_lines(spec.bonds)
    lines.append("END")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------
# feasibility geometry
# --------------------------------------------------------------------------


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """RMSD after optimal rigid superposition (Kabsch, proper rotations only).

    For a point set that torsions can only move rigidly -- an anchor triangle
    whose three atoms lie in one rigid fragment -- this is the lowest RMSD any
    conformation can reach against ``target``.  If it exceeds the convergence
    tolerance, no closure exists and the attempt must be refused.
    """
    P = np.asarray(mobile, float)
    Q = np.asarray(target, float)
    if P.shape != Q.shape:
        raise ValueError("point sets must have the same shape")
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))        # forbid reflections
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    diff = (R @ Pc.T).T - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def fixed_atoms(spec: "MoleculeSpec") -> np.ndarray:
    """Atoms no rotatable bond moves -- the root block, fixed in space."""
    moved = set()
    for bond in spec.rotatable_bonds:
        moved |= set(spec.moving_sets[bond].tolist())
    return np.array(sorted(set(range(len(spec.coords))) - moved), int)


def torsion_chain(spec: "MoleculeSpec") -> Optional[List[Tuple[int, int]]]:
    """The rotatable bonds ordered root-to-anchor, if they form a serial chain.

    They do when their moving sets are strictly nested, which is the case for a
    linker whose torsions lie on one path.  Returns None for a branched set.
    """
    bonds = sorted(spec.rotatable_bonds, key=lambda b: -len(spec.moving_sets[b]))
    for a, b in zip(bonds, bonds[1:]):
        if not set(spec.moving_sets[b].tolist()) < set(spec.moving_sets[a].tolist()):
            return None
    return bonds


def anchors_are_rigid(spec: "MoleculeSpec") -> bool:
    """True when no rotatable bond changes the anchor-to-anchor distances.

    Every feasibility bound below assumes this: the anchor triangle is carried
    rigidly by the torsions, so its internal geometry is invariant.
    """
    anchors = set(spec.anchors)
    for bond in spec.rotatable_bonds:
        moved = set(spec.moving_sets[bond].tolist()) & anchors
        if moved and moved != anchors:
            return False                 # this bond moves some anchors, not all
    return True


def reach_upper_bound(spec: "MoleculeSpec", point: Optional[np.ndarray] = None
                      ) -> Tuple[float, Dict[str, object]]:
    """Rigorous upper bound on the distance from the root block to ``point``.

    Walk the chain root -> j1 -> j2 -> ... -> jn -> point, where jk is the
    distal atom of the k-th rotatable bond.  Every consecutive distance on that
    walk is invariant under the torsions: jk is not moved by its own bond and
    is carried rigidly by every earlier one, so |jk - j(k+1)| never changes,
    and the point is rigid with respect to jn.  By the triangle inequality the
    sum bounds the distance the point can ever reach from the root.  ``point``
    defaults to the anchor centroid.

    Returns (bound, details).  ``details['root']`` is the root reference atom
    the bound -- and any target placement built on it -- is measured from.
    """
    chain = torsion_chain(spec)
    if chain is None:
        raise ValueError("rotatable bonds do not form a serial chain; "
                         "no reach bound is defined for a branched torsion set")
    xyz = spec.coords
    free = fixed_atoms(spec)
    if len(free) == 0:
        raise ValueError("every atom moves; there is no fixed root block")
    root = int(chain[0][0])
    if root not in set(free.tolist()):
        raise ValueError("the first bond's proximal atom is not fixed")
    target = (xyz[spec.anchors].mean(axis=0) if point is None
              else np.asarray(point, float))

    legs = []
    prev = root
    for (_i, j) in chain:
        legs.append(("pivot", prev, j, float(np.linalg.norm(xyz[j] - xyz[prev]))))
        prev = j
    legs.append(("anchor", prev, -1, float(np.linalg.norm(target - xyz[prev]))))
    bound = float(sum(l[3] for l in legs))
    return bound, {"root": root, "n_legs": len(legs),
                   "crystal_distance": float(np.linalg.norm(target - xyz[root])),
                   "legs": legs}


def max_reach(spec: "MoleculeSpec", rng: np.random.Generator, n_starts: int = 32,
              max_passes: int = 200, point_atoms: Optional[Sequence[int]] = None
              ) -> Tuple[float, np.ndarray]:
    """Attainable maximum distance from the root atom to the anchor centroid.

    Coordinate ascent using the same closed-form angle as the closure: the
    rotation that minimises the distance to a point is ``atan2(c, b)``, so the
    one that maximises it is that angle plus pi.  Multi-start; the result is a
    lower bound on the true maximum (it is attained by the returned
    conformation), and is reported next to the rigorous upper bound.
    """
    chain = torsion_chain(spec)
    if chain is None:
        raise ValueError("rotatable bonds do not form a serial chain")
    idx = np.asarray(spec.anchors if point_atoms is None else point_atoms, int)
    root_xyz = spec.coords[chain[0][0]].copy()
    best_d, best_xyz = -1.0, None
    for _ in range(n_starts):
        xyz, _ = perturb_torsions(spec, rng, 180.0)
        for _p in range(max_passes):
            before = float(np.linalg.norm(xyz[idx].mean(axis=0) - root_xyz))
            for bond in chain:
                i, j = bond
                c = xyz[idx].mean(axis=0)[None, :]
                angle, amp = optimal_rotation_angle(c, root_xyz[None, :], xyz[j],
                                                    xyz[j] - xyz[i])
                if amp < _EPS:
                    continue
                xyz = rotate_subset(xyz, spec.moving_sets[bond], xyz[j],
                                    xyz[j] - xyz[i], angle + math.pi)
            after = float(np.linalg.norm(xyz[idx].mean(axis=0) - root_xyz))
            if after - before < 1e-6:
                break
        if after > best_d:
            best_d, best_xyz = after, xyz
    return best_d, best_xyz


# --------------------------------------------------------------------------
# starting conformations and conformer comparison
# --------------------------------------------------------------------------


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Signed dihedral p0-p1-p2-p3 in radians (IUPAC convention)."""
    b0 = np.asarray(p0, float) - np.asarray(p1, float)
    b1 = np.asarray(p2, float) - np.asarray(p1, float)
    b2 = np.asarray(p3, float) - np.asarray(p2, float)
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))


def _dihedral_refs(spec: "MoleculeSpec", bond: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    """Pick the two reference atoms that define this bond's torsion angle."""
    i, j = bond
    adj = spec.adjacency()
    ref_i = sorted(a for a in adj[i] if a != j)
    ref_j = sorted(a for a in adj[j] if a != i)
    if not ref_i or not ref_j:
        return None
    return ref_i[0], ref_j[0]


def extend_linker(spec: "MoleculeSpec", coords: Optional[np.ndarray] = None
                  ) -> Tuple[np.ndarray, List[float]]:
    """Set every rotatable torsion to 180 degrees -- the fully extended linker.

    This is the starting point the Villegas et al. protocol searches from: the
    linker is stretched out first, and the closure search begins there rather
    than from the deposited conformation, so the result does not inherit the
    crystal pose.  Bond lengths and bond angles are untouched; only the
    rotatable torsions move.

    Returns the extended coordinates and the torsion angles (degrees) that were
    found before extending.
    """
    xyz = np.array(spec.coords if coords is None else coords, float, copy=True)
    before = []
    for bond in spec.rotatable_bonds:
        refs = _dihedral_refs(spec, bond)
        if refs is None:
            before.append(float("nan"))
            continue
        ri, rj = refs
        i, j = bond
        current = dihedral(xyz[ri], xyz[i], xyz[j], xyz[rj])
        before.append(math.degrees(current))
        xyz = rotate_subset(xyz, spec.moving_sets[bond], xyz[j], xyz[j] - xyz[i],
                            math.pi - current)
    return xyz, before


def torsion_angles(spec: "MoleculeSpec", coords: Optional[np.ndarray] = None
                   ) -> List[float]:
    """Current value of every rotatable torsion, in degrees."""
    xyz = spec.coords if coords is None else np.asarray(coords, float)
    out = []
    for bond in spec.rotatable_bonds:
        refs = _dihedral_refs(spec, bond)
        if refs is None:
            out.append(float("nan"))
            continue
        ri, rj = refs
        out.append(math.degrees(dihedral(xyz[ri], xyz[bond[0]], xyz[bond[1]], xyz[rj])))
    return out


def conformer_rmsd(a: np.ndarray, b: np.ndarray,
                   indices: Optional[Sequence[int]] = None) -> float:
    """Direct RMSD between two conformations, without superposition.

    The molecule is rooted: atoms outside every moving set never move, so two
    closures of the same molecule are already in a common frame and
    superimposing them would hide real differences.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if indices is not None:
        idx = np.asarray(indices, int)
        a, b = a[idx], b[idx]
    d = a - b
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def cluster_conformers(frames: Sequence[np.ndarray], cutoff: float = 1.0,
                       indices: Optional[Sequence[int]] = None
                       ) -> Tuple[List[int], List[int]]:
    """Greedy clustering of conformations by pairwise RMSD.

    Returns (representatives, labels): ``representatives`` indexes the first
    frame of each cluster, ``labels[k]`` is the cluster of frame k.  Used to
    answer how many *distinct* closed conformations a single target position
    admits, rather than how many closure runs happened to succeed.
    """
    reps: List[int] = []
    labels = [-1] * len(frames)
    for k, f in enumerate(frames):
        for c, r in enumerate(reps):
            if conformer_rmsd(f, frames[r], indices) <= cutoff:
                labels[k] = c
                break
        else:
            labels[k] = len(reps)
            reps.append(k)
    return reps, labels

"""Rigid protein bodies attached to the two ends of a PROTAC linker.

Layer two of the pipeline, geometry only.  In the Villegas et al. protocol the
two proteins are rigid: one is held fixed, the other is given a rigid-body move,
and the linker is then closed by cyclic coordinate descent onto the warhead it
has to reach.  A move the linker cannot span is rejected.  That is the whole
test at this layer.  There is no energy function, no scoring and no Monte Carlo
here; the only question asked is geometric feasibility.

A protein is held as its original PDB ATOM records so it can be written back out
unchanged apart from coordinates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ProteinBody:
    """Protein atoms plus the PDB text needed to write them back out."""

    name: str
    chains: List[str]
    coords: np.ndarray
    prefixes: List[str] = field(default_factory=list)   # columns 1-30
    suffixes: List[str] = field(default_factory=list)   # columns 55 onward
    source: str = ""

    def __len__(self) -> int:
        return len(self.coords)

    def transformed(self, R: np.ndarray, t: np.ndarray) -> "ProteinBody":
        out = ProteinBody(self.name, list(self.chains),
                          (np.asarray(self.coords, float) @ np.asarray(R, float).T)
                          + np.asarray(t, float),
                          list(self.prefixes), list(self.suffixes), self.source)
        return out

    def pdb_lines(self, serial_start: int = 1,
                  chain_map: Optional[Dict[str, str]] = None) -> List[str]:
        lines = []
        for k, (pre, xyz, suf) in enumerate(zip(self.prefixes, self.coords,
                                                self.suffixes)):
            ch = pre[21]
            if chain_map and ch in chain_map:
                pre = pre[:21] + chain_map[ch] + pre[22:]
            lines.append("{}{:>5d}{}{:8.3f}{:8.3f}{:8.3f}{}".format(
                pre[:6], serial_start + k, pre[11:30],
                float(xyz[0]), float(xyz[1]), float(xyz[2]), suf))
        return lines


def read_protein(pdb_path: str, chains: Sequence[str], name: str = "",
                 model: int = 1) -> ProteinBody:
    """Read the ATOM records of the given chains from the first model.

    HETATM records are skipped, so the ligand and waters are not picked up: the
    ligand is handled by the spec, and writing it twice would corrupt the
    complex.
    """
    want = {c for c in chains}
    pre, suf, xyz = [], [], []
    current_model = 1
    for line in open(pdb_path):
        if line.startswith("MODEL"):
            try:
                current_model = int(line[10:14])
            except ValueError:
                current_model += 1
        elif line.startswith("ENDMDL"):
            if current_model >= model:
                break
        elif line.startswith("ATOM") and current_model == model:
            if line[21] not in want:
                continue
            alt = line[16]
            if alt not in (" ", "A"):          # keep one altloc only
                continue
            pre.append(line[:30])
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            suf.append(line[54:].rstrip("\n"))
    if not xyz:
        raise ValueError(f"no ATOM records for chains {','.join(chains)} "
                         f"in {pdb_path}")
    return ProteinBody(name or ",".join(chains), list(chains),
                       np.asarray(xyz, float), pre, suf, pdb_path)


def rigid_transform(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking point set P onto Q (Kabsch, proper).

    For two congruent sets, such as an anchor triangle before and after a
    torsion move, this recovers the transform exactly.  It is how the protein is
    carried along with the linker end it is bonded to.
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def random_rigid_move(rng: np.random.Generator, max_rotation_deg: float,
                      max_translation: float, pivot: np.ndarray
                      ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """A rigid-body move about ``pivot``: random axis, angle and displacement."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = math.radians(rng.uniform(0.0, max_rotation_deg))
    k = axis
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    R = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    tdir = rng.normal(size=3)
    tdir /= np.linalg.norm(tdir)
    tmag = rng.uniform(0.0, max_translation)
    pivot = np.asarray(pivot, float)
    t = pivot - R @ pivot + tdir * tmag
    return R, t, {"rotation_deg": math.degrees(angle), "translation": tmag}


def min_interbody_distance(a: np.ndarray, b: np.ndarray,
                           cell: float = 6.0) -> float:
    """Closest approach between two atom sets, via a uniform grid.

    Reported as a diagnostic only.  Nothing at this layer accepts or rejects on
    it: steric overlap is for the scoring layer to resolve, and in the published
    protocol early clashes are relieved during minimisation.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    origin = np.minimum(a.min(axis=0), b.min(axis=0))
    grid: Dict[Tuple[int, int, int], List[int]] = {}
    for idx, p in enumerate(a):
        key = tuple(((p - origin) // cell).astype(int))
        grid.setdefault(key, []).append(idx)
    best = float("inf")
    for q in b:
        key = ((q - origin) // cell).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cellkey = (int(key[0]) + dx, int(key[1]) + dy, int(key[2]) + dz)
                    for idx in grid.get(cellkey, ()):
                        d = float(np.linalg.norm(a[idx] - q))
                        if d < best:
                            best = d
        if best < 0.5:
            break
    if best == float("inf"):                 # bodies further apart than one cell
        best = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)))
    return best

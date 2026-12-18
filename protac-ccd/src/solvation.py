"""The C-beta density environmental potential of the paper's section 2.4.

Section 2.4 reads: "The remaining structures were scored by the use of an
empirical potential which, for each residue, makes use of local C-beta density
to assign an environmental energy score.  This score serves as a measure of the
energy associated with solvation of amino acid residues."

This term matters more than its brief mention suggests.  The paper's own
conclusion is that the force field energy of section 2.3 does **not** pick out
native-like structures, and that this potential does:

  "although energies obtained from all-atom forcefield potentials are unable to
  identify native-like structures on the landscape, empirical potentials can
  consistently identify native-like regions as local minima"

So a layer that computes only the CHARMM energy will look broken when it is
behaving exactly as published, and the ranking that actually works needs this.

**What is implemented and what is not.** The geometry is here and is testable:
for every residue, count the C-beta atoms of other residues within a radius,
which is the burial measure the potential is built on.  The energy itself is a
lookup of a residue type against a burial bin, and those numbers come from the
papers the authors cite at that point, which are not in hand.  Rather than
invent a table, ``EnvironmentPotential`` requires one and says what is missing
if it has none.  A fabricated table would produce a plausible landscape that
means nothing, which is the one outcome worth avoiding here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

# Glycine has no C-beta.  Standard practice is to use a virtual C-beta built
# from the backbone, so glycine still contributes to and feels the density.
GLYCINE = {"GLY"}


class MissingPotential(RuntimeError):
    """Raised when the environmental energy table has not been supplied."""


def virtual_cbeta(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Where a C-beta would sit, from the backbone of a residue that has none.

    Standard tetrahedral construction from N, CA and C, at 1.53 Angstrom.
    """
    n, ca, c = map(lambda x: np.asarray(x, float), (n, ca, c))
    b1 = n - ca
    b2 = c - ca
    b1 /= np.linalg.norm(b1)
    b2 /= np.linalg.norm(b2)
    bisector = b1 + b2
    bisector /= np.linalg.norm(bisector)
    perp = np.cross(b2, b1)
    perp /= np.linalg.norm(perp)
    # rotate off the backbone plane by the tetrahedral half angle
    direction = -bisector * np.cos(np.radians(54.75)) + perp * np.sin(np.radians(54.75))
    return ca + 1.53 * direction / np.linalg.norm(direction)


@dataclass
class ResidueSites:
    """One C-beta site per residue, with the residue's name."""

    resname: List[str] = field(default_factory=list)
    chain: List[str] = field(default_factory=list)
    resid: List[str] = field(default_factory=list)
    cbeta: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    virtual: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def __len__(self) -> int:
        return len(self.resname)


def cbeta_sites(resnames: Sequence[str], chains: Sequence[str],
                resids: Sequence[str], names: Sequence[str],
                coords: np.ndarray) -> ResidueSites:
    """Collect one C-beta site per residue from a flat atom list.

    Glycine gets a virtual C-beta from its backbone, so the density is counted
    over every residue rather than over every residue that happens to have a
    side chain.
    """
    coords = np.asarray(coords, float)
    order: List[Tuple[str, str, str]] = []
    byres: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}
    for k in range(len(names)):
        key = (chains[k], str(resids[k]), resnames[k].upper())
        if key not in byres:
            byres[key] = {}; order.append(key)
        byres[key][names[k].strip().upper()] = coords[k]

    sites = ResidueSites()
    cb, virt = [], []
    for chain, resid, resname in order:
        atoms = byres[(chain, resid, resname)]
        if "CB" in atoms:
            cb.append(atoms["CB"]); virt.append(False)
        elif all(a in atoms for a in ("N", "CA", "C")):
            cb.append(virtual_cbeta(atoms["N"], atoms["CA"], atoms["C"]))
            virt.append(True)
        else:
            continue
        sites.resname.append(resname); sites.chain.append(chain)
        sites.resid.append(resid)
    sites.cbeta = np.array(cb) if cb else np.zeros((0, 3))
    sites.virtual = np.array(virt, dtype=bool)
    return sites


def cbeta_density(sites_a: ResidueSites, sites_b: Optional[ResidueSites] = None,
                  radius: float = 10.0, include_self: bool = False
                  ) -> np.ndarray:
    """Number of C-beta sites within ``radius`` of each site of ``sites_a``.

    With ``sites_b`` given, counts neighbours in that second set instead, which
    is how the change in burial on forming a complex is measured: count each
    protein alone, then count it against its partner, and the difference is the
    newly buried density.
    """
    if len(sites_a) == 0:
        return np.zeros(0, dtype=int)
    target = sites_a if sites_b is None else sites_b
    if len(target) == 0:
        return np.zeros(len(sites_a), dtype=int)
    tree = cKDTree(target.cbeta)
    counts = np.array(tree.query_ball_point(sites_a.cbeta, radius,
                                            return_length=True), dtype=int)
    if sites_b is None and not include_self:
        counts = counts - 1          # a site always finds itself
    return counts


@dataclass
class EnvironmentPotential:
    """Residue type against burial bin, in kcal/mol.

    ``table[resname][bin]`` is the environmental energy of that residue type at
    that burial.  ``edges`` are the upper bounds of the C-beta count bins, so a
    count below ``edges[0]`` falls in bin 0.  Both come from the empirical
    potential the paper cites; this class holds them rather than inventing them.
    """

    table: Dict[str, Sequence[float]] = field(default_factory=dict)
    edges: Sequence[float] = field(default_factory=tuple)
    radius: float = 10.0
    source: str = ""

    def __post_init__(self) -> None:
        if self.table and self.edges:
            nbins = len(self.edges) + 1
            for rn, row in self.table.items():
                if len(row) != nbins:
                    raise ValueError(
                        f"{rn}: {len(row)} energies for {nbins} bins implied by "
                        f"{len(self.edges)} edges")

    @property
    def loaded(self) -> bool:
        return bool(self.table) and bool(self.edges)

    def bin_of(self, counts: np.ndarray) -> np.ndarray:
        return np.searchsorted(np.asarray(self.edges, float),
                               np.asarray(counts, float), side="right")

    def score(self, sites: ResidueSites, counts: np.ndarray
              ) -> Tuple[float, np.ndarray]:
        """Total environmental energy and the per residue contributions."""
        if not self.loaded:
            raise MissingPotential(
                "no environmental energy table loaded.  The C-beta densities "
                "are computed and available, but turning them into an energy "
                "needs the residue-by-burial table from the empirical potential "
                "cited in section 2.4 of the paper.  Supply it as "
                "EnvironmentPotential(table=..., edges=...), or call "
                "cbeta_density directly and work with the burial counts.")
        bins = self.bin_of(counts)
        per = np.zeros(len(sites))
        missing = set()
        for k, rn in enumerate(sites.resname):
            row = self.table.get(rn)
            if row is None:
                missing.add(rn); continue
            per[k] = row[min(bins[k], len(row) - 1)]
        if missing:
            raise MissingPotential(
                f"no table entry for residue type(s): {', '.join(sorted(missing))}")
        return float(per.sum()), per


def burial_report(sites: ResidueSites, counts: np.ndarray) -> str:
    """A readable summary of the burial distribution, usable with no table."""
    if len(sites) == 0:
        return "no residues"
    q = np.percentile(counts, [0, 25, 50, 75, 100])
    lines = [f"C-beta density over {len(sites)} residues "
             f"({int(sites.virtual.sum())} virtual for glycine)",
             f"  neighbours within radius: min {q[0]:.0f}, 25% {q[1]:.0f}, "
             f"median {q[2]:.0f}, 75% {q[3]:.0f}, max {q[4]:.0f}"]
    exposed = int((counts <= q[1]).sum())
    buried = int((counts >= q[3]).sum())
    lines.append(f"  {exposed} residues in the least buried quartile, "
                 f"{buried} in the most buried")
    return "\n".join(lines)

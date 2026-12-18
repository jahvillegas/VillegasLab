"""The energy function of Villegas et al. 2023, in numpy.

Reference: J. A. Villegas, T. M. Vaid, M. E. Johnson and T. W. Moore, "Mapping
the energy landscape of PROTAC-mediated protein-protein interactions",
Computational and Structural Biotechnology Journal 21 (2023) 1885 to 1892,
section 2.3.  What that section specifies, and what this module implements:

  * van der Waals, electrostatic and dihedral terms, with CHARMM22 parameters.
    Nothing else: no bonds, no angles, no solvation, no implicit solvent.
  * A distance dependent dielectric, epsilon = r, so the Coulomb term falls as
    1/r^2 rather than 1/r.
  * Protein intramolecular energy ignored entirely.  Only the three
    intermolecular pairings and the PROTAC's own conformational energy count.
  * An 8 Angstrom cutoff on nonbonded interactions.
  * A cap of 1000 kcal/mol on all pairwise energy terms.
  * The PROTAC conformational energy capped at 30 kcal/mol.

Two details the paper does not state, which are therefore options here with the
CHARMM default chosen and recorded in ``assumptions``:

  * Which intramolecular PROTAC pairs are excluded.  CHARMM excludes 1-2 and
    1-3 neighbours and gives 1-4 pairs their own parameters, and that is the
    default.
  * Whether the 1000 kcal/mol cap applies to each pairwise term separately or
    to the sum for a pair.  "all pairwise energy terms" reads as the former, so
    that is the default.

The ordering of work follows what a Monte Carlo layer needs.  The protein to
protein term depends only on the rigid-body transform, not on the linker
conformation, so one Monte Carlo step evaluates it once and reuses it across
all 100 linker conformers.  ``protein_protein`` and ``ligand_terms`` are
therefore separate entry points, and ``score`` is the convenience that calls
both.  Parameters and the neighbour tree of the fixed body are built at
construction and never rebuilt, which is the requirement this layer exists to
meet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

COULOMB = 332.0716          # kcal * Angstrom / (mol * e^2), CHARMM's value

DEFAULT_CUTOFF = 8.0        # Angstrom, paper section 2.3
DEFAULT_PAIR_CAP = 1000.0   # kcal/mol per pairwise term, paper section 2.3
DEFAULT_LIGAND_CAP = 30.0   # kcal/mol on the PROTAC conformational energy


@dataclass
class Body:
    """One rigid set of atoms with its CHARMM parameters.

    ``coords`` is in the body's own frame.  The fixed body is never moved; the
    mobile body is moved by a rotation and translation at score time.
    """

    coords: np.ndarray
    charge: np.ndarray
    eps: np.ndarray
    rmin2: np.ndarray
    name: str = "body"

    def __post_init__(self) -> None:
        self.coords = np.ascontiguousarray(self.coords, dtype=float)
        n = len(self.coords)
        for attr in ("charge", "eps", "rmin2"):
            arr = np.ascontiguousarray(getattr(self, attr), dtype=float)
            if arr.shape != (n,):
                raise ValueError(
                    f"{self.name}: {attr} has shape {arr.shape}, expected ({n},)")
            setattr(self, attr, arr)
        if np.any(self.eps < 0):
            raise ValueError(f"{self.name}: well depths must be positive magnitudes")

    def __len__(self) -> int:
        return len(self.coords)


@dataclass
class LigandBody(Body):
    """The PROTAC: parameters are fixed but coordinates change every call.

    ``bonds`` drives the dihedral enumeration and the geometry.
    ``exclusion_bonds`` drives the nonbonded exclusions and defaults to the
    same list.  They differ when the molecule carries a lone pair: CHARMM
    excludes a lone pair from its host's nonbonded neighbours, but a lone pair
    must not generate dihedrals, so the synthetic lone pair bond belongs in one
    list and not the other.

    ``lone_pairs`` holds ``(lp_index, host1_index, host2_index, distance)`` for
    each massless site, placed colinearly beyond ``host1`` along the direction
    from ``host2``.  Their coordinates are not stored, because they move with
    the molecule; ``place_lone_pairs`` recomputes them on every evaluation.
    The parameter arrays, however, do include an entry per lone pair, since it
    carries charge.
    """

    bonds: List[Tuple[int, int]] = field(default_factory=list)
    dihedral_terms: List[Tuple[int, int, int, int, float, int, float]] = \
        field(default_factory=list)
    eps14: Optional[np.ndarray] = None
    rmin2_14: Optional[np.ndarray] = None
    lone_pairs: List[Tuple[int, int, int, float]] = field(default_factory=list)
    exclusion_bonds: Optional[List[Tuple[int, int]]] = None
    # Rebuilds the hydrogens from the heavy atoms.  Layers one and two work on
    # heavy atoms, so every conformation this layer is asked to score arrives
    # that way, and the hydrogens have to follow their parents.  For terminal
    # hydrogens that is exact rather than an approximation: the parent's heavy
    # neighbours fix the position completely.
    expander: Optional[object] = None
    n_heavy: int = 0

    @property
    def n_real(self) -> int:
        """Atoms with coordinates of their own, lone pairs excluded."""
        return len(self.coords) - len(self.lone_pairs)

    def to_all_atom(self, coords: np.ndarray) -> np.ndarray:
        """Accept heavy-atom, hydrogen-complete, or full coordinates alike."""
        coords = np.asarray(coords, float)
        n = len(coords)
        if n == len(self.coords):
            return coords
        if n == self.n_real:
            return self.place_lone_pairs(coords)
        if self.expander is not None and n == self.n_heavy:
            return self.place_lone_pairs(self.expander(coords))
        raise ValueError(
            f"ligand coordinates have {n} rows; expected {self.n_heavy} heavy "
            f"atoms, {self.n_real} with hydrogens, or {len(self.coords)} with "
            "lone pairs"
            + ("" if self.expander is not None else
               " (no hydrogen builder is attached, so heavy-atom input cannot "
               "be expanded)"))

    def exclusions_from(self) -> List[Tuple[int, int]]:
        return (self.bonds if self.exclusion_bonds is None
                else self.exclusion_bonds)

    def place_lone_pairs(self, coords: np.ndarray) -> np.ndarray:
        """Return coordinates extended with the lone pair positions.

        ``coords`` holds the real atoms only.  A lone pair sits ``distance``
        beyond ``host1`` on the far side from ``host2``, which is what CHARMM's
        colinear form means.
        """
        if not self.lone_pairs:
            return coords
        coords = np.asarray(coords, float)
        if len(coords) == len(self.coords):
            real = coords[:self.n_real]
        elif len(coords) == self.n_real:
            real = coords
        else:
            raise ValueError(
                f"ligand coordinates have {len(coords)} rows; expected "
                f"{self.n_real} real atoms or {len(self.coords)} with lone pairs")
        out = np.empty((len(self.coords), 3))
        out[:self.n_real] = real
        for lp, h1, h2, dist in self.lone_pairs:
            axis = real[h1] - real[h2]
            n = np.linalg.norm(axis)
            if n < 1e-9:
                out[lp] = real[h1]
                continue
            out[lp] = real[h1] + dist * axis / n
        return out


@dataclass
class EnergyTerms:
    """One energy evaluation, broken down the way the paper's terms are."""

    vdw_protein_protein: float = 0.0
    elec_protein_protein: float = 0.0
    vdw_protein_ligand: float = 0.0
    elec_protein_ligand: float = 0.0
    vdw_ligand_internal: float = 0.0
    elec_ligand_internal: float = 0.0
    dihedral: float = 0.0
    ligand_conformational_raw: float = 0.0
    ligand_conformational: float = 0.0
    n_pairs: int = 0
    n_capped: int = 0

    @property
    def vdw(self) -> float:
        return self.vdw_protein_protein + self.vdw_protein_ligand

    @property
    def elec(self) -> float:
        return self.elec_protein_protein + self.elec_protein_ligand

    @property
    def intermolecular(self) -> float:
        return self.vdw + self.elec

    @property
    def total(self) -> float:
        """Intermolecular terms plus the capped PROTAC conformational energy."""
        return self.intermolecular + self.ligand_conformational

    def as_dict(self) -> Dict[str, float]:
        return {
            "vdw_protein_protein": self.vdw_protein_protein,
            "elec_protein_protein": self.elec_protein_protein,
            "vdw_protein_ligand": self.vdw_protein_ligand,
            "elec_protein_ligand": self.elec_protein_ligand,
            "vdw_ligand_internal": self.vdw_ligand_internal,
            "elec_ligand_internal": self.elec_ligand_internal,
            "dihedral": self.dihedral,
            "ligand_conformational_raw": self.ligand_conformational_raw,
            "ligand_conformational": self.ligand_conformational,
            "vdw": self.vdw, "elec": self.elec,
            "intermolecular": self.intermolecular, "total": self.total,
            "n_pairs": self.n_pairs, "n_capped": self.n_capped,
        }

    def __str__(self) -> str:
        return (f"total {self.total:12.3f} kcal/mol  = "
                f"vdW {self.vdw:11.3f} + elec {self.elec:11.3f} + "
                f"PROTAC {self.ligand_conformational:8.3f}")


# --------------------------------------------------------------------------
# pair sums
# --------------------------------------------------------------------------


def _pairs_within(tree_a: cKDTree, tree_b: cKDTree, cutoff: float
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index pairs and distances within ``cutoff`` between two trees.

    ``sparse_distance_matrix`` with an ndarray output does the whole neighbour
    search and the distance evaluation in compiled code and hands back flat
    arrays.  Looping over the lists that ``query_ball_point`` returns costs
    roughly ten times as much, and this sum is the inner loop of the whole
    pipeline.
    """
    rec = tree_a.sparse_distance_matrix(tree_b, cutoff, output_type="ndarray")
    if len(rec) == 0:
        empty_i = np.empty(0, dtype=np.intp)
        return empty_i, empty_i, np.empty(0)
    return rec["i"], rec["j"], rec["v"]


def _lj_and_coulomb(r: np.ndarray, eps_i: np.ndarray, eps_j: np.ndarray,
                    rmin2_i: np.ndarray, rmin2_j: np.ndarray,
                    q_i: np.ndarray, q_j: np.ndarray,
                    pair_cap: float, cap_each_term: bool,
                    r_floor: float = 0.1) -> Tuple[float, float, int]:
    """CHARMM Lennard-Jones and epsilon = r Coulomb over a flat list of pairs.

    Lennard-Jones uses CHARMM's own combining rules: the well depth is the
    geometric mean and Rmin is the sum of the two Rmin/2 values.  Note the
    factor of two in the attractive term, which is what makes Rmin the position
    of the minimum.

    The dielectric is epsilon = r, so the Coulomb term carries 1/r^2.  With the
    fully extended starting conformation of the published protocol two atoms can
    land on top of each other, so distances are floored before the inverse
    powers are taken; the per pair cap then does the rest of the work the paper
    intends.
    """
    if len(r) == 0:
        return 0.0, 0.0, 0
    r = np.maximum(r, r_floor)
    rmin = rmin2_i + rmin2_j
    eps = np.sqrt(eps_i * eps_j)
    x6 = (rmin / r) ** 6
    lj = eps * (x6 * x6 - 2.0 * x6)
    el = COULOMB * q_i * q_j / (r * r)
    n_capped = 0
    if cap_each_term:
        over = (np.abs(lj) > pair_cap).sum() + (np.abs(el) > pair_cap).sum()
        n_capped = int(over)
        lj = np.clip(lj, -pair_cap, pair_cap)
        el = np.clip(el, -pair_cap, pair_cap)
        return float(lj.sum()), float(el.sum()), n_capped
    tot = lj + el
    over = np.abs(tot) > pair_cap
    n_capped = int(over.sum())
    if n_capped:
        scale = np.ones_like(tot)
        np.divide(pair_cap, np.abs(tot), out=scale, where=over)
        lj = lj * scale
        el = el * scale
    return float(lj.sum()), float(el.sum()), n_capped


def dihedral_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                   p3: np.ndarray) -> np.ndarray:
    """Proper dihedral in degrees, vectorised over leading axes."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1n, axis=-1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=-1, keepdims=True) * b1n
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1n, v) * w, axis=-1)
    return np.degrees(np.arctan2(y, x))


# --------------------------------------------------------------------------
# the energy
# --------------------------------------------------------------------------


class PaperEnergy:
    """The published energy function, with parameters resident in memory.

    Construction does all the work that can be done once: parameter arrays are
    stored, exclusion lists for the PROTAC are worked out from its connectivity,
    and a neighbour tree is built on the fixed body.  Nothing is read from disk
    and no structure is rebuilt after that, which is the point of this layer.
    """

    def __init__(self, fixed: Body, mobile: Body, ligand: LigandBody,
                 cutoff: float = DEFAULT_CUTOFF,
                 pair_cap: float = DEFAULT_PAIR_CAP,
                 ligand_cap: float = DEFAULT_LIGAND_CAP,
                 cap_each_term: bool = True,
                 exclude_12_13: bool = True,
                 use_14_parameters: bool = True) -> None:
        self.fixed, self.mobile, self.ligand = fixed, mobile, ligand
        self.cutoff = float(cutoff)
        self.pair_cap = float(pair_cap)
        self.ligand_cap = float(ligand_cap)
        self.cap_each_term = bool(cap_each_term)
        self.exclude_12_13 = bool(exclude_12_13)
        self.use_14_parameters = bool(use_14_parameters)

        # built once and never again
        self._fixed_tree = cKDTree(self.fixed.coords)
        self._excluded, self._pairs_14 = self._ligand_exclusions()

        self.assumptions: List[str] = [
            "epsilon = r distance dependent dielectric (paper section 2.3)",
            f"{self.cutoff:g} A nonbonded cutoff, plain truncation: the paper "
            "states a cut-off and no switching function",
            f"{self.pair_cap:g} kcal/mol cap applied to "
            + ("each pairwise term separately" if self.cap_each_term
               else "the sum of the terms for a pair")
            + ": the paper says 'all pairwise energy terms' without "
              "distinguishing the two",
            f"{self.ligand_cap:g} kcal/mol cap on the PROTAC conformational energy",
            "protein intramolecular terms omitted entirely (paper section 2.3)",
            ("PROTAC 1-2 and 1-3 pairs excluded and 1-4 pairs given their own "
             "parameters, which is CHARMM's convention; the paper does not state "
             "its exclusions") if self.exclude_12_13 else
            "no PROTAC intramolecular exclusions applied",
        ]

    # -- setup --------------------------------------------------------------

    def _ligand_exclusions(self) -> Tuple[set, set]:
        """1-2 and 1-3 pairs to exclude, and 1-4 pairs to treat specially."""
        n = len(self.ligand)
        adj: Dict[int, set] = {i: set() for i in range(n)}
        for i, j in self.ligand.exclusions_from():
            adj[i].add(j); adj[j].add(i)
        excluded, pairs14 = set(), set()
        if not self.exclude_12_13:
            return excluded, pairs14
        for i in range(n):
            for j in adj[i]:
                if i < j:
                    excluded.add((i, j))
                for k in adj[j]:
                    if k == i:
                        continue
                    excluded.add((min(i, k), max(i, k)))
                    for m in adj[k]:
                        if m in (i, j):
                            continue
                        pairs14.add((min(i, m), max(i, m)))
        pairs14 -= excluded
        return excluded, pairs14

    # -- the three pieces ---------------------------------------------------

    def protein_protein(self, R: Optional[np.ndarray] = None,
                        t: Optional[np.ndarray] = None,
                        mobile_coords: Optional[np.ndarray] = None
                        ) -> Tuple[float, float, int, int]:
        """van der Waals and electrostatic energy between the two proteins.

        Independent of the linker conformation, so a Monte Carlo step calls this
        once and reuses it for every conformer it then tries.
        """
        xyz = self._place(self.mobile.coords, R, t) if mobile_coords is None \
            else np.ascontiguousarray(mobile_coords, float)
        tree = cKDTree(xyz)
        i, j, r = _pairs_within(self._fixed_tree, tree, self.cutoff)
        f, m = self.fixed, self.mobile
        vdw, elec, capped = _lj_and_coulomb(
            r, f.eps[i], m.eps[j], f.rmin2[i], m.rmin2[j],
            f.charge[i], m.charge[j], self.pair_cap, self.cap_each_term)
        return vdw, elec, len(r), capped

    def ligand_terms(self, ligand_coords: np.ndarray,
                     R: Optional[np.ndarray] = None,
                     t: Optional[np.ndarray] = None,
                     mobile_coords: Optional[np.ndarray] = None
                     ) -> Tuple[float, float, float, float, float, int, int]:
        """Everything that depends on the linker conformation.

        Returns the protein to ligand van der Waals and electrostatics, then the
        ligand's own van der Waals, electrostatics and dihedral energy, then the
        pair and cap counts.
        """
        lig = np.ascontiguousarray(
            self.ligand.to_all_atom(np.asarray(ligand_coords, float)), float)
        if lig.shape != self.ligand.coords.shape:
            raise ValueError(
                f"ligand coordinates have shape {lig.shape}, expected "
                f"{self.ligand.coords.shape}")
        mob = self._place(self.mobile.coords, R, t) if mobile_coords is None \
            else np.ascontiguousarray(mobile_coords, float)
        lig_tree = cKDTree(lig)
        L = self.ligand
        vdw = elec = 0.0
        npair = ncap = 0

        for body, coords, tree in (("fixed", self.fixed.coords, self._fixed_tree),
                                   ("mobile", mob, cKDTree(mob))):
            P = self.fixed if body == "fixed" else self.mobile
            i, j, r = _pairs_within(tree, lig_tree, self.cutoff)
            v, e, c = _lj_and_coulomb(
                r, P.eps[i], L.eps[j], P.rmin2[i], L.rmin2[j],
                P.charge[i], L.charge[j], self.pair_cap, self.cap_each_term)
            vdw += v; elec += e; npair += len(r); ncap += c

        iv, ev, c = self._ligand_internal(lig, lig_tree)
        ncap += c
        dih = self._dihedral_energy(lig)
        return vdw, elec, iv, ev, dih, npair, ncap

    def _ligand_internal(self, lig: np.ndarray, lig_tree: cKDTree
                         ) -> Tuple[float, float, int]:
        """The PROTAC's own nonbonded energy, with CHARMM's exclusions."""
        i, j, r = _pairs_within(lig_tree, lig_tree, self.cutoff)
        keep = i < j
        i, j, r = i[keep], j[keep], r[keep]
        if len(i) == 0:
            return 0.0, 0.0, 0
        L = self.ligand
        if self._excluded:
            mask = np.fromiter(((a, b) not in self._excluded
                                for a, b in zip(i, j)), bool, len(i))
            i, j, r = i[mask], j[mask], r[mask]
        if len(i) == 0:
            return 0.0, 0.0, 0
        eps_i, eps_j = L.eps[i].copy(), L.eps[j].copy()
        rm_i, rm_j = L.rmin2[i].copy(), L.rmin2[j].copy()
        if self.use_14_parameters and self._pairs_14 and L.eps14 is not None:
            is14 = np.fromiter(((a, b) in self._pairs_14
                                for a, b in zip(i, j)), bool, len(i))
            if is14.any():
                eps_i[is14] = L.eps14[i[is14]]
                eps_j[is14] = L.eps14[j[is14]]
                rm_i[is14] = L.rmin2_14[i[is14]]
                rm_j[is14] = L.rmin2_14[j[is14]]
        v, e, c = _lj_and_coulomb(r, eps_i, eps_j, rm_i, rm_j,
                                  L.charge[i], L.charge[j],
                                  self.pair_cap, self.cap_each_term)
        return v, e, c

    def _dihedral_energy(self, lig: np.ndarray) -> float:
        """Sum of CHARMM dihedral terms over the PROTAC's proper torsions."""
        terms = self.ligand.dihedral_terms
        if not terms:
            return 0.0
        idx = np.array([[a, b, c, d] for a, b, c, d, *_ in terms])
        k = np.array([t[4] for t in terms])
        n = np.array([t[5] for t in terms], float)
        delta = np.array([t[6] for t in terms])
        chi = dihedral_angle(lig[idx[:, 0]], lig[idx[:, 1]],
                             lig[idx[:, 2]], lig[idx[:, 3]])
        return float(np.sum(k * (1.0 + np.cos(np.radians(n * chi - delta)))))

    # -- the whole thing ----------------------------------------------------

    def score(self, ligand_coords: np.ndarray,
              R: Optional[np.ndarray] = None, t: Optional[np.ndarray] = None,
              mobile_coords: Optional[np.ndarray] = None) -> EnergyTerms:
        """One complete energy, every term reported separately."""
        mob = self._place(self.mobile.coords, R, t) if mobile_coords is None \
            else np.ascontiguousarray(mobile_coords, float)
        pv, pe, pn, pc = self.protein_protein(mobile_coords=mob)
        lv, le, iv, ie, dih, ln, lc = self.ligand_terms(
            ligand_coords, mobile_coords=mob)
        raw = iv + ie + dih
        return EnergyTerms(
            vdw_protein_protein=pv, elec_protein_protein=pe,
            vdw_protein_ligand=lv, elec_protein_ligand=le,
            vdw_ligand_internal=iv, elec_ligand_internal=ie, dihedral=dih,
            ligand_conformational_raw=raw,
            ligand_conformational=min(raw, self.ligand_cap),
            n_pairs=pn + ln, n_capped=pc + lc)

    def clashes(self, ligand_coords: np.ndarray,
                R: Optional[np.ndarray] = None, t: Optional[np.ndarray] = None,
                mobile_coords: Optional[np.ndarray] = None,
                threshold: float = 2.5) -> Dict[str, float]:
        """How badly the pieces overlap, counted on the atoms the energy sees.

        Dr. Villegas asked (17 December 2026) whether the structures that come
        out lower in energy are the ones with less clashing.  Answering that
        honestly means measuring the clash on exactly the same coordinates the
        energy used, hydrogens included, rather than on a separate heavy atom
        copy that could drift out of step with it.

        Nothing here feeds back into the energy.  It is a diagnostic, and the
        counts are reported so the correlation can be looked at rather than
        asserted.
        """
        lig = np.ascontiguousarray(
            self.ligand.to_all_atom(np.asarray(ligand_coords, float)), float)
        mob = self._place(self.mobile.coords, R, t) if mobile_coords is None \
            else np.ascontiguousarray(mobile_coords, float)
        lig_tree, mob_tree = cKDTree(lig), cKDTree(mob)

        def count(tree_a: cKDTree, tree_b: cKDTree) -> Tuple[int, float]:
            _i, _j, r = _pairs_within(tree_a, tree_b, threshold)
            closest = float(r.min()) if len(r) else float("inf")
            return len(r), closest

        pp, pp_min = count(self._fixed_tree, mob_tree)
        fl, fl_min = count(self._fixed_tree, lig_tree)
        ml, ml_min = count(mob_tree, lig_tree)
        return {"threshold": threshold,
                "protein_protein": pp,
                "fixed_ligand": fl,
                "mobile_ligand": ml,
                "total": pp + fl + ml,
                "closest_protein_protein": pp_min,
                "closest_any": min(pp_min, fl_min, ml_min)}

    def boltzmann_average(self, conformers: Sequence[np.ndarray],
                          R: Optional[np.ndarray] = None,
                          t: Optional[np.ndarray] = None,
                          beta: float = 0.5) -> Tuple[float, np.ndarray, np.ndarray]:
        """Boltzmann weighted mean energy over a set of linker conformers.

        Paper section 2.3: "Scoring at each Monte Carlo step is done by using a
        probabilistic approach to calculate a Boltzmann weighted average
        potential energy over all conformations, with the conjugate parameter
        beta set to 0.5 kcal/mol."  Note that beta carries units of inverse
        energy, so the quoted "0.5 kcal/mol" is dimensionally odd; the value is
        used here exactly as written and is a parameter so it can be changed.

        The protein to protein term is computed once and shared, since it does
        not depend on which conformer is being scored.  Returns the weighted
        mean, the per conformer energies and their weights.
        """
        if len(conformers) == 0:
            raise ValueError("no conformers to average over: in the published "
                             "protocol such a step is rejected outright")
        mob = self._place(self.mobile.coords, R, t)
        pv, pe, _, _ = self.protein_protein(mobile_coords=mob)
        protein_term = pv + pe
        energies = np.empty(len(conformers))
        for k, lig in enumerate(conformers):
            lv, le, iv, ie, dih, _, _ = self.ligand_terms(lig, mobile_coords=mob)
            energies[k] = protein_term + lv + le + min(iv + ie + dih, self.ligand_cap)
        shifted = -beta * (energies - energies.min())
        w = np.exp(shifted)
        w /= w.sum()
        return float(np.sum(w * energies)), energies, w

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _place(coords: np.ndarray, R: Optional[np.ndarray],
               t: Optional[np.ndarray]) -> np.ndarray:
        if R is None and t is None:
            return coords
        out = coords if R is None else coords @ np.asarray(R, float).T
        if t is not None:
            out = out + np.asarray(t, float)
        return np.ascontiguousarray(out)

    def describe(self) -> str:
        lines = [f"energy: Villegas et al. 2023 section 2.3",
                 f"  fixed  {self.fixed.name}: {len(self.fixed)} atoms",
                 f"  mobile {self.mobile.name}: {len(self.mobile)} atoms",
                 f"  ligand {self.ligand.name}: {len(self.ligand)} atoms, "
                 f"{len(self.ligand.dihedral_terms)} dihedral terms, "
                 f"{len(self._excluded)} excluded pairs, "
                 f"{len(self._pairs_14)} 1-4 pairs"]
        for a in self.assumptions:
            lines.append(f"  {a}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# enumerating the PROTAC's dihedrals
# --------------------------------------------------------------------------


def proper_dihedrals(bonds: Sequence[Tuple[int, int]], n_atoms: int
                     ) -> List[Tuple[int, int, int, int]]:
    """Every proper dihedral a-b-c-d implied by the connectivity.

    One torsion per central bond per pair of substituents, which is what CHARMM
    sums over.  Ring bonds are included: they cannot rotate, so their
    contribution is constant, but leaving them out would shift the total.
    """
    adj: Dict[int, List[int]] = {i: [] for i in range(n_atoms)}
    for i, j in bonds:
        adj[i].append(j); adj[j].append(i)
    out = []
    for b, c in bonds:
        for a in adj[b]:
            if a == c:
                continue
            for d in adj[c]:
                if d in (b, a):
                    continue
                out.append((a, b, c, d))
    return out


def ligand_dihedral_terms(bonds: Sequence[Tuple[int, int]], n_atoms: int,
                          types: Sequence[str], table
                          ) -> Tuple[List[Tuple[int, int, int, int, float, int, float]],
                                     List[Tuple[int, int, int, int]]]:
    """Match the PROTAC's dihedrals against a parameter table.

    Returns the matched terms and the quadruples with no parameter.  An
    unmatched torsion is handed back rather than silently dropped: a missing
    dihedral is a hole in the force field, and the caller should say so.
    """
    terms, missing = [], []
    for a, b, c, d in proper_dihedrals(bonds, n_atoms):
        hits = table.lookup(types[a], types[b], types[c], types[d])
        if not hits:
            missing.append((a, b, c, d))
            continue
        for k, n, delta in hits:
            terms.append((a, b, c, d, k, n, delta))
    return terms, missing

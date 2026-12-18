"""Turn a crystal structure into something an all-atom force field can score.

The published protocol scores with CHARMM22, which is an all-atom force field,
so every hydrogen has to be there.  Layers one and two of this pipeline work on
heavy atoms only, which is correct for them, since cyclic coordinate descent
moves torsions and a terminal hydrogen rides along inside a rigid fragment
without changing anything.  The energy is different: a backbone amide hydrogen
carries +0.31 e in CHARMM22 and sits well inside the 8 Angstrom cutoff, so
leaving it out is not a small approximation.

In the paper this preparation was done in Maestro: missing side chains built,
hydrogens added, the hydrogen bonding network optimised, and protonation states
decided in the presence of the ligand.  Two of those four steps need judgement
that no code here reproduces, so there are two routes:

  * **Preferred.** Hand in a prepared structure and its CHARMM PSF, from
    CHARMM-GUI's PDB Reader or from Maestro.  The PSF settles every atom type,
    every charge, each terminal patch and each histidine tautomer, so nothing is
    guessed.  ``charmm_params.ParameterSet.assign_psf`` reads it directly.
  * **Fallback, used when no PSF is to hand.** Complete any missing side chain
    with ideal geometry in an extended rotamer, then add hydrogens with OpenMM
    against ``charmm36.xml``.  Every atom built this way is recorded in
    ``PreparedBody.built`` and must be reported, because a side chain with no
    experimental density is a guess whichever program makes it.

Neither route moves an observed heavy atom.  That is asserted, not assumed.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# PDB names that differ from CHARMM's
PDB_TO_CHARMM_RESIDUE = {"HIS": "HSD"}          # neutral, delta-protonated default
PDB_TO_CHARMM_ATOM = {
    ("ILE", "CD1"): "CD",
}

# Terminal oxygens live on a patch (CTER), not on the base residue template, so
# they are neither missing from a residue nor an unknown name.  OXT is the PDB
# spelling and OT1/OT2 are CHARMM's; all three are left alone here and handled
# by whatever applies the terminal patch, OpenMM or the PSF.
TERMINAL_OXYGENS = {"OXT", "OT1", "OT2"}

# Acyclic side chains, built outward: atom, three references, bond, angle, torsion.
# Lengths in Angstrom and angles in degrees, from standard amino acid geometry.
# A torsion of 180 degrees gives the extended rotamer, which is the honest choice
# for a side chain the crystal did not resolve.
SIDECHAIN_BUILD: Dict[str, List[Tuple[str, str, str, str, float, float, float]]] = {
    "ALA": [("CB", "CA", "N", "C", 1.521, 110.5, -122.5)],
    "SER": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("OG", "CB", "CA", "N", 1.417, 111.1, 180.0)],
    "CYS": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("SG", "CB", "CA", "N", 1.808, 114.0, 180.0)],
    "THR": [("CB", "CA", "N", "C", 1.540, 110.5, -122.5),
            ("OG1", "CB", "CA", "N", 1.433, 109.6, 180.0),
            ("CG2", "CB", "CA", "N", 1.521, 110.5, -60.0)],
    "VAL": [("CB", "CA", "N", "C", 1.540, 110.5, -122.5),
            ("CG1", "CB", "CA", "N", 1.521, 110.5, 180.0),
            ("CG2", "CB", "CA", "N", 1.521, 110.5, -60.0)],
    "LEU": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.530, 116.3, 180.0),
            ("CD1", "CG", "CB", "CA", 1.521, 110.7, 180.0),
            ("CD2", "CG", "CB", "CA", 1.521, 110.7, -60.0)],
    "ILE": [("CB", "CA", "N", "C", 1.540, 110.5, -122.5),
            ("CG1", "CB", "CA", "N", 1.530, 110.4, 180.0),
            ("CG2", "CB", "CA", "N", 1.521, 110.5, -60.0),
            ("CD", "CG1", "CB", "CA", 1.521, 113.8, 180.0)],
    "MET": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.520, 114.1, 180.0),
            ("SD", "CG", "CB", "CA", 1.803, 112.7, 180.0),
            ("CE", "SD", "CG", "CB", 1.791, 100.9, 180.0)],
    "ASP": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.516, 112.6, 180.0),
            ("OD1", "CG", "CB", "CA", 1.249, 118.4, 30.0),
            ("OD2", "CG", "CB", "CA", 1.249, 118.4, 210.0)],
    "ASN": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.516, 112.6, 180.0),
            ("OD1", "CG", "CB", "CA", 1.231, 120.8, 30.0),
            ("ND2", "CG", "CB", "CA", 1.328, 116.4, 210.0)],
    "GLU": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.520, 114.1, 180.0),
            ("CD", "CG", "CB", "CA", 1.516, 112.6, 180.0),
            ("OE1", "CD", "CG", "CB", 1.249, 118.4, 30.0),
            ("OE2", "CD", "CG", "CB", 1.249, 118.4, 210.0)],
    "GLN": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.520, 114.1, 180.0),
            ("CD", "CG", "CB", "CA", 1.516, 112.6, 180.0),
            ("OE1", "CD", "CG", "CB", 1.231, 120.8, 30.0),
            ("NE2", "CD", "CG", "CB", 1.328, 116.4, 210.0)],
    "LYS": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.520, 114.1, 180.0),
            ("CD", "CG", "CB", "CA", 1.520, 111.3, 180.0),
            ("CE", "CD", "CG", "CB", 1.520, 111.3, 180.0),
            ("NZ", "CE", "CD", "CG", 1.489, 111.9, 180.0)],
    "ARG": [("CB", "CA", "N", "C", 1.530, 110.5, -122.5),
            ("CG", "CB", "CA", "N", 1.520, 114.1, 180.0),
            ("CD", "CG", "CB", "CA", 1.520, 111.3, 180.0),
            ("NE", "CD", "CG", "CB", 1.460, 112.0, 180.0),
            ("CZ", "NE", "CD", "CG", 1.329, 124.2, 180.0),
            ("NH1", "CZ", "NE", "CD", 1.326, 120.0, 0.0),
            ("NH2", "CZ", "NE", "CD", 1.326, 120.0, 180.0)],
}

# Ring side chains.  A ring cannot be built by walking a chain outward the way
# an acyclic side chain can, because the last atom has to close back onto the
# first.  But the ring itself is a rigid planar unit with standard geometry, so
# once CB is in place the whole ring follows from two rotamer choices: chi1,
# which aims CB at CG, and chi2, which turns the ring about the CB-CG axis.
# Both are free, so they are recorded as built like any other guess.
#
# Each entry: atom, three references, bond, angle, torsion.  A torsion given as
# the string "chi1" or "chi2" is substituted, and "chi2+180" means that plus a
# half turn.  Values are standard amino acid geometry.
RING_BUILD: Dict[str, List[Tuple[str, str, str, str, float, float, object]]] = {
    "PHE": [("CG",  "CB", "CA", "N",  1.502, 113.8, "chi1"),
            ("CD1", "CG", "CB", "CA", 1.384, 120.7, "chi2"),
            ("CD2", "CG", "CB", "CA", 1.384, 120.7, "chi2+180"),
            ("CE1", "CD1", "CG", "CB", 1.382, 120.7, 180.0),
            ("CE2", "CD2", "CG", "CB", 1.382, 120.7, 180.0),
            ("CZ",  "CE1", "CD1", "CG", 1.382, 120.0, 0.0)],
    "TYR": [("CG",  "CB", "CA", "N",  1.512, 113.8, "chi1"),
            ("CD1", "CG", "CB", "CA", 1.389, 120.8, "chi2"),
            ("CD2", "CG", "CB", "CA", 1.389, 120.8, "chi2+180"),
            ("CE1", "CD1", "CG", "CB", 1.382, 121.1, 180.0),
            ("CE2", "CD2", "CG", "CB", 1.382, 121.1, 180.0),
            ("CZ",  "CE1", "CD1", "CG", 1.378, 119.6, 0.0),
            ("OH",  "CZ", "CE1", "CD1", 1.376, 119.9, 180.0)],
    "HSD": [("CG",  "CB", "CA", "N",  1.497, 113.8, "chi1"),
            ("ND1", "CG", "CB", "CA", 1.378, 122.7, "chi2"),
            ("CD2", "CG", "CB", "CA", 1.354, 131.0, "chi2+180"),
            ("CE1", "ND1", "CG", "CB", 1.321, 108.9, 180.0),
            ("NE2", "CD2", "CG", "CB", 1.374, 107.2, 180.0)],
    "TRP": [("CG",  "CB", "CA", "N",  1.498, 113.6, "chi1"),
            ("CD1", "CG", "CB", "CA", 1.365, 126.9, "chi2"),
            ("CD2", "CG", "CB", "CA", 1.433, 126.7, "chi2+180"),
            ("NE1", "CD1", "CG", "CB", 1.375, 110.2, 180.0),
            ("CE2", "CD2", "CG", "CB", 1.409, 107.2, 180.0),
            ("CE3", "CD2", "CG", "CB", 1.398, 133.9, 0.0),
            ("CZ2", "CE2", "CD2", "CG", 1.394, 118.6, 180.0),
            ("CZ3", "CE3", "CD2", "CG", 1.382, 118.6, 180.0),
            ("CH2", "CZ2", "CE2", "CD2", 1.368, 117.5, 0.0)],
}
RING_BUILD["HSE"] = RING_BUILD["HSD"]
RING_BUILD["HSP"] = RING_BUILD["HSD"]
RING_BUILD["HIS"] = RING_BUILD["HSD"]
# CB itself may also be absent, so each ring recipe can start one atom earlier.
for _rn in list(RING_BUILD):
    if RING_BUILD[_rn][0][0] != "CB":
        RING_BUILD[_rn] = [("CB", "CA", "N", "C", 1.530, 110.5, -122.5)] \
            + RING_BUILD[_rn]

# Common rotamers, degrees.  Any choice here is a guess with no density behind
# it, so the value matters less than recording that it was made.
RING_CHI = {"chi1": -65.0, "chi2": 90.0}

# Proline is the exception: its ring closes back onto the backbone nitrogen, so
# building CG and CD outward would leave the closure strained by however much
# the ideal geometry misses.  Refused rather than built.
RING_SIDECHAINS = {"PHE", "TYR", "TRP", "HIS", "HSD", "HSE", "HSP", "PRO"}
UNBUILDABLE_RINGS = {"PRO"}

# Which side chain atoms each ring residue should have.  Used to report a gap in
# a residue that cannot be built, so proline needs an entry even though it has
# no build recipe.
RING_ATOMS: Dict[str, List[str]] = {
    rn: [step[0] for step in rec] for rn, rec in RING_BUILD.items()}
RING_ATOMS["PRO"] = ["CB", "CG", "CD"]


class PreparationError(RuntimeError):
    """Raised when a structure cannot be prepared without guessing too much."""


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------


def place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray,
               bond: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    """Position a fourth atom from three references and internal coordinates.

    ``bond`` is the c-to-new distance, ``angle_deg`` the b-c-new angle and
    ``torsion_deg`` the a-b-c-new dihedral.  This is the standard natural
    extension reference frame construction, and ``verify_placement`` below
    checks that measuring the result back gives the inputs.
    """
    ang, tor = math.radians(angle_deg), math.radians(torsion_deg)
    bc = np.asarray(c, float) - np.asarray(b, float)
    bc /= np.linalg.norm(bc)
    ab = np.asarray(b, float) - np.asarray(a, float)
    n = np.cross(ab, bc)
    nn = np.linalg.norm(n)
    if nn < 1e-8:                      # a, b, c collinear: any perpendicular will do
        helper = np.array([1.0, 0.0, 0.0])
        if abs(bc @ helper) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        n = np.cross(bc, helper)
        nn = np.linalg.norm(n)
    n /= nn
    m = np.cross(n, bc)
    local = np.array([-bond * math.cos(ang),
                      bond * math.cos(tor) * math.sin(ang),
                      bond * math.sin(tor) * math.sin(ang)])
    return np.asarray(c, float) + local[0] * bc + local[1] * m + local[2] * n


def measure(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
            ) -> Tuple[float, float, float]:
    """Bond, angle and torsion of a placed atom, for checking ``place_atom``."""
    bond = float(np.linalg.norm(d - c))
    v1, v2 = b - c, d - c
    angle = math.degrees(math.acos(
        float(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))))
    b0, b1, b2 = a - b, c - b, d - c
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    torsion = math.degrees(math.atan2(float(np.cross(b1n, v) @ w), float(v @ w)))
    return bond, angle, torsion


# --------------------------------------------------------------------------
# PDB records
# --------------------------------------------------------------------------


@dataclass
class Atom:
    """One atom.  ``resid`` keeps the raw five columns of the PDB record.

    Columns 23 to 27 hold a four character residue sequence number and then a
    one character insertion code.  Keeping the slice verbatim and writing it
    back verbatim is the only safe handling: re-justifying a stripped ``"47"``
    into five columns turns it into residue 4 with insertion code 7, which is a
    different residue and a silent one, since every file still parses.
    """

    name: str
    resname: str
    chain: str
    resid: str
    xyz: np.ndarray
    element: str = ""
    built: bool = False

    @property
    def resid_label(self) -> str:
        return self.resid.strip()


@dataclass
class PreparedBody:
    """A protein body with complete heavy atoms, and a record of what was added."""

    atoms: List[Atom] = field(default_factory=list)
    built: List[str] = field(default_factory=list)
    refused: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # residues that end a continuous stretch of backbone, as (chain, resid,
    # resname).  A crystal chain with an unresolved loop is two stretches, and
    # each needs its own pair of terminal patches, so the written file separates
    # them with TER.  Without that a mid-chain stretch end carries a terminal
    # oxygen that no residue template allows there.
    segment_ends: List[Tuple[str, str, str]] = field(default_factory=list)

    @property
    def coords(self) -> np.ndarray:
        return np.array([a.xyz for a in self.atoms], float)

    def residue_atoms(self) -> List[Tuple[str, str]]:
        return [(a.resname, a.name) for a in self.atoms]

    def write_pdb(self, path: str) -> None:
        """Write the body, with TER after every backbone stretch.

        The TER matters: it is what tells a reader that the next residue starts
        a new chain rather than continuing this one, which in turn is what lets
        a force field apply terminal patches at an unresolved loop.
        """
        ends = set(self.segment_ends)
        serial = 0
        with open(path, "w") as f:
            for k, a in enumerate(self.atoms):
                serial += 1
                name = a.name if len(a.name) >= 4 else f" {a.name:<3s}"
                el = a.element or a.name[0]
                # columns: name 13-16, altLoc 17, resName 18-20, chain 22,
                # resSeq+iCode 23-27 written verbatim, coordinates from 31
                resid = f"{a.resid:>5s}" if len(a.resid) != 5 else a.resid
                f.write(f"ATOM  {serial:5d} {name:<4s} {a.resname:>3s} {a.chain}"
                        f"{resid}   {a.xyz[0]:8.3f}{a.xyz[1]:8.3f}"
                        f"{a.xyz[2]:8.3f}  1.00  0.00          {el:>2s}\n")
                key = (a.chain, a.resid, a.resname)
                nxt = self.atoms[k + 1] if k + 1 < len(self.atoms) else None
                last_of_residue = nxt is None or (
                    nxt.chain, nxt.resid, nxt.resname) != key
                if last_of_residue and key in ends:
                    serial += 1
                    f.write(f"TER   {serial:5d}      {a.resname:>3s} {a.chain}"
                            f"{resid}\n")
            f.write("END\n")


def read_pdb_body(path: str, chains: Sequence[str], model: int = 1,
                  rename: bool = True) -> PreparedBody:
    """Read ATOM records for the given chains, optionally renaming to CHARMM.

    HETATM is skipped, so the ligand and the waters are left out: the ligand is
    the spec's business and scoring it twice would be wrong.
    """
    want = set(chains)
    body = PreparedBody()
    current = 1
    for line in open(path):
        if line.startswith("MODEL"):
            try:
                current = int(line[10:14])
            except ValueError:
                current += 1
        elif line.startswith("ENDMDL"):
            if current >= model:
                break
        elif line.startswith("ATOM") and current == model:
            if line[21] not in want or line[16] not in (" ", "A"):
                continue
            name = line[12:16].strip().upper()
            resname = line[17:20].strip().upper()
            element = line[76:78].strip() or name[0]
            if rename:
                name = PDB_TO_CHARMM_ATOM.get((resname, name),
                       PDB_TO_CHARMM_ATOM.get(("*", name), name))
                resname = PDB_TO_CHARMM_RESIDUE.get(resname, resname)
            body.atoms.append(Atom(name, resname, line[21], line[22:27],
                                   np.array([float(line[30:38]), float(line[38:46]),
                                             float(line[46:54])]), element))
    if not body.atoms:
        raise PreparationError(f"no ATOM records for chains {','.join(chains)} in {path}")
    return body


# --------------------------------------------------------------------------
# side chain completion
# --------------------------------------------------------------------------


def complete_side_chains(body: PreparedBody) -> PreparedBody:
    """Build missing heavy side chain atoms in an extended rotamer.

    Only acyclic side chains are built.  A residue whose ring is incomplete is
    refused and listed, since rebuilding part of a ring by walking a chain
    outward would put atoms in places no rotamer library would allow.

    Every observed atom is left exactly where it was.  The caller should report
    ``body.built``: these positions carry no experimental density and are a
    plausible rotamer rather than a measurement.
    """
    # group atoms by residue, preserving order
    order: List[Tuple[str, str, str]] = []
    byres: Dict[Tuple[str, str, str], Dict[str, Atom]] = {}
    for a in body.atoms:
        key = (a.chain, a.resid, a.resname)
        if key not in byres:
            byres[key] = {}
            order.append(key)
        byres[key][a.name] = a

    for key in order:
        chain, resid, resname = key
        present = byres[key]
        recipe = SIDECHAIN_BUILD.get(resname)
        if recipe is None:
            ring = RING_BUILD.get(resname)
            if ring is not None and resname not in UNBUILDABLE_RINGS:
                _build_ring(body, key, present, ring)
            elif resname in UNBUILDABLE_RINGS:
                gap = sorted(set(RING_ATOMS.get(resname, ())) - set(present))
                if gap:
                    body.refused.append(
                        f"{chain} {resname}{resid.strip()}: ring closes onto the "
                        f"backbone, missing {gap} not built")
            continue
        for name, r1, r2, r3, bond, angle, torsion in recipe:
            if name in present:
                continue
            refs = [present.get(r1), present.get(r2), present.get(r3)]
            if any(r is None for r in refs):
                body.refused.append(
                    f"{chain} {resname}{resid.strip()} {name}: reference atom "
                    f"missing ({r1}, {r2}, {r3})")
                continue
            xyz = place_atom(refs[2].xyz, refs[1].xyz, refs[0].xyz,
                             bond, angle, torsion)
            new = Atom(name, resname, chain, resid, xyz,
                       "S" if name.startswith("S") else name[0], built=True)
            present[name] = new
            body.built.append(f"{chain} {resname}{resid.strip()} {name}")

    # rebuild the flat atom list, keeping residues in their original order and
    # each residue's atoms in the order the build recipe implies
    rebuilt: List[Atom] = []
    for key in order:
        present = byres[key]
        recipe = SIDECHAIN_BUILD.get(key[2], [])
        wanted = ["N", "CA", "C", "O", "OT1", "OT2", "OXT"] + [r[0] for r in recipe]
        seen = set()
        for nm in wanted:
            if nm in present and nm not in seen:
                rebuilt.append(present[nm]); seen.add(nm)
        for nm, a in present.items():
            if nm not in seen:
                rebuilt.append(a); seen.add(nm)
    body.atoms = rebuilt
    if body.built:
        body.notes.append(
            f"{len(body.built)} heavy side chain atom(s) built in an extended "
            "rotamer; these had no density in the crystal")
    if body.refused:
        body.notes.append(f"{len(body.refused)} atom(s) could not be built")
    return body


def _build_ring(body: PreparedBody, key: Tuple[str, str, str],
                present: Dict[str, "Atom"],
                recipe: List[Tuple[str, str, str, str, float, float, object]]
                ) -> None:
    """Build a missing aromatic side chain ring from CB outwards.

    Every ring residue seen in the benchmark structures was missing its whole
    ring from CG outwards with CB resolved, which is the tractable case: the
    ring is rigid and planar, so only chi1 and chi2 are free, and both are
    recorded as guesses.
    """
    chain, resid, resname = key
    for name, r1, r2, r3, bond, angle, torsion in recipe:
        if name in present:
            continue
        refs = [present.get(r1), present.get(r2), present.get(r3)]
        if any(r is None for r in refs):
            body.refused.append(
                f"{chain} {resname}{resid.strip()} {name}: reference atom "
                f"missing ({r1}, {r2}, {r3})")
            continue
        if isinstance(torsion, str):
            tor = (RING_CHI["chi2"] + 180.0 if torsion == "chi2+180"
                   else RING_CHI[torsion])
        else:
            tor = float(torsion)
        xyz = place_atom(refs[2].xyz, refs[1].xyz, refs[0].xyz, bond, angle, tor)
        present[name] = Atom(name, resname, chain, resid, xyz,
                             "N" if name.startswith("N") else
                             "O" if name.startswith("O") else "C", built=True)
        body.built.append(f"{chain} {resname}{resid.strip()} {name} (ring)")


def cap_termini(body: PreparedBody, break_distance: float = 2.0) -> PreparedBody:
    """Add the second carboxylate oxygen at the end of every chain segment.

    A crystal structure often ends a chain at the last ordered residue with no
    OXT, and it can break in the middle where residues were never resolved.  In
    both cases the residue before the gap has a bare backbone carbonyl, and an
    all-atom force field cannot tell that from a residue whose neighbour is
    simply absent from the file.  Adding OXT states the obvious: this is where
    the chain stops.

    A segment boundary is a consecutive pair whose C to N distance exceeds
    ``break_distance``, which also catches the residue numbering gaps that come
    from disordered loops.
    """
    order: List[Tuple[str, str, str]] = []
    byres: Dict[Tuple[str, str, str], Dict[str, Atom]] = {}
    for a in body.atoms:
        key = (a.chain, a.resid, a.resname)
        if key not in byres:
            byres[key] = {}; order.append(key)
        byres[key][a.name] = a

    ends: List[Tuple[str, str, str]] = []
    for k, key in enumerate(order):
        nxt = order[k + 1] if k + 1 < len(order) else None
        if nxt is None or nxt[0] != key[0]:
            ends.append(key); continue
        c_here, n_next = byres[key].get("C"), byres[nxt].get("N")
        if c_here is None or n_next is None:
            ends.append(key); continue
        if float(np.linalg.norm(c_here.xyz - n_next.xyz)) > break_distance:
            ends.append(key)

    added = []
    for key in ends:
        present = byres[key]
        if any(n in present for n in TERMINAL_OXYGENS):
            continue
        need = [present.get(n) for n in ("N", "CA", "C", "O")]
        if any(x is None for x in need):
            body.refused.append(
                f"{key[0]} {key[2]}{key[1].strip()} OXT: backbone incomplete")
            continue
        n_at, ca, c_at, o_at = need
        # place OXT anti to the existing carbonyl oxygen about the CA-C axis
        _, _, tor_o = measure(n_at.xyz, ca.xyz, c_at.xyz, o_at.xyz)
        xyz = place_atom(n_at.xyz, ca.xyz, c_at.xyz, 1.250, 118.5, tor_o + 180.0)
        present["OXT"] = Atom("OXT", key[2], key[0], key[1], xyz, "O", built=True)
        added.append(f"{key[0]} {key[2]}{key[1].strip()} OXT")

    body.segment_ends = list(ends)
    if added:
        body.built.extend(added)
        body.notes.append(f"{len(added)} terminal OXT added at "
                          f"{len(ends)} chain segment end(s)")
    # rebuild the flat list in residue order, OXT straight after O
    rebuilt: List[Atom] = []
    for key in order:
        present = byres[key]
        recipe = SIDECHAIN_BUILD.get(key[2], [])
        wanted = ["N", "CA", "C", "O", "OXT"] + [r[0] for r in recipe]
        seen = set()
        for nm in wanted:
            if nm in present and nm not in seen:
                rebuilt.append(present[nm]); seen.add(nm)
        for nm, a in present.items():
            if nm not in seen:
                rebuilt.append(a); seen.add(nm)
    body.atoms = rebuilt
    return body


def check_against_topology(body: PreparedBody, residues) -> Dict[str, List[str]]:
    """Compare a body's atoms with a residue topology and report both gaps.

    ``residues`` is a ``charmm_params.ResidueLibrary``.  Heavy atoms the topology
    expects and the structure lacks block an all-atom score; atoms the structure
    has and the topology does not mean a naming mismatch.
    """
    lib = residues.residues
    missing, extra, unknown = [], [], []
    order, byres = [], {}
    for a in body.atoms:
        key = (a.chain, a.resid, a.resname)
        if key not in byres:
            byres[key] = set(); order.append(key)
        byres[key].add(a.name)
    for chain, resid, resname in order:
        entry = lib.get(resname)
        if entry is None:
            unknown.append(f"{chain} {resname}{resid.strip()}")
            continue
        want_heavy = {n for n in entry if not n.startswith("H")} - TERMINAL_OXYGENS
        have = byres[(chain, resid, resname)]
        for n in sorted(want_heavy - have):
            missing.append(f"{chain} {resname}{resid.strip()} {n}")
        for n in sorted(have - set(entry) - TERMINAL_OXYGENS):
            extra.append(f"{chain} {resname}{resid.strip()} {n}")
    return {"missing_heavy": missing, "unknown_atoms": extra,
            "unknown_residues": unknown}


# --------------------------------------------------------------------------
# protonation
# --------------------------------------------------------------------------


@dataclass
class ProtonatedBody:
    """Hydrogen-complete coordinates with CHARMM charges and Lennard-Jones."""

    coords: np.ndarray
    charge: np.ndarray
    eps: np.ndarray
    rmin2: np.ndarray
    names: List[str]
    resnames: List[str]
    heavy_mask: np.ndarray
    notes: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.coords)


def charmm_lj_from_system(system) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-atom charge, well depth and Rmin/2 out of an OpenMM System.

    OpenMM does not store CHARMM's Lennard-Jones per atom.  It carries one
    ``type`` index per particle and a pair of tabulated functions, so the energy
    reads ``acoef(type1,type2)/r^12 - bcoef(type1,type2)/r^6``.  That is how it
    accommodates NBFIX, where a particular pair of types overrides the usual
    combination.  The per particle sigma and epsilon on the plain
    ``NonbondedForce`` are placeholders, zero and one nanometre, so reading them
    gives a force field with no van der Waals at all.

    Matching against the standard form

        E = eps [ (Rmin/r)^12 - 2 (Rmin/r)^6 ] = eps Rmin^12 / r^12
                                                 - 2 eps Rmin^6 / r^6

    gives A = eps Rmin^12 and B = 2 eps Rmin^6, so the diagonal of the tables
    inverts to eps = B^2 / 4A and Rmin = (2A/B)^(1/6).  Charges still come from
    the ``NonbondedForce``, where they are real.
    """
    import openmm
    import openmm.unit as unit

    n = system.getNumParticles()
    charge = np.zeros(n)
    nbf = None
    cnb = None
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if isinstance(f, openmm.NonbondedForce) and nbf is None:
            nbf = f
        elif isinstance(f, openmm.CustomNonbondedForce) and cnb is None:
            names = [f.getPerParticleParameterName(j)
                     for j in range(f.getNumPerParticleParameters())]
            if names == ["type"]:
                cnb = f
    if nbf is None:
        raise PreparationError("no NonbondedForce in the system, so no charges")
    for k in range(nbf.getNumParticles()):
        charge[k] = nbf.getParticleParameters(k)[0].value_in_unit(
            unit.elementary_charge)
    if cnb is None:
        raise PreparationError(
            "no tabulated CustomNonbondedForce: this force field does not store "
            "Lennard-Jones the way charmm36.xml does")

    tables = {}
    for j in range(cnb.getNumTabulatedFunctions()):
        name = cnb.getTabulatedFunctionName(j)
        fn = cnb.getTabulatedFunction(j)
        values, xsize, ysize = fn.getFunctionParameters()[0:3] if False else (None, 0, 0)
        params = fn.getFunctionParameters()
        # Discrete2DFunction: (xsize, ysize, values)
        xsize, ysize, values = int(params[0]), int(params[1]), np.array(params[2])
        tables[name] = values.reshape(ysize, xsize)
    if not {"acoef", "bcoef"} <= set(tables):
        raise PreparationError(
            f"expected acoef and bcoef tables, found {sorted(tables)}")
    A, B = tables["acoef"], tables["bcoef"]
    types = np.array([int(cnb.getParticleParameters(k)[0]) for k in range(n)])

    # diagonal of the tables, in OpenMM's kJ/mol and nm, then converted
    a_ii = np.array([A[t, t] for t in types])
    b_ii = np.array([B[t, t] for t in types])
    eps = np.zeros(n); rmin2 = np.zeros(n)
    good = (a_ii > 0) & (b_ii > 0)
    eps[good] = b_ii[good] ** 2 / (4.0 * a_ii[good]) * _KJ_TO_KCAL_LOCAL
    rmin2[good] = (2.0 * a_ii[good] / b_ii[good]) ** (1.0 / 6.0) * 10.0 / 2.0
    return charge, eps, rmin2


_KJ_TO_KCAL_LOCAL = 1.0 / 4.184


def protonate_with_openmm(pdb_path: str, ffxml: str = "charmm36.xml"
                          ) -> ProtonatedBody:
    """Add hydrogens and read back per-atom charges and Lennard-Jones.

    Parameters come out of the created ``System`` rather than from a residue
    lookup of our own, so terminal patches, histidine tautomers and every atom
    name are OpenMM's business and not a table here that could drift.  Requires
    every heavy atom to be present, which is what ``complete_side_chains`` is
    for.
    """
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    pdb = app.PDBFile(pdb_path)
    ff = app.ForceField(ffxml)
    modeller = app.Modeller(pdb.topology, pdb.positions)
    heavy_before = np.array([a.element is not None and a.element.symbol != "H"
                             for a in pdb.topology.atoms()])
    try:
        modeller.addHydrogens(ff)
    except Exception as exc:                               # noqa: BLE001
        raise PreparationError(
            "OpenMM could not add hydrogens: " + str(exc).split("For more")[0].strip()
            + "  Hand in a CHARMM PSF from CHARMM-GUI or Maestro instead, which "
              "needs none of this matching.") from exc
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff)

    n = system.getNumParticles()
    charge, eps, rmin2 = charmm_lj_from_system(system)
    if len(charge) != n:
        raise PreparationError(
            f"read {len(charge)} parameter sets for {n} particles")

    pos = np.array(modeller.positions.value_in_unit(unit.angstrom))
    atoms = list(modeller.topology.atoms())
    heavy = np.array([a.element is None or a.element.symbol != "H" for a in atoms])
    return ProtonatedBody(
        pos, charge, eps, rmin2,
        [a.name for a in atoms], [a.residue.name for a in atoms], heavy,
        notes=[f"hydrogens added by OpenMM against {ffxml}: "
               f"{int(heavy_before.sum())} heavy atoms in, {n} atoms out",
               f"{ffxml} stands in for CHARMM22: protein charges are the CHARMM22 "
               "values, CT1 and HB1 differ in Lennard-Jones radius"])


# Standard bond lengths to hydrogen, Angstrom
H_BOND_LENGTH = {"C": 1.090, "N": 1.010, "O": 0.960, "S": 1.340, "P": 1.410}
_TETRA = math.radians(109.4712)
_TRIG = math.radians(120.0)


def add_ligand_hydrogens(heavy_coords: np.ndarray, heavy_names: Sequence[str],
                         all_names: Sequence[str],
                         bonds_by_name: Sequence[Tuple[str, str]],
                         elements: Dict[str, str]
                         ) -> Tuple[np.ndarray, List[str], List[str]]:
    """Place a ligand's hydrogens onto its crystal heavy atoms.

    A crystal structure at PROTAC resolution has no hydrogens, and the spec of
    layers one and two is heavy-atom only, which is correct for a torsion
    search.  An all-atom force field needs them, and their positions are
    determined by the heavy atoms rather than free: a hydrogen completes the
    coordination of its parent.

    The coordination is read off the topology, counting the parent's heavy
    neighbours plus its hydrogens, and the hydrogens are placed to complete
    tetrahedral, trigonal or linear geometry at the standard bond length.  For
    a methyl the azimuth is arbitrary, as it is physically, and a staggered
    choice is taken.

    Returns the extended coordinates, the extended name list, and a list of
    notes about anything it could not place from geometry alone.
    """
    heavy_coords = np.asarray(heavy_coords, float)
    pos = {n.upper(): heavy_coords[k] for k, n in enumerate(heavy_names)}
    adj: Dict[str, List[str]] = {n.upper(): [] for n in all_names}
    for a, b in bonds_by_name:
        a, b = a.upper(), b.upper()
        if a in adj and b in adj:
            adj[a].append(b); adj[b].append(a)

    def is_h(n):
        return elements.get(n.upper(), n.upper()[:1]) == "H"

    notes: List[str] = []
    placed_names: List[str] = []
    placed_xyz: List[np.ndarray] = []

    for parent in [n.upper() for n in heavy_names]:
        hyd = [n for n in adj[parent] if is_h(n)]
        if not hyd:
            continue
        heavy_nb = [n for n in adj[parent] if not is_h(n) and n in pos]
        el = elements.get(parent, parent[:1])
        d = H_BOND_LENGTH.get(el, 1.09)
        p = pos[parent]
        u = [(pos[n] - p) / np.linalg.norm(pos[n] - p) for n in heavy_nb]
        total = len(heavy_nb) + len(hyd)
        if total >= 4:
            angle = _TETRA
        elif total == 3:
            angle = _TRIG
        else:
            angle = math.pi

        dirs: List[np.ndarray] = []
        if len(u) == 0:
            notes.append(f"{parent}: no heavy neighbour, hydrogens placed on an "
                         "arbitrary axis")
            base = np.array([1.0, 0.0, 0.0])
            dirs = [base] * len(hyd)
        elif len(hyd) == 1:
            s = sum(u)
            ns = np.linalg.norm(s)
            dirs = [(-s / ns) if ns > 1e-8 else _perp(u[0])]
        elif len(u) >= 2 and len(hyd) == 2:
            s = sum(u); ns = np.linalg.norm(s)
            bis = (-s / ns) if ns > 1e-8 else _perp(u[0])
            perp = np.cross(u[0], u[1])
            npp = np.linalg.norm(perp)
            perp = perp / npp if npp > 1e-8 else _perp(bis)
            half = angle / 2.0
            dirs = [bis * math.cos(half) + perp * math.sin(half),
                    bis * math.cos(half) - perp * math.sin(half)]
        else:
            # one heavy neighbour and two or three hydrogens: build a frame
            axis = -u[0]
            ref = _reference_perp(p, pos[heavy_nb[0]], adj, pos, is_h)
            perp = ref - (ref @ axis) * axis
            npv = np.linalg.norm(perp)
            perp = perp / npv if npv > 1e-8 else _perp(axis)
            second = np.cross(axis, perp)
            theta = math.pi - angle
            for k in range(len(hyd)):
                phi = 2.0 * math.pi * k / len(hyd)
                dirs.append(axis * math.cos(theta)
                            + (perp * math.cos(phi) + second * math.sin(phi))
                            * math.sin(theta))
        for name, direction in zip(hyd, dirs):
            nd = np.linalg.norm(direction)
            direction = direction / nd if nd > 1e-8 else np.array([1.0, 0.0, 0.0])
            placed_names.append(name)
            placed_xyz.append(p + d * direction)

    missing = [n.upper() for n in all_names
               if is_h(n) and n.upper() not in set(placed_names)]
    if missing:
        notes.append(f"{len(missing)} hydrogen(s) had no placeable parent: "
                     + ", ".join(missing[:8]))
    coords = np.vstack([heavy_coords, np.array(placed_xyz)]) if placed_xyz \
        else heavy_coords
    names = [n.upper() for n in heavy_names] + placed_names
    return coords, names, notes


def _perp(v: np.ndarray) -> np.ndarray:
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(v @ helper)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    out = np.cross(v, helper)
    return out / np.linalg.norm(out)


def _reference_perp(p: np.ndarray, neighbour: np.ndarray,
                    adj: Dict[str, List[str]], pos: Dict[str, np.ndarray],
                    is_h) -> np.ndarray:
    """A direction off the parent-neighbour axis, for a methyl's azimuth."""
    for nn, xyz in pos.items():
        if np.allclose(xyz, neighbour) or np.allclose(xyz, p):
            continue
        v = xyz - neighbour
        if np.linalg.norm(v) > 1e-6:
            return v
    return np.array([0.0, 0.0, 1.0])


def prepare_protein(pdb_path: str, chains: Sequence[str], name: str,
                    cache_dir: Optional[str] = None,
                    ffxml: str = "charmm36.xml",
                    refresh: bool = False
                    ) -> Tuple[ProtonatedBody, List[str], List[str], str]:
    """Complete, protonate and parameterise a protein, caching the result.

    The cache is not an optimisation, or not only one.  OpenMM's
    ``addHydrogens`` optimises the placement of rotatable hydrogens with a
    random search and does not seed it, so two runs of the same calculation put
    a hydroxyl hydrogen in slightly different places.  Measured on the BRD4
    bromodomain of 5T35, three separate runs disagreed by about 0.1 Angstrom per
    hydrogen, which moves the electrostatic energy by several kcal/mol.  An
    energy that changes between runs of the same input is worse than a slow one,
    so the protonated structure is written once and reused, and the run that
    wrote it is the one every later number refers to.

    Delete the cache directory, or pass ``refresh=True``, to protonate again.
    """
    import hashlib
    import json

    cache_dir = cache_dir or os.path.join(
        os.path.dirname(os.path.abspath(pdb_path)), ".prepared")
    os.makedirs(cache_dir, exist_ok=True)
    with open(pdb_path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    key = hashlib.sha256(
        f"{digest}|{','.join(chains)}|{ffxml}".encode()).hexdigest()[:16]
    stem = os.path.join(cache_dir, f"{key}")
    npz, meta = stem + ".npz", stem + ".json"

    if not refresh and os.path.exists(npz) and os.path.exists(meta):
        with np.load(npz, allow_pickle=False) as z:
            body = ProtonatedBody(
                z["coords"], z["charge"], z["eps"], z["rmin2"],
                [str(s) for s in z["names"]], [str(s) for s in z["resnames"]],
                z["heavy_mask"].astype(bool))
        info = json.load(open(meta))
        body.notes = list(info["notes"])
        return (body, list(info["notes"]), list(info["approximations"]),
                npz)

    body = read_pdb_body(pdb_path, chains)
    n_heavy_in = len(body.atoms)
    complete_side_chains(body)
    cap_termini(body)
    tmp = stem + "_heavy.pdb"
    body.write_pdb(tmp)
    heavy_before = body.coords.copy()
    pbody = protonate_with_openmm(tmp, ffxml)
    shift = assert_heavy_atoms_unmoved(heavy_before, pbody.coords,
                                       pbody.heavy_mask)
    notes = [f"{name}: {n_heavy_in} heavy atoms read, {len(body.atoms)} after "
             f"completion, {len(pbody)} after protonation "
             f"(worst heavy atom shift {shift:.1e} A)",
             f"{name}: protonated structure cached as "
             f"{os.path.basename(npz)}; later runs reuse it, because OpenMM's "
             "hydrogen placement is not reproducible"]
    approx: List[str] = []
    if body.built:
        approx.append(
            f"{name}: {len(body.built)} atom(s) built with no experimental "
            f"density ({', '.join(body.built[:5])}"
            f"{' and more' if len(body.built) > 5 else ''})")
    approx.extend(pbody.notes[1:])

    np.savez(npz, coords=pbody.coords, charge=pbody.charge, eps=pbody.eps,
             rmin2=pbody.rmin2, names=np.array(pbody.names),
             resnames=np.array(pbody.resnames),
             heavy_mask=pbody.heavy_mask.astype(np.int8))
    json.dump({"notes": notes, "approximations": approx,
               "source": os.path.basename(pdb_path),
               "chains": list(chains), "ffxml": ffxml},
              open(meta, "w"), indent=2)
    pbody.notes = notes
    return pbody, notes, approx, npz


def assert_heavy_atoms_unmoved(before: np.ndarray, after: np.ndarray,
                               heavy_mask: np.ndarray, tol: float = 1e-3) -> float:
    """Protonation must not move an observed heavy atom.  Returns the worst shift."""
    kept = after[heavy_mask]
    if len(kept) != len(before):
        raise PreparationError(
            f"heavy atom count changed during protonation: {len(before)} -> {len(kept)}")
    shift = float(np.abs(kept - before).max())
    if shift > tol:
        raise PreparationError(
            f"protonation moved a heavy atom by {shift:.4f} A, tolerance {tol}")
    return shift

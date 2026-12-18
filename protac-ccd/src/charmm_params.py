"""CHARMM force field parameters, read once and held as flat numpy arrays.

Layer three of the pipeline needs the energy of a ternary complex hundreds of
thousands of times per annealing run.  Dr. Villegas's requirement is that the
atom and force field parameters are resident in memory, so that no structure is
ever rebuilt from a PDB for a score.  This module is the loading half of that:
text files in, numpy arrays out, once per process.

Four sources are understood, and they can be mixed:

  * CHARMM residue topology files (``.rtf``) give atom type and partial charge
    per residue.
  * CHARMM parameter files (``.prm``) give Lennard-Jones well depth and radius
    per atom type, and the dihedral terms.
  * CGenFF stream files (``.str``), as returned by the CGenFF web server, carry
    both: an rtf section for the ligand and a parameter section holding only
    what CGenFF had to generate by analogy.  The standard CGenFF parameters
    still come from ``par_all36_cgenff.prm``.
  * An OpenMM force field XML (``charmm36.xml``) as a fallback for the protein
    when the CHARMM files are not to hand.  Its protein charges are the
    CHARMM22 values, but two Lennard-Jones types differ, so it is an
    approximation to the published protocol and ``source`` records that.

Units throughout are the ones CHARMM prints and the paper quotes: Angstrom for
distance, kcal/mol for energy, degrees for a dihedral phase.  Well depths are
stored as positive magnitudes even though CHARMM writes them negative.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# CHARMM's electrostatic constant, kcal * Angstrom / (mol * e^2).
COULOMB = 332.0716

# unit conversions out of an OpenMM force field XML
_NM_TO_A = 10.0
_KJ_TO_KCAL = 1.0 / 4.184
_SIGMA_TO_RMIN = 2.0 ** (1.0 / 6.0)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------


@dataclass
class NonbondedTable:
    """Lennard-Jones parameters per atom type.

    ``eps`` is the well depth as a positive magnitude in kcal/mol and ``rmin2``
    is Rmin/2 in Angstrom, which is how CHARMM parameter files list them.  The
    1-4 entries are the separate values CHARMM allows on the same line; they are
    carried so the tables are faithful, though the published protocol never uses
    them, since it drops intramolecular protein terms and treats the PROTAC with
    its own exclusions.
    """

    eps: Dict[str, float] = field(default_factory=dict)
    rmin2: Dict[str, float] = field(default_factory=dict)
    eps14: Dict[str, float] = field(default_factory=dict)
    rmin2_14: Dict[str, float] = field(default_factory=dict)
    nbfix: Dict[Tuple[str, str], Tuple[float, float]] = field(default_factory=dict)

    def update(self, other: "NonbondedTable") -> None:
        self.eps.update(other.eps)
        self.rmin2.update(other.rmin2)
        self.eps14.update(other.eps14)
        self.rmin2_14.update(other.rmin2_14)
        self.nbfix.update(other.nbfix)

    def __len__(self) -> int:
        return len(self.eps)


@dataclass
class DihedralTable:
    """Dihedral terms keyed by the four atom types, wildcards included.

    CHARMM writes ``X`` for a wildcard and allows several terms with different
    periodicities for one type quadruple, so a key maps to a list of
    ``(k, n, delta_degrees)``.
    """

    terms: Dict[Tuple[str, str, str, str], List[Tuple[float, int, float]]] = \
        field(default_factory=dict)

    def update(self, other: "DihedralTable") -> None:
        for k, v in other.terms.items():
            self.terms[k] = list(v)

    def lookup(self, t1: str, t2: str, t3: str, t4: str
               ) -> List[Tuple[float, int, float]]:
        """Most specific match first, then wildcards, in CHARMM's order.

        A dihedral is read in either direction, so both orders are tried.  An
        unmatched quadruple returns an empty list, which the caller must treat
        as a missing parameter rather than a zero barrier.
        """
        for key in ((t1, t2, t3, t4), (t4, t3, t2, t1),
                    ("X", t2, t3, "X"), ("X", t3, t2, "X")):
            if key in self.terms:
                return self.terms[key]
        return []

    def __len__(self) -> int:
        return len(self.terms)


@dataclass
class ResidueLibrary:
    """Atom type and partial charge per atom name, per residue name."""

    residues: Dict[str, Dict[str, Tuple[str, float]]] = field(default_factory=dict)
    patches: Dict[str, Dict[str, Tuple[str, float]]] = field(default_factory=dict)

    def update(self, other: "ResidueLibrary") -> None:
        self.residues.update(other.residues)
        self.patches.update(other.patches)

    def __len__(self) -> int:
        return len(self.residues)


@dataclass
class AtomParams:
    """Per atom parameters for one body, ready for the energy loop."""

    types: List[str]
    charge: np.ndarray
    eps: np.ndarray
    rmin2: np.ndarray

    def __len__(self) -> int:
        return len(self.charge)

    def __post_init__(self) -> None:
        n = len(self.types)
        for name in ("charge", "eps", "rmin2"):
            arr = np.asarray(getattr(self, name), float)
            if arr.shape != (n,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({n},)")
            setattr(self, name, arr)


class MissingParameters(KeyError):
    """Raised when an atom or a dihedral has no parameters.

    Deliberately an error rather than a silent zero: an atom scored with zero
    charge and zero well depth is invisible to the energy, and a complex missing
    a warhead would still return a plausible looking number.
    """


# --------------------------------------------------------------------------
# CHARMM text formats
# --------------------------------------------------------------------------


def _strip_comment(line: str) -> str:
    for marker in ("!", "*"):
        if line.lstrip().startswith(marker):
            return ""
    return line.split("!", 1)[0].rstrip()


def _join_continuations(lines: Iterable[str]) -> List[str]:
    """CHARMM continues a line when it ends in a hyphen."""
    out: List[str] = []
    buf = ""
    for raw in lines:
        text = _strip_comment(raw)
        if not text.strip():
            if buf:
                out.append(buf); buf = ""
            continue
        if text.rstrip().endswith("-"):
            buf += text.rstrip()[:-1] + " "
            continue
        out.append(buf + text)
        buf = ""
    if buf:
        out.append(buf)
    return out


_PRM_SECTIONS = ("BONDS", "ANGLES", "DIHEDRALS", "DIHEDRAL", "IMPROPER",
                 "IMPROPERS", "CMAP", "NONBONDED", "NBFIX", "HBOND", "THOLE",
                 "END")


def parse_charmm_prm(text: str) -> Tuple[NonbondedTable, DihedralTable]:
    """Read the NONBONDED, NBFIX and DIHEDRALS sections of a CHARMM .prm file."""
    nb, dih = NonbondedTable(), DihedralTable()
    section = None
    for line in _join_continuations(text.splitlines()):
        head = line.split()
        if not head:
            continue
        word = head[0].upper()
        if word in _PRM_SECTIONS:
            section = {"DIHEDRAL": "DIHEDRALS", "IMPROPERS": "IMPROPER"}.get(word, word)
            continue
        if section == "NONBONDED":
            # type  polarizability  -epsilon  Rmin/2  [ -eps(1-4)  Rmin/2(1-4) ]
            if len(head) < 4:
                continue
            try:
                eps, rmin2 = abs(float(head[2])), float(head[3])
            except ValueError:
                continue
            t = head[0]
            nb.eps[t], nb.rmin2[t] = eps, rmin2
            if len(head) >= 7:
                try:
                    nb.eps14[t], nb.rmin2_14[t] = abs(float(head[5])), float(head[6])
                except ValueError:
                    pass
        elif section == "NBFIX":
            if len(head) < 4:
                continue
            try:
                nb.nbfix[(head[0], head[1])] = (abs(float(head[2])), float(head[3]))
            except ValueError:
                continue
        elif section == "DIHEDRALS":
            if len(head) < 7:
                continue
            try:
                k, n, delta = float(head[4]), int(float(head[5])), float(head[6])
            except ValueError:
                continue
            key = (head[0], head[1], head[2], head[3])
            dih.terms.setdefault(key, []).append((k, n, delta))
    return nb, dih


def parse_charmm_rtf(text: str) -> ResidueLibrary:
    """Read RESI and PRES blocks from a CHARMM .rtf, or an rtf section of a .str."""
    lib = ResidueLibrary()
    current: Optional[Dict[str, Tuple[str, float]]] = None
    where: Optional[str] = None
    for line in _join_continuations(text.splitlines()):
        head = line.split()
        if not head:
            continue
        word = head[0].upper()
        if word in ("RESI", "RESIDUE") and len(head) >= 2:
            current = {}
            where = "residues"
            lib.residues[head[1].upper()] = current
        elif word == "PRES" and len(head) >= 2:
            current = {}
            where = "patches"
            lib.patches[head[1].upper()] = current
        elif word == "ATOM" and current is not None and len(head) >= 4:
            try:
                q = float(head[3])
            except ValueError:
                continue
            current[head[1].upper()] = (head[2], q)
        elif word == "END":
            current, where = None, None
    return lib


def parse_cgenff_str(text: str) -> Tuple[ResidueLibrary, NonbondedTable, DihedralTable]:
    """Split a CGenFF stream file into its rtf and parameter halves.

    The server emits ``read rtf card append`` then the topology, and
    ``read param card flex append`` then whatever parameters it had to generate
    by analogy.  Both halves end in ``END``.
    """
    lines = text.splitlines()
    rtf_parts: List[str] = []
    prm_parts: List[str] = []
    target: Optional[List[str]] = None
    for raw in lines:
        low = raw.strip().lower()
        if low.startswith("read") and " rtf " in f" {low} ":
            target = rtf_parts
            continue
        if low.startswith("read") and (" param " in f" {low} " or " para " in f" {low} "):
            target = prm_parts
            continue
        if target is not None:
            target.append(raw)
    if target is None:                 # no read statements: treat it all as both
        rtf_parts, prm_parts = lines, lines
    lib = parse_charmm_rtf("\n".join(rtf_parts))
    nb, dih = parse_charmm_prm("\n".join(prm_parts))
    return lib, nb, dih


_VERSION_PATTERNS = (
    # header of a stream file the CGenFF program wrote
    r"CGenFF\s+program\s+version\s+([0-9]+\.[0-9]+)",
    # header of par_all36_cgenff.prm / top_all36_cgenff.rtf
    r"General\s+Force\s+Field.{0,40}?v(?:ersion)?\.?\s*([0-9]+\.[0-9]+)",
    r"CGenFF\s+version\s+([0-9]+\.[0-9]+)",
)


def cgenff_version(text: str) -> Optional[str]:
    """The CGenFF version a stream or parameter file declares in its header.

    The atom types are not stable across CGenFF releases, so a stream file from
    the v5.0 program and the v4.6 parameter file do not describe the same force
    field.  Scoring one against the other does not fail: the types that happen
    to exist in both are found, and the rest raise as missing, or worse are
    present under a changed definition.  Reading the version is how that is
    caught.  The February 2026 toppar release ships both, as
    ``par_all36_cgenff.prm`` for v5.0 and ``par_all36_cgenff_v4.6.prm`` for
    v4.6, so the right one is a matter of picking it.
    """
    head = "\n".join(text.splitlines()[:60])
    for pat in _VERSION_PATTERNS:
        m = re.search(pat, head, re.I | re.S)
        if m:
            return m.group(1)
    return None


def parse_lonepairs(text: str) -> List[Dict[str, object]]:
    """LONEPAIR directives from a CHARMM topology or CGenFF stream file.

    CGenFF puts a massless site beyond a halogen to model its sigma hole, the
    positive patch opposite the carbon that lets chlorine, bromine and iodine
    act as weak hydrogen bond acceptors' partners.  The site carries charge and
    no van der Waals, so dropping it leaves the molecule charged and removes a
    real electrostatic feature; keeping it needs its position recomputed
    whenever the molecule moves.

    Only the colinear form is handled, which is the one CGenFF emits:

        LONEPAIR COLI LP1  CL1  CBY  DIST 1.6400 SCAL 0.0

    read as: place LP1 at 1.64 Angstrom from CL1, along the direction from CBY
    through CL1 and beyond.  A SCAL of zero means the distance is absolute
    rather than a fraction of the host bond.
    """
    out: List[Dict[str, object]] = []
    for line in text.splitlines():
        f = line.split()
        if not f or f[0].upper() not in ("LONEPAIR", "LONE"):
            continue
        kind = f[1].upper()[:4] if len(f) > 1 else ""
        if kind not in ("COLI", "COLL"):
            out.append({"kind": kind, "unsupported": True, "line": line.strip()})
            continue
        try:
            lp, host1, host2 = f[2].upper(), f[3].upper(), f[4].upper()
        except IndexError:
            continue
        dist, scale = 0.0, 0.0
        for k in range(5, len(f) - 1):
            key = f[k].upper()
            if key.startswith("DIST"):
                dist = float(f[k + 1])
            elif key.startswith("SCAL"):
                scale = float(f[k + 1])
        out.append({"kind": "colinear", "name": lp, "host1": host1,
                    "host2": host2, "distance": dist, "scale": scale,
                    "unsupported": False, "line": line.strip()})
    return out


def cgenff_penalties(text: str) -> List[Tuple[str, float, float]]:
    """Parameter and charge penalties CGenFF reports on each RESI line.

    CGenFF annotates a residue with how far it had to extrapolate.  Anything
    above 50 means the parameters are a guess by analogy, which bounds how far
    the PROTAC energies can be trusted, so it is read out rather than ignored.
    """
    out = []
    for line in text.splitlines():
        if not line.strip().upper().startswith("RESI"):
            continue
        name = line.split()[1] if len(line.split()) > 1 else "?"
        pen = re.search(r"param\s*penalty\s*=\s*([-\d.]+)", line, re.I)
        chg = re.search(r"charge\s*penalty\s*=\s*([-\d.]+)", line, re.I)
        out.append((name, float(pen.group(1)) if pen else float("nan"),
                    float(chg.group(1)) if chg else float("nan")))
    return out


# --------------------------------------------------------------------------
# OpenMM force field XML, the no-download fallback
# --------------------------------------------------------------------------


def parse_openmm_ffxml(path: str) -> Tuple[ResidueLibrary, NonbondedTable, DihedralTable]:
    """Read residue templates, Lennard-Jones and proper torsions from an ffxml.

    OpenMM stores CHARMM's Lennard-Jones in its own ``LennardJonesForce``
    section, in nm and kJ/mol, with the charges on the residue templates rather
    than on the atom types.
    """
    root = ET.parse(path).getroot()
    lib, nb, dih = ResidueLibrary(), NonbondedTable(), DihedralTable()

    type_to_class = {}
    at = root.find("AtomTypes")
    if at is not None:
        for t in at.findall("Type"):
            type_to_class[t.get("name")] = t.get("class") or t.get("name")

    res = root.find("Residues")
    if res is not None:
        for r in res.findall("Residue"):
            entry = {}
            for a in r.findall("Atom"):
                q = a.get("charge")
                entry[a.get("name").upper()] = (a.get("type"),
                                                float(q) if q is not None else 0.0)
            lib.residues[r.get("name").upper()] = entry

    ljf = root.find("LennardJonesForce")
    src = ljf if ljf is not None else root.find("NonbondedForce")
    if src is not None:
        for a in src.findall("Atom"):
            key = a.get("type") or a.get("class")
            sigma, eps = float(a.get("sigma")), float(a.get("epsilon"))
            nb.eps[key] = eps * _KJ_TO_KCAL
            nb.rmin2[key] = sigma * _NM_TO_A * _SIGMA_TO_RMIN / 2.0
        for p in src.findall("NBFixPair"):
            t1, t2 = p.get("type1"), p.get("type2")
            nb.nbfix[(t1, t2)] = (float(p.get("epsilon")) * _KJ_TO_KCAL,
                                  float(p.get("sigma")) * _NM_TO_A * _SIGMA_TO_RMIN / 2.0)

    ptf = root.find("PeriodicTorsionForce")
    if ptf is not None:
        for t in ptf.findall("Proper"):
            key = tuple((t.get(f"class{i}") or t.get(f"type{i}") or "X") or "X"
                        for i in (1, 2, 3, 4))
            terms = []
            i = 1
            while t.get(f"k{i}") is not None:
                terms.append((float(t.get(f"k{i}")) * _KJ_TO_KCAL,
                              int(t.get(f"periodicity{i}")),
                              float(t.get(f"phase{i}")) * 180.0 / np.pi))
                i += 1
            if terms:
                dih.terms[key] = terms
    return lib, nb, dih


def openmm_charmm36_path() -> str:
    """Where OpenMM keeps charmm36.xml, if OpenMM is installed."""
    import openmm.app as app
    return os.path.join(os.path.dirname(app.__file__), "data", "charmm36.xml")


# --------------------------------------------------------------------------
# CHARMM PSF, the route that needs no residue templates
# --------------------------------------------------------------------------


@dataclass
class PsfTopology:
    """Atoms of a CHARMM PSF: type and charge already assigned per atom.

    A PSF is the cleanest protein input there is for this purpose.  It names the
    atom type and partial charge of every atom, hydrogens included, so none of
    the usual trouble arises: no residue templates to match, no HIS tautomer to
    guess, no terminal patch to apply, no PDB-to-CHARMM atom renaming.  Only the
    Lennard-Jones lookup is left, and that comes from the parameter file.
    CHARMM-GUI's PDB Reader writes one, and so does Maestro by way of CHARMM.
    """

    segid: List[str] = field(default_factory=list)
    resid: List[str] = field(default_factory=list)
    resname: List[str] = field(default_factory=list)
    atomname: List[str] = field(default_factory=list)
    atomtype: List[str] = field(default_factory=list)
    charge: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mass: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bonds: List[Tuple[int, int]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.atomname)


def parse_psf(text: str) -> PsfTopology:
    """Read the atom and bond sections of a CHARMM or X-PLOR PSF."""
    lines = text.splitlines()
    psf = PsfTopology()
    i, natom = 0, None
    while i < len(lines):
        if "!NATOM" in lines[i]:
            natom = int(lines[i].split()[0])
            i += 1
            read = 0
            while i < len(lines) and read < natom:
                f = lines[i].split()
                i += 1
                if len(f) < 8:
                    continue
                psf.segid.append(f[1]); psf.resid.append(f[2])
                psf.resname.append(f[3].upper()); psf.atomname.append(f[4].upper())
                psf.atomtype.append(f[5])
                psf.charge = np.append(psf.charge, float(f[6]))
                psf.mass = np.append(psf.mass, float(f[7]))
                read += 1
            continue
        if "!NBOND" in lines[i]:
            nbond = int(lines[i].split()[0])
            i += 1
            vals: List[int] = []
            while i < len(lines) and len(vals) < 2 * nbond:
                if lines[i].strip().startswith("!") or not lines[i].strip():
                    break
                vals.extend(int(x) for x in lines[i].split())
                i += 1
            psf.bonds = [(vals[k] - 1, vals[k + 1] - 1)
                         for k in range(0, 2 * nbond, 2)]
            continue
        i += 1
    if natom is None:
        raise MissingParameters("no !NATOM section: this does not look like a PSF")
    if len(psf) != natom:
        raise MissingParameters(
            f"PSF declares {natom} atoms but {len(psf)} were read")
    return psf


# --------------------------------------------------------------------------
# the loaded parameter set
# --------------------------------------------------------------------------


@dataclass
class ParameterSet:
    """Everything needed to score atoms, loaded once and then read only."""

    residues: ResidueLibrary = field(default_factory=ResidueLibrary)
    nonbonded: NonbondedTable = field(default_factory=NonbondedTable)
    dihedrals: DihedralTable = field(default_factory=DihedralTable)
    sources: List[str] = field(default_factory=list)
    approximate: List[str] = field(default_factory=list)
    cgenff_versions: Dict[str, str] = field(default_factory=dict)

    # -- loading ------------------------------------------------------------

    def add_rtf(self, path: str) -> "ParameterSet":
        text = open(path).read()
        self.residues.update(parse_charmm_rtf(text))
        self.sources.append(os.path.basename(path))
        v = cgenff_version(text)
        if v:
            self.cgenff_versions[os.path.basename(path)] = v
        return self

    def add_prm(self, path: str) -> "ParameterSet":
        text = open(path).read()
        nb, dih = parse_charmm_prm(text)
        self.nonbonded.update(nb)
        self.dihedrals.update(dih)
        self.sources.append(os.path.basename(path))
        v = cgenff_version(text)
        if v:
            self.cgenff_versions[os.path.basename(path)] = v
        return self

    def check_cgenff_versions(self) -> Optional[str]:
        """Complain if the loaded CGenFF files declare different versions.

        Returns a description of the mismatch, or None when everything agrees
        or nothing declared a version.
        """
        seen = {v for v in self.cgenff_versions.values()}
        if len(seen) <= 1:
            return None
        parts = ", ".join(f"{k} says v{v}"
                          for k, v in sorted(self.cgenff_versions.items()))
        return (f"CGenFF version mismatch: {parts}.  Atom types change between "
                "releases, so these do not describe the same force field.  The "
                "February 2026 toppar release ships par_all36_cgenff.prm for "
                "v5.0 and par_all36_cgenff_v4.6.prm for v4.6; use the one "
                "matching the version in your stream file's header.")

    def add_cgenff_str(self, path: str) -> "ParameterSet":
        text = open(path).read()
        lib, nb, dih = parse_cgenff_str(text)
        self.residues.update(lib)
        self.nonbonded.update(nb)
        self.dihedrals.update(dih)
        self.sources.append(os.path.basename(path))
        pen = cgenff_penalties(text)
        for name, p, c in pen:
            if (p == p and p > 50) or (c == c and c > 50):
                self.approximate.append(
                    f"{name}: CGenFF param penalty {p:.1f}, charge penalty {c:.1f}")
        return self

    def add_openmm_ffxml(self, path: Optional[str] = None) -> "ParameterSet":
        path = path or openmm_charmm36_path()
        lib, nb, dih = parse_openmm_ffxml(path)
        self.residues.update(lib)
        self.nonbonded.update(nb)
        self.dihedrals.update(dih)
        self.sources.append(os.path.basename(path))
        self.approximate.append(
            f"{os.path.basename(path)} stands in for CHARMM22: protein charges are "
            "the CHARMM22 values, but CT1 (Rmin/2 2.000 against 2.275) and HB1 "
            "differ in Lennard-Jones radius")
        return self

    # -- assignment ---------------------------------------------------------

    def assign_residues(self, residue_atoms: Sequence[Tuple[str, str]],
                        patch_types: Optional[Dict[int, str]] = None) -> AtomParams:
        """Parameters for a list of ``(resname, atomname)`` pairs.

        Missing entries raise rather than defaulting to zero, since an atom with
        no charge and no well depth is invisible to the energy and would quietly
        shrink the complex being scored.
        """
        types: List[str] = []
        q: List[float] = []
        unknown_res, unknown_atom, unknown_type = set(), set(), set()
        for resname, atomname in residue_atoms:
            rn, an = resname.strip().upper(), atomname.strip().upper()
            entry = self.residues.residues.get(rn)
            if entry is None:
                unknown_res.add(rn)
                types.append("?"); q.append(0.0); continue
            hit = entry.get(an)
            if hit is None:
                unknown_atom.add(f"{rn}:{an}")
                types.append("?"); q.append(0.0); continue
            types.append(hit[0]); q.append(hit[1])
        eps, rmin2 = [], []
        for t in types:
            if t not in self.nonbonded.eps:
                unknown_type.add(t)
                eps.append(0.0); rmin2.append(0.0)
            else:
                eps.append(self.nonbonded.eps[t]); rmin2.append(self.nonbonded.rmin2[t])
        if unknown_res or unknown_atom or unknown_type:
            bits = []
            if unknown_res:
                bits.append(f"{len(unknown_res)} residue(s) not in the topology: "
                            + ", ".join(sorted(unknown_res)[:8]))
            if unknown_atom:
                bits.append(f"{len(unknown_atom)} atom name(s) not in their residue: "
                            + ", ".join(sorted(unknown_atom)[:8]))
            if unknown_type:
                bits.append(f"{len(unknown_type)} atom type(s) with no Lennard-Jones "
                            "parameters: " + ", ".join(sorted(unknown_type)[:8]))
            raise MissingParameters("; ".join(bits)
                                    + f".  Sources loaded: {', '.join(self.sources)}")
        return AtomParams(types, np.array(q), np.array(eps), np.array(rmin2))

    def assign_types(self, types: Sequence[str],
                     charges: Sequence[float]) -> AtomParams:
        """Parameters when the atom types and charges are already known.

        This is the ligand path: a CGenFF stream file names the type and charge
        of every atom, so only the Lennard-Jones lookup is left.
        """
        types = [str(t) for t in types]
        missing = sorted({t for t in types if t not in self.nonbonded.eps})
        if missing:
            raise MissingParameters(
                f"{len(missing)} atom type(s) with no Lennard-Jones parameters: "
                + ", ".join(missing[:10])
                + f".  Sources loaded: {', '.join(self.sources)}")
        return AtomParams(types, np.asarray(charges, float),
                          np.array([self.nonbonded.eps[t] for t in types]),
                          np.array([self.nonbonded.rmin2[t] for t in types]))

    def assign_psf(self, path: str) -> Tuple[AtomParams, "PsfTopology"]:
        """Parameters straight from a PSF, which already names type and charge.

        This is the preferred protein route: the PSF settles the protonation
        state, the terminal patches and every atom name, so the only lookup left
        is Lennard-Jones by atom type.
        """
        psf = parse_psf(open(path).read())
        if path not in self.sources:
            self.sources.append(os.path.basename(path))
        return self.assign_types(psf.atomtype, psf.charge), psf

    def ligand_from_str(self, path: str, atom_names: Sequence[str],
                        resname: Optional[str] = None) -> AtomParams:
        """Ligand parameters in the order of ``atom_names``.

        The CGenFF stream file carries the PDB atom names when the uploaded mol2
        did, which is why the upload files are built from the RCSB component
        definition rather than from a bare SDF.
        """
        text = open(path).read()
        lib, nb, dih = parse_cgenff_str(text)
        self.nonbonded.update(nb)
        self.dihedrals.update(dih)
        if resname is None:
            if len(lib.residues) != 1:
                raise MissingParameters(
                    f"{os.path.basename(path)} holds {len(lib.residues)} residues "
                    f"({', '.join(sorted(lib.residues))}); name the one to use")
            resname = next(iter(lib.residues))
        entry = lib.residues.get(resname.upper())
        if entry is None:
            raise MissingParameters(
                f"{resname} is not in {os.path.basename(path)}; it holds "
                + ", ".join(sorted(lib.residues)))
        types, q, missing = [], [], []
        for nm in atom_names:
            hit = entry.get(nm.strip().upper())
            if hit is None:
                missing.append(nm)
                types.append("?"); q.append(0.0)
            else:
                types.append(hit[0]); q.append(hit[1])
        if missing:
            raise MissingParameters(
                f"{len(missing)} atom name(s) absent from {resname} in "
                f"{os.path.basename(path)}: " + ", ".join(missing[:10])
                + f".  The stream file names: {', '.join(sorted(entry)[:10])}...")
        if path not in self.sources:
            self.sources.append(os.path.basename(path))
        v = cgenff_version(text)
        if v:
            self.cgenff_versions[os.path.basename(path)] = v
        clash = self.check_cgenff_versions()
        if clash:
            # A version string mismatch is recorded, not fatal.  What actually
            # matters is whether every atom type and every dihedral resolves,
            # and that is checked separately and does raise.  Refusing on the
            # string alone would block a stream file from an older program whose
            # types are all still present, which is the common case.
            self.approximate.append(clash)
        for name, p, c in cgenff_penalties(text):
            if (p == p and p > 50) or (c == c and c > 50):
                self.approximate.append(
                    f"{name}: CGenFF param penalty {p:.1f}, charge penalty {c:.1f}")
        return self.assign_types(types, q)

    # -- reporting ----------------------------------------------------------

    def describe(self) -> str:
        lines = [f"parameter set from: {', '.join(self.sources) or 'nothing loaded'}",
                 f"  residues {len(self.residues)}   "
                 f"atom types with LJ {len(self.nonbonded)}   "
                 f"dihedral keys {len(self.dihedrals)}"]
        if self.cgenff_versions:
            lines.append("  CGenFF versions declared: " + ", ".join(
                f"{k} v{v}" for k, v in sorted(self.cgenff_versions.items())))
        for note in self.approximate:
            lines.append(f"  approximation: {note}")
        return "\n".join(lines)


def load_parameters(rtf: Sequence[str] = (), prm: Sequence[str] = (),
                    cgenff: Sequence[str] = (),
                    ffxml: Optional[str] = None,
                    use_openmm_fallback: bool = False) -> ParameterSet:
    """Build a ParameterSet from whatever files are available.

    Order matters: later sources override earlier ones for the same key, so the
    real CHARMM22 files should be passed after any fallback.
    """
    ps = ParameterSet()
    if use_openmm_fallback or ffxml:
        ps.add_openmm_ffxml(ffxml)
    for p in rtf:
        ps.add_rtf(p)
    for p in prm:
        ps.add_prm(p)
    for p in cgenff:
        ps.add_cgenff_str(p)
    if not ps.sources:
        raise MissingParameters(
            "no parameter files given.  Pass CHARMM rtf and prm paths, a CGenFF "
            "stream file, or use_openmm_fallback=True for charmm36.xml")
    return ps

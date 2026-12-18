"""Assemble a scorable ternary complex from a spec and whatever parameters exist.

This is the glue between the layers.  Layer one and two work on heavy atoms and
know nothing about force fields; the energy of layer three needs every hydrogen
and a parameter for every atom.  ``build_energy`` goes from a JSON spec with a
``proteins`` block to a ``PaperEnergy`` with its arrays resident in memory, and
says in its notes exactly which parameters it used and which it had to
approximate.

Parameters can come from three places, and the function reports which:

  * A CHARMM PSF for each protein, from CHARMM-GUI or Maestro.  Preferred:
    nothing is guessed, because the PSF names every atom type and charge.
  * CHARMM rtf and prm files, with hydrogens added here.
  * OpenMM's ``charmm36.xml``, with hydrogens added here.  The fallback that
    needs no download, and an approximation to the published CHARMM22 protocol
    rather than a reproduction of it.

The PROTAC always needs a CGenFF stream file.  There is no fallback for it: a
PROTAC scored with invented parameters would give a number that looks fine and
means nothing, so the absence is an error with instructions rather than a
default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import ccd_linker as cl
import charmm_params as cp
import energy as en
import prepare as prep


class ScoringSetupError(RuntimeError):
    """Raised when a complex cannot be scored with the parameters supplied."""


@dataclass
class ScoringSetup:
    """A built energy plus a record of where every parameter came from."""

    energy: "en.PaperEnergy"
    notes: List[str] = field(default_factory=list)
    approximations: List[str] = field(default_factory=list)
    ligand_atom_names: List[str] = field(default_factory=list)
    missing_dihedrals: List[Tuple[int, int, int, int]] = field(default_factory=list)
    parameter_sources: List[str] = field(default_factory=list)

    def describe(self) -> str:
        lines = [self.energy.describe()]
        if self.parameter_sources:
            lines.append("  parameters: " + ", ".join(self.parameter_sources))
        for n in self.notes:
            lines.append(f"  {n}")
        for a in self.approximations:
            lines.append(f"  APPROXIMATION: {a}")
        if self.missing_dihedrals:
            lines.append(f"  WARNING: {len(self.missing_dihedrals)} PROTAC "
                         "dihedrals have no parameter and contribute nothing")
        return "\n".join(lines)


def _protein_from_psf(psf_path: str, pdb_path: str, params: "cp.ParameterSet",
                      name: str) -> Tuple["en.Body", List[str]]:
    """A body whose types and charges come from a PSF, coordinates from a PDB."""
    ap, psf = params.assign_psf(psf_path)
    coords = []
    for line in open(pdb_path):
        if line.startswith(("ATOM", "HETATM")):
            coords.append([float(line[30:38]), float(line[38:46]),
                           float(line[46:54])])
    coords = np.array(coords, float)
    if len(coords) != len(ap):
        raise ScoringSetupError(
            f"{name}: the PSF has {len(ap)} atoms but {os.path.basename(pdb_path)} "
            f"has {len(coords)}.  They must be the matching pair that "
            "CHARMM-GUI or Maestro wrote together.")
    return en.Body(coords, ap.charge, ap.eps, ap.rmin2, name), [
        f"{name}: {len(ap)} atoms, types and charges from "
        f"{os.path.basename(psf_path)}"]


def _protein_from_pdb(pdb_path: str, chains: Sequence[str], name: str,
                      ffxml: str = "charmm36.xml"
                      ) -> Tuple["en.Body", List[str], List[str]]:
    """A body prepared and protonated here, from a crystal structure.

    Goes through ``prepare.prepare_protein``, which caches the protonated
    structure.  That matters for correctness as much as for speed: OpenMM's
    hydrogen placement is not reproducible between runs, so without the cache
    the same complex would score differently each time it was asked.
    """
    pbody, notes, approx, _cache = prep.prepare_protein(
        pdb_path, chains, name, ffxml=ffxml)
    return (en.Body(pbody.coords, pbody.charge, pbody.eps, pbody.rmin2, name),
            notes, approx)


def build_ligand(cgenff_path: str, raw, params: "cp.ParameterSet",
                 resname: str) -> Tuple["en.LigandBody", List[str], List[str],
                                        List[Tuple[int, int, int, int]]]:
    """An all-atom PROTAC from a heavy-atom spec and a CGenFF stream file.

    Three things have to be reconciled.  The spec holds the crystal heavy atoms
    and nothing else, because that is all a torsion search needs.  The stream
    file holds every atom including hydrogens, with a type and a charge each.
    And CGenFF may add a massless lone pair beyond a halogen, which carries
    charge and has to be placed afresh whenever the molecule moves.

    So: hydrogens are built onto the crystal heavy atoms from the stream file's
    connectivity, the lone pairs are registered to be placed on the fly, and
    every atom gets its parameters by name.  Hydrogens are terminal, so they sit
    inside rigid fragments and ride along correctly under a torsion rotation
    without changing anything layers one and two do.
    """
    text = open(cgenff_path).read()
    lib, nb_str, dih_str = cp.parse_cgenff_str(text)
    if resname.upper() in lib.residues:
        resi = resname.upper()
    elif len(lib.residues) == 1:
        resi = next(iter(lib.residues))
    else:
        raise ScoringSetupError(
            f"{os.path.basename(cgenff_path)} holds "
            f"{', '.join(sorted(lib.residues))}; none is {resname}")
    entry = lib.residues[resi]
    params.nonbonded.update(nb_str)
    params.dihedrals.update(dih_str)

    heavy_names = [n.upper() for n in raw.atom_names]
    absent = [n for n in heavy_names if n not in entry]
    if absent:
        raise ScoringSetupError(
            f"{len(absent)} atom name(s) of the spec are not in "
            f"{os.path.basename(cgenff_path)}: {', '.join(absent[:8])}.  The "
            "stream file must come from the same ligand definition the spec was "
            "built from.")

    # connectivity by name, from the stream file's rtf section
    bonds_by_name: List[Tuple[str, str]] = []
    in_rtf = False
    for line in text.splitlines():
        s = line.strip()
        low = s.lower()
        if low.startswith("read") and " rtf " in f" {low} ":
            in_rtf = True; continue
        if low.startswith("read") and (" para" in f" {low} " or " param" in low):
            in_rtf = False; continue
        if in_rtf and s.upper().startswith("BOND"):
            f = s.split()[1:]
            bonds_by_name += [(a.upper(), b.upper())
                              for a, b in zip(f[0::2], f[1::2])]

    lonepairs = cp.parse_lonepairs(text)
    lp_names = [str(d["name"]) for d in lonepairs if not d["unsupported"]]
    unsupported = [d["line"] for d in lonepairs if d["unsupported"]]
    elements = {n: ("H" if entry[n][0].upper().startswith("H") else
                    ("LP" if n in lp_names else n[:1]))
                for n in entry}
    # a proper element per atom, from the CHARMM type's leading letter
    for n in entry:
        t = entry[n][0].upper()
        elements[n] = ("H" if t.startswith("H") else
                       "LP" if t.startswith("LP") else
                       "CL" if t.startswith("CL") else t[:1])

    real_names = [n for n in entry if n not in lp_names]

    def expand(heavy_coords: np.ndarray) -> np.ndarray:
        """Heavy atoms in, every atom but the lone pairs out."""
        xyz, _nm, _nt = prep.add_ligand_hydrogens(
            heavy_coords, heavy_names, real_names, bonds_by_name, elements)
        return xyz

    coords, names, hnotes = prep.add_ligand_hydrogens(
        raw.coords, heavy_names, real_names, bonds_by_name, elements)

    index = {n: k for k, n in enumerate(names)}
    lone_pairs: List[Tuple[int, int, int, float]] = []
    for d in lonepairs:
        if d["unsupported"]:
            continue
        h1, h2 = str(d["host1"]), str(d["host2"])
        if h1 not in index or h2 not in index:
            unsupported.append(f"{d['line']} (host atom not found)")
            continue
        names.append(str(d["name"]))
        coords = np.vstack([coords, raw.coords[0]])      # placeholder, replaced
        lone_pairs.append((len(names) - 1, index[h1], index[h2],
                           float(d["distance"])))
        index[str(d["name"])] = len(names) - 1

    types = [entry[n][0] for n in names]
    charges = [entry[n][1] for n in names]
    ap = params.assign_types(types, charges)

    name_bonds = [(index[a], index[b]) for a, b in bonds_by_name
                  if a in index and b in index]
    excl = list(name_bonds) + [(lp, h1) for lp, h1, _h2, _d in lone_pairs]
    terms, missing = en.ligand_dihedral_terms(
        name_bonds, len(names), ap.types, params.dihedrals)

    ligand = en.LigandBody(coords, ap.charge, ap.eps, ap.rmin2, resi,
                           bonds=name_bonds, dihedral_terms=terms,
                           lone_pairs=lone_pairs, exclusion_bonds=excl,
                           expander=expand, n_heavy=len(heavy_names))
    ligand.coords = ligand.place_lone_pairs(coords[:ligand.n_real])

    notes = [f"ligand {resi}: {len(heavy_names)} crystal heavy atoms, "
             f"{len(names) - len(heavy_names) - len(lone_pairs)} hydrogens built, "
             f"{len(lone_pairs)} lone pair(s), {len(names)} total",
             f"ligand {resi}: net charge {ap.charge.sum():+.4f} e, "
             f"{len(terms)} dihedral terms matched, {len(missing)} unmatched"]
    approx: List[str] = list(hnotes)
    if lone_pairs:
        notes.append(
            f"ligand {resi}: halogen lone pair placed colinearly "
            f"{lone_pairs[0][3]:.2f} A beyond its host, recomputed on every "
            "evaluation; it carries charge and no van der Waals")
    if unsupported:
        approx.append(f"ligand {resi}: unsupported virtual site(s) ignored: "
                      + "; ".join(unsupported[:3]))
    if missing:
        approx.append(
            f"ligand {resi}: {len(missing)} dihedral(s) have no parameter and "
            "contribute nothing to the energy")
    pens = cp.cgenff_penalties(text)
    for nm, p, c in pens:
        approx.append(
            f"ligand {nm}: CGenFF parameter penalty {p:.1f}, charge penalty "
            f"{c:.1f}"
            + ("  (over 100: CGenFF's own guidance is that extensive validation "
               "is required)" if p > 100 else
               "  (over 50: CGenFF's own guidance is that validation is "
               "recommended)" if p > 50 or c > 50 else ""))
    return ligand, notes, approx, missing


def build_energy(spec, spec_path: str,
                 cgenff: Optional[str] = None,
                 charmm_rtf: Sequence[str] = (),
                 charmm_prm: Sequence[str] = (),
                 fixed_psf: Optional[str] = None,
                 fixed_pdb: Optional[str] = None,
                 mobile_psf: Optional[str] = None,
                 mobile_pdb: Optional[str] = None,
                 cutoff: float = en.DEFAULT_CUTOFF,
                 pair_cap: float = en.DEFAULT_PAIR_CAP,
                 ligand_cap: float = en.DEFAULT_LIGAND_CAP) -> ScoringSetup:
    """Build a PaperEnergy for the complex a spec describes."""
    raw = cl.load_spec(spec_path) if spec is None else spec
    with open(spec_path) as fh:
        import json
        doc = json.load(fh)
    proteins = doc.get("proteins")
    if not proteins:
        raise ScoringSetupError(
            f"{os.path.basename(spec_path)} has no 'proteins' block.  Run "
            "'protac_ccd.py attach' first to add the two proteins.")
    base = os.path.dirname(os.path.abspath(spec_path))

    params = cp.ParameterSet()
    sources: List[str] = []
    approx: List[str] = []
    if charmm_prm or charmm_rtf:
        for p in charmm_rtf:
            params.add_rtf(p)
        for p in charmm_prm:
            params.add_prm(p)
        sources.append("CHARMM files: " + ", ".join(
            os.path.basename(p) for p in list(charmm_rtf) + list(charmm_prm)))
    else:
        params.add_openmm_ffxml()
        sources.append("OpenMM charmm36.xml (no CHARMM22 files supplied)")
        approx.extend(params.approximate)

    notes: List[str] = []
    bodies: Dict[str, "en.Body"] = {}
    for role, psf, pdb_override in (("fixed", fixed_psf, fixed_pdb),
                                    ("mobile", mobile_psf, mobile_pdb)):
        entry = proteins[role]
        name = entry.get("name", role)
        pdb = pdb_override or os.path.join(base, entry["pdb"])
        if psf:
            body, nn = _protein_from_psf(psf, pdb, params, name)
            notes.extend(nn)
            sources.append(f"{role} PSF: {os.path.basename(psf)}")
        else:
            body, nn, aa = _protein_from_pdb(pdb, entry["chains"], name)
            notes.extend(nn); approx.extend(aa)
        bodies[role] = body

    # ---- the PROTAC -------------------------------------------------------
    heavy_names = [n.upper() for n in raw.atom_names]
    if not cgenff:
        raise ScoringSetupError(
            "no CGenFF stream file given, so the PROTAC has no parameters.\n"
            "       Get one free for academic use at https://cgenff.silcsbio.com\n"
            "       by uploading the ligand as mol2, then pass it with --cgenff.\n"
            "       There is no fallback: a PROTAC scored with invented charges "
            "would return a number that looks right and means nothing.")
    ligand, lig_notes, lig_approx, missing = build_ligand(
        cgenff, raw, params, doc.get("source", {}).get("resname", "ligand"))
    sources.append(f"ligand: {os.path.basename(cgenff)}")
    approx.extend(a for a in params.approximate if a not in approx)
    approx.extend(lig_approx)
    notes.extend(lig_notes)
    atom_names = heavy_names

    energy = en.PaperEnergy(bodies["fixed"], bodies["mobile"], ligand,
                            cutoff=cutoff, pair_cap=pair_cap,
                            ligand_cap=ligand_cap)
    # The same approximation can be reached by more than one route, for instance
    # the charmm36 stand-in once per protein body.  Report each once.
    seen, unique = set(), []
    for a in approx:
        if a not in seen:
            seen.add(a); unique.append(a)
    return ScoringSetup(energy, notes, unique, atom_names, missing, sources)


def read_conformers(path: str, n_atoms: int) -> List[np.ndarray]:
    """Read a multi-MODEL PDB of linker conformers, as ``sample`` writes."""
    frames, current = [], []
    for line in open(path):
        if line.startswith("MODEL"):
            current = []
        elif line.startswith(("ATOM", "HETATM")):
            current.append([float(line[30:38]), float(line[38:46]),
                            float(line[46:54])])
        elif line.startswith("ENDMDL"):
            if current:
                frames.append(np.array(current, float))
            current = []
    if current:
        frames.append(np.array(current, float))
    bad = [k for k, f in enumerate(frames) if len(f) != n_atoms]
    if bad:
        raise ScoringSetupError(
            f"{os.path.basename(path)}: model(s) {bad[:5]} have the wrong atom "
            f"count; the spec has {n_atoms} atoms")
    if not frames:
        raise ScoringSetupError(f"{os.path.basename(path)} holds no models")
    return frames

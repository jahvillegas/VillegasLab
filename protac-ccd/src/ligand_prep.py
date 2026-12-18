"""Everything around the CGenFF web step, so only the upload is manual.

CGenFF parameters cannot be produced locally, and the reason is specific rather
than a licensing inconvenience. The CGenFF program does three things: it assigns
atom types by a published rule set, it fills missing bonded parameters by analogy
with a penalty, and it assigns charges by an extended bond-charge increment
scheme. The first two could be reimplemented from the papers, and the analogy
substitutions and their penalties are even annotated in the freely distributed
``par_all36_cgenff_increments.prm``. The charges cannot: the bond-charge
increment table lives in the program, not in any distributed force field file.
Inventing charges would produce a PROTAC that scores plausibly and means nothing,
which is the one failure this pipeline is built to avoid.

So the web step stays, and this module removes everything else around it:

  * ``upload_file`` builds the mol2 to upload, from the curated PDB chemical
    component definition rather than from the crystal coordinates. That
    definition carries explicit hydrogens, correct bond orders and the same atom
    names the PDB uses, which is what makes the returned stream file map
    straight onto a spec.
  * ``check_stream_file`` validates what comes back before it is trusted: every
    spec atom present, the version it was written by, the penalties, and any
    lone pairs.

The result is one drag and drop per molecule, once, and the file is then cached
in the working folder for good.

Open alternatives, if a fully local route matters more than matching the paper:
MATCH (Yesselman et al., J. Comput. Chem. 2012) is an independent open-source
atom typer and bond-charge-increment charge assigner for CHARMM; antechamber in
AmberTools gives GAFF with AM1-BCC charges, and the OpenFF toolkit gives
Sage/Parsley. The last two are different force fields, so they would not
reproduce the published protocol.
"""
from __future__ import annotations

import os
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

RCSB_COMPONENT = "https://files.rcsb.org/ligands/download/{resname}.cif"
CGENFF_URL = "https://cgenff.silcsbio.com"

ORDER = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 4}


class LigandPrepError(RuntimeError):
    """Raised when a ligand definition cannot be obtained or is inconsistent."""


def _split_cif(line: str) -> List[str]:
    out, cur, q = [], "", None
    for ch in line.strip():
        if q:
            if ch == q:
                q = None
            else:
                cur += ch
        elif ch in "'\"":
            q = ch
        elif ch.isspace():
            if cur:
                out.append(cur); cur = ""
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def parse_component_cif(text: str) -> Dict[str, object]:
    """Atom names, elements, ideal coordinates and bond orders from a component."""
    lines = text.splitlines()
    atoms, bonds = [], []
    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        j, hdr = i + 1, []
        while j < len(lines) and lines[j].strip().startswith("_"):
            hdr.append(lines[j].strip()); j += 1
        rows = []
        while j < len(lines) and not lines[j].strip().startswith(("loop_", "#", "_")):
            if lines[j].strip():
                rows.append(lines[j])
            j += 1
        cat = hdr[0].split(".")[0]
        cols = {h.split(".")[1]: k for k, h in enumerate(hdr)}
        if cat == "_chem_comp_atom":
            for r in rows:
                v = _split_cif(r)
                if len(v) != len(hdr):
                    continue
                try:
                    xyz = (float(v[cols["pdbx_model_Cartn_x_ideal"]]),
                           float(v[cols["pdbx_model_Cartn_y_ideal"]]),
                           float(v[cols["pdbx_model_Cartn_z_ideal"]]))
                except (KeyError, ValueError):
                    continue
                atoms.append((v[cols["atom_id"]].upper(),
                              v[cols["type_symbol"]].upper(), xyz))
        elif cat == "_chem_comp_bond":
            for r in rows:
                v = _split_cif(r)
                if len(v) != len(hdr):
                    continue
                bonds.append((v[cols["atom_id_1"]].upper(),
                              v[cols["atom_id_2"]].upper(),
                              ORDER.get(v[cols["value_order"]].upper(), 1),
                              v.get(cols["pdbx_aromatic_flag"], "N")
                              if isinstance(v, dict)
                              else v[cols["pdbx_aromatic_flag"]].upper()))
        i = j
    if not atoms:
        raise LigandPrepError("no _chem_comp_atom records in the component file")
    return {"names": [a[0] for a in atoms], "elements": [a[1] for a in atoms],
            "coords": np.array([a[2] for a in atoms], float), "bonds": bonds}


def fetch_component(resname: str, cache_dir: Optional[str] = None) -> Dict[str, object]:
    """The curated chemical component definition for a PDB ligand code."""
    text = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cached = os.path.join(cache_dir, f"{resname.upper()}.cif")
        if os.path.exists(cached):
            text = open(cached).read()
    if text is None:
        url = RCSB_COMPONENT.format(resname=resname.upper())
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "protac-ccd"})
            with urllib.request.urlopen(req, timeout=60) as r:
                text = r.read().decode("utf-8", "replace")
        except Exception as exc:                            # noqa: BLE001
            raise LigandPrepError(
                f"could not fetch the component definition for {resname} from "
                f"{url}: {exc}.\n"
                "       Download it in a browser and pass it with --component.")
        if cache_dir:
            open(os.path.join(cache_dir, f"{resname.upper()}.cif"), "w").write(text)
    return parse_component_cif(text)


def _sybyl(i: int, elements: Sequence[str], adj: Dict[int, List[int]],
           order: Dict[frozenset, int], aromatic: set) -> str:
    e = elements[i].upper()
    has2 = any(order[frozenset((i, j))] == 2 for j in adj[i])
    has3 = any(order[frozenset((i, j))] == 3 for j in adj[i])
    if e == "H":
        return "H"
    if e == "C":
        if i in aromatic: return "C.ar"
        if has3: return "C.1"
        if has2: return "C.2"
        return "C.3"
    if e == "N":
        if i in aromatic: return "N.ar"
        if has3: return "N.1"
        if has2: return "N.2"
        for j in adj[i]:
            if elements[j] == "C" and any(
                    elements[k] == "O" and order[frozenset((j, k))] == 2
                    for k in adj[j]):
                return "N.am"
        return "N.3"
    if e == "O":
        return "O.2" if has2 else "O.3"
    if e == "S":
        if i in aromatic: return "S.2"
        return "S.2" if has2 else "S.3"
    if e == "P":
        return "P.3"
    return {"CL": "Cl", "BR": "Br", "F": "F", "I": "I"}.get(e, e.capitalize())


def write_mol2(path: str, resname: str, component: Dict[str, object]) -> Dict[str, int]:
    """Write a mol2 ready for upload, keeping the PDB atom names.

    Bond orders are written exactly as the component definition curates them,
    in Kekule form rather than as aromatic flags, so nothing depends on this
    module's own ring perception. The atom type column is a best-effort SYBYL
    guess, which CGenFF re-perceives anyway; the names and the orders are what
    matter, and both come from the curated source.
    """
    names = list(component["names"])
    elements = list(component["elements"])
    coords = np.asarray(component["coords"], float)
    index = {n: k for k, n in enumerate(names)}
    adj: Dict[int, List[int]] = {k: [] for k in range(len(names))}
    order: Dict[frozenset, int] = {}
    aromatic = set()
    bond_list = []
    for a, b, o, arom in component["bonds"]:
        if a not in index or b not in index:
            continue
        i, j = index[a], index[b]
        adj[i].append(j); adj[j].append(i)
        order[frozenset((i, j))] = o
        bond_list.append((i, j, o))
        if str(arom).upper().startswith("Y"):
            aromatic.update((i, j))
    types = [_sybyl(k, elements, adj, order, aromatic) for k in range(len(names))]

    with open(path, "w") as f:
        f.write("@<TRIPOS>MOLECULE\n")
        f.write(f"{resname.upper()}\n")
        f.write(f"{len(names):5d}{len(bond_list):6d}     1     0     0\n")
        f.write("SMALL\nNO_CHARGES\n\n\n")
        f.write("@<TRIPOS>ATOM\n")
        for k, (nm, xyz, t) in enumerate(zip(names, coords, types), start=1):
            f.write(f"{k:7d} {nm:<8s}{xyz[0]:10.4f}{xyz[1]:10.4f}{xyz[2]:10.4f} "
                    f"{t:<6s}{1:5d} {resname.upper():<8s}{0.0:10.4f}\n")
        f.write("@<TRIPOS>BOND\n")
        for k, (i, j, o) in enumerate(bond_list, start=1):
            f.write(f"{k:6d}{i+1:6d}{j+1:6d}{o:5d}\n")
    nH = sum(1 for e in elements if e == "H")
    return {"atoms": len(names), "heavy": len(names) - nH, "hydrogens": nH,
            "bonds": len(bond_list), "aromatic_atoms": len(aromatic)}


def check_stream_file(str_path: str, spec_atom_names: Sequence[str],
                      resname: Optional[str] = None) -> Dict[str, object]:
    """Validate a returned stream file before anything is scored with it."""
    import charmm_params as cp

    text = open(str_path).read()
    lib, nb, dih = cp.parse_cgenff_str(text)
    if not lib.residues:
        raise LigandPrepError(
            f"{os.path.basename(str_path)} holds no RESI block; it does not look "
            "like a CGenFF stream file")
    if resname and resname.upper() in lib.residues:
        resi = resname.upper()
    elif len(lib.residues) == 1:
        resi = next(iter(lib.residues))
    else:
        raise LigandPrepError(
            f"{os.path.basename(str_path)} holds {', '.join(sorted(lib.residues))}; "
            "say which with --resname")
    entry = lib.residues[resi]
    want = [n.upper() for n in spec_atom_names]
    absent = [n for n in want if n not in entry]
    lps = [d for d in cp.parse_lonepairs(text) if not d.get("unsupported")]
    pens = cp.cgenff_penalties(text)
    charge = sum(v[1] for v in entry.values())
    return {"resname": resi, "version": cp.cgenff_version(text),
            "atoms": len(entry), "spec_atoms": len(want), "absent": absent,
            "lone_pairs": [str(d["name"]) for d in lps],
            "penalties": pens, "net_charge": charge,
            "types": sorted({t for t, _q in entry.values()}),
            "extra_params": {"lj_types": len(nb.eps), "dihedral_keys": len(dih)}}


def upload_instructions(mol2_paths: Sequence[str], out_dir: str) -> List[str]:
    """What the user has to do, in the fewest words that still say it."""
    names = ", ".join(os.path.basename(p) for p in mol2_paths)
    return [
        f"Upload to {CGENFF_URL} (free academic account), one file at a time:",
        f"   {names}",
        "Leave the options at their defaults and leave 'Guess bond orders from",
        "connectivity' UNCHECKED: the orders in these files come from the curated",
        "PDB chemical component definitions, so re-guessing them from geometry",
        "would only make them worse.",
        f"Save each returned .str into {out_dir}/ under the ligand's own name,",
        "then run 'cgenff --check' to validate it.  This is once per molecule: the",
        "file is cached and never fetched again.",
    ]

# START HERE

A command-line tool for cyclic coordinate descent (CCD) closure of PROTAC linkers with the target protein and E3 ligase attached. It relies strictly on geometry using NumPy and Biopython, without Rosetta, OpenMM, energy functions, or Monte Carlo sampling.

## 1. Prerequisites

Install Python 3 along with `numpy` and `biopython`:

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

* **Windows:** Invoke `.venv\Scripts\python.exe` directly for every command to avoid execution-policy errors blocking `Activate.ps1`.
* **macOS / Linux:** Use `.venv/bin/python`.

Both commands are abbreviated as `PY` in the examples below. Python 3.10 through 3.13 are recommended, as `numpy` and `biopython` may lack prebuilt wheels for Python 3.14.

## 2. Quickstart Commands

**1. Verify the math** (no input files required):
```bash
PY protac_ccd.py selftest --spec specs/synthetic_8joint.json
```
Runs six checks on a synthetic chain, including comparing the closed-form rotation angle against a 20,000-point brute-force scan.

**2. Build a control file** from a structure and three anchor atoms you select:
```bash
PY protac_ccd.py make-spec --pdb data/5t35.pdb --chain D --resname 759 \
    --resseq 301 --anchors CAB CL1 NBJ --out specs/my_mz1.json
```
Reads the ligand, infers bond connectivity, identifies rotatable torsions, and writes the JSON control file. Anchors are never selected automatically.

**3. Inspect the control file:**
```bash
PY protac_ccd.py info --spec specs/my_mz1.json
```

**4. Close the linker** from a fully extended conformation (all rotatable torsions set to 180°):
```bash
PY protac_ccd.py close --spec specs/my_mz1.json --start extended \
    --out output/closed.pdb --trajectory output/search.pdb
```
The trajectory file stores one model per pass and can be animated in ChimeraX or PyMOL.

**5. Sample distinct conformations** for a single target:
```bash
PY protac_ccd.py sample --spec specs/my_mz1.json --trials 60 \
    --out output/conformations.pdb
```
For MZ1, all 60 random starts close and yield 54 structurally distinct conformations (differing by up to 6.4 Å all-atom RMSD) while keeping the anchors within tolerance of the target points.

## 3. Control Files

Control files are stored in `specs/`. Review `specs/ANNOTATED_TEMPLATE.json`—a working control file for MZ1 with inline documentation—in any text editor. Keys starting with an underscore are treated as comments and ignored by the solver.

| Field | Description |
| :--- | :--- |
| `anchors` | Atom names of the three atoms the linker must position onto the target points. All three must belong to the same rigid fragment, and none may sit on a rotatable bond axis. Space them as widely as possible (see Section 6). |
| `rotatable_bonds` | List of 0-based atom index pairs referencing `atom_names`. Remove a pair to freeze that bond, or add one to allow rotation. The second atom in each pair must be the one closer to the anchors. |
| `rmsd_tolerance` | Convergence threshold for anchor-to-target RMSD in Ångströms (`0.5` by default). |
| `max_iterations` | Maximum number of passes over the rotatable bond list before aborting. |
| `proteins` | Chain assignments for the target protein and E3 ligase. Update these to select another copy in the asymmetric unit or point to a different PDB file. |

Leave `atom_names`, `bonds`, and `source` unmodified, as they are parsed directly from the input structure and must remain consistent. To use a different ligand, run `make-spec` rather than editing these fields manually. If an invalid anchor set is provided, the tool exits and prints valid rigid atom groups.

## 4. Using a Custom Structure

Place your PDB file in `data/` and list its contents:

```bash
PY protac_ccd.py ligands --pdb data/7khh.pdb
```

```text
protein chains   A (823 atoms), B (714 atoms), C (1223 atoms), D (1072 atoms)
candidate ligands (>= 20 heavy atoms, solvent removed):
  --resname WEP --chain C --resseq 301    77 atoms   N-[11-({7-(3,5-DIFLUO...
atom names in WEP 301 chain C (pick three for --anchors):
  C5    C11   C7    C8    C9    C10   C12   C13   C3    C1    C15   C17
  ...
```

Copy the printed flags and three widely spaced anchor atom names from one warhead into `make-spec`:

```bash
PY protac_ccd.py make-spec --pdb data/7khh.pdb --chain C --resname WEP \
    --resseq 301 --anchors C53 C67 C80 --out specs/my_wep.json
```

All six benchmark structures and their control files are already included in `data/` and `specs/`.

## 5. Attaching Proteins

Both proteins are treated as rigid bodies. The protein bound to the root end of the linker remains stationary, while the protein bound to the anchor end undergoes a rigid-body move. CCD closes the linker onto the moved warhead anchors, and the mobile protein is placed using that exact rigid transform. Arrangements the linker cannot span are rejected without energy scoring or minimization.

```bash
PY protac_ccd.py attach --spec specs/my_mz1.json \
    --fixed-chains B C D --mobile-chains A --out specs/my_complex.json

PY protac_ccd.py move --spec specs/my_complex.json --rotation 15 \
    --translation 2 --rmsd-tolerance 0.05 --out output/complex.pdb

PY protac_ccd.py scan --spec specs/my_complex.json --trials 60 \
    --rotation 90 --translation 15 --rmsd-tolerance 0.05
```

In `5T35`, VHL, Elongin B, and Elongin C stay fixed while BRD4 moves because the anchors lie on the JQ1 warhead. Reversing the fixed and mobile chain assignments causes an error, as moving the protein at the stationary root does not alter the target geometry.

`scan` estimates the fraction of random rigid-body moves the linker can bridge. Acceptance rates for MZ1 in `5T35`:

| Rigid-Body Move | Accepted |
| :--- | :--- |
| 20° / 4 Å | 100% |
| 45° / 8 Å | 96.7% |
| 90° / 15 Å | 71.7% |
| 180° / 25 Å | 36.7% |
| 180° / 40 Å | 28.3% |

## 6. Choosing a Tolerance for Protein Complexes

Because the three anchor atoms form a small triangle relative to an entire protein, minor angular deviations at the anchors translate into much larger positional shifts across the protein body. Measured on a single fixed move of BRD4:

| Anchor Tolerance | Protein Pose Error |
| :--- | :--- |
| 0.5 Å | 6.77 Å |
| 0.25 Å | 3.39 Å |
| 0.1 Å | 1.39 Å |
| 0.05 Å | 0.70 Å |

Protein pose error scales linearly with anchor RMSD (~14× for this anchor triangle). Increasing the anchor triangle area from 12.6 Å² to 30.6 Å² reduces the error at a 0.5 Å tolerance from 6.77 Å to 2.45 Å, while tightening the tolerance to 0.05 Å increases solver runtime only modestly (from 36 to 96 passes). Use `0.5` Å for linker-only runs and `0.05` Å once proteins are attached.

## 7. Repository Layout

* `protac_ccd.py`: Main CLI entry point with nine subcommands.
* `src/`: Core library (`ccd_linker.py`, `linker_spec.py`, `protein_bodies.py`).
* `specs/`: Control files, including `ANNOTATED_TEMPLATE.json`.
* `data/`: Six benchmark structures from RCSB.
* `example_output/`: Reference outputs for comparison.
* `output/`: Default directory for generated files.
* `tests/`: Automated suite of 42 tests (`PY -m pytest tests -q`).
* `scripts/`: Analysis scripts used to generate `report.md`.
* `report.md`: Detailed technical write-up and benchmarks.
* `README.md`: Full command reference.

## 8. Limitations

An accepted closure indicates geometric feasibility only, not physical validity. `protac-ccd` does not check for steric clashes, torsional strain, solvation, or interaction energies, and ignores hydrogen atoms by default. While it reports the closest approach distance between the two proteins, it never rejects poses based on clashes; downstream scoring, minimization, or Monte Carlo refinement should handle physical validation.

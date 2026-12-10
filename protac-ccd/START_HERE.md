# START HERE

Cyclic coordinate descent closure of a PROTAC linker, with the target protein
and the E3 ligase attached. Pure geometry. No Rosetta, no OpenMM, no energy
function, no Monte Carlo.

---

## 1. What you need

Python 3 plus two packages, numpy and biopython.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Windows call `.venv\Scripts\python.exe` directly for every command. That
avoids `Activate.ps1`, which Windows blocks by default with "running scripts is
disabled on this system". On Mac or Linux use `.venv/bin/python`. Below I write
that interpreter as **PY**.

Python 3.10 to 3.13 is safest. numpy and biopython may not have wheels for 3.14
yet; if the install fails, rebuild the environment on 3.12 or 3.13.

---

## 2. Five commands to see it work

**Check the math.** No input file needed.
```
PY protac_ccd.py selftest --spec specs/synthetic_8joint.json
```
Six checks on a synthetic chain. The one that matters compares the closed-form
rotation angle against a brute-force scan of 20,000 angles.

**Build a control file** from a structure and three anchor atoms you choose.
```
PY protac_ccd.py make-spec --pdb data/5t35.pdb --chain D --resname 759 \
    --resseq 301 --anchors CAB CL1 NBJ --out specs/my_mz1.json
```
It reads the ligand, infers the bonds, decides which torsions are free, and
writes the JSON. It never chooses the anchors for you.

**Inspect it.**
```
PY protac_ccd.py info --spec specs/my_mz1.json
```

**Close the linker**, starting fully extended with every torsion at 180 degrees.
```
PY protac_ccd.py close --spec specs/my_mz1.json --start extended \
    --out output/closed.pdb --trajectory output/search.pdb
```
The trajectory file holds one model per pass. Play it in ChimeraX to watch the
linker reel in from full extension.

**Count the distinct solutions** for one target.
```
PY protac_ccd.py sample --spec specs/my_mz1.json --trials 60 \
    --out output/conformations.pdb
```
For MZ1 all 60 random starts closed and gave 54 structurally distinct
conformations, differing by up to 6.4 A, while the anchors stayed within
tolerance of the same three points.

---

## 3. The control files, and what you may edit

They live in `specs/`. Start with **`specs/ANNOTATED_TEMPLATE.json`**, a working
control file for MZ1 with the documentation written inside it. Open it in any
text editor. Keys beginning with an underscore are notes and the program ignores
them, so you can add your own.

| field | what it does |
|---|---|
| `anchors` | The three atoms the linker must deliver to a target point, as atom names. They must lie in the same rigid piece of the molecule, and none may sit on a rotatable bond axis. Spread them out, for the reason in section 6. |
| `rotatable_bonds` | The torsions the search may turn, as pairs of 0-based indices into `atom_names`. Delete a pair to freeze that bond, add one to free it. The second atom of each pair must be the one nearer the anchors. |
| `rmsd_tolerance` | How close the anchors must come before the closure counts, in angstrom. 0.5 is the value from the paper. |
| `max_iterations` | Give up after this many sweeps through the bond list. |
| `proteins` | The target protein and the E3 ligase, by chain. Change the chains to use the other copy in the asymmetric unit, or point `pdb` at your own file. |

Leave `atom_names`, `bonds` and `source` alone. They are read from the structure
and must stay consistent with each other. To change molecule, re-run `make-spec`
rather than editing by hand.

If a choice is invalid the program refuses and prints the atoms that would work,
so a bad guess is the fastest way to find a good set.

---

## 4. Testing a structure of your own

Put the PDB in `data/`, then ask the program what is in it:

```
PY protac_ccd.py ligands --pdb data/7khh.pdb
```

```
protein chains   A (823 atoms), B (714 atoms), C (1223 atoms), D (1072 atoms)
candidate ligands (>= 20 heavy atoms, solvent removed):
  --resname WEP --chain C --resseq 301    77 atoms   N-[11-({7-(3,5-DIFLUO...
atom names in WEP 301 chain C (pick three for --anchors):
  C5    C11   C7    C8    C9    C10   C12   C13   C3    C1    C15   C17
  ...
```

It gives you the exact flags to paste in, and the atom names to choose anchors
from. Then:

```
PY protac_ccd.py make-spec --pdb data/7khh.pdb --chain C --resname WEP \
    --resseq 301 --anchors C53 C67 C80 --out specs/my_wep.json
```

Pick the three anchors from one warhead and as far apart as that warhead allows.

The six structures from the paper are already in `data/`, with control files in
`specs/`, so you can also start from one of those.

---

## 5. The proteins

Both proteins are rigid. The one bonded to the **root** end of the linker stays
fixed. The one bonded to the **anchor** end takes a rigid-body move, its warhead
carries the three target points with it, CCD closes the linker onto them, and
the protein is then placed by the exact transform the warhead underwent. A move
the linker cannot span is rejected. No scoring, no minimisation, no Monte Carlo.

```
PY protac_ccd.py attach --spec specs/my_mz1.json \
    --fixed-chains B C D --mobile-chains A --out specs/my_complex.json
PY protac_ccd.py move --spec specs/my_complex.json --rotation 15 \
    --translation 2 --rmsd-tolerance 0.05 --out output/complex.pdb
PY protac_ccd.py scan --spec specs/my_complex.json --trials 60 \
    --rotation 90 --translation 15 --rmsd-tolerance 0.05
```

For 5T35 the VHL, Elongin B and Elongin C chains stay fixed and BRD4 moves,
because the anchors sit on the JQ1 warhead. Give the two the wrong way round and
it refuses, since moving the protein bonded to the fixed end moves nothing the
linker can answer.

`scan` reports the fraction of random protein arrangements the linker can
bridge. For MZ1 in 5T35:

| rigid-body move | accepted |
|---|---|
| 20 deg / 4 A | 100% |
| 45 deg / 8 A | 96.7% |
| 90 deg / 15 A | 71.7% |
| 180 deg / 25 A | 36.7% |
| 180 deg / 40 A | 28.3% |

---

## 6. Use a tighter tolerance once proteins are attached

The 0.5 A tolerance applies to the three anchor atoms, and a protein is much
larger than the triangle those atoms form, so the same angular error arrives
magnified at the protein. Measured on one fixed move of BRD4:

| anchor tolerance | protein pose error |
|---|---|
| 0.5 A | 6.77 A |
| 0.25 A | 3.39 A |
| 0.1 A | 1.39 A |
| 0.05 A | 0.70 A |

The relationship is linear, about 14x the anchor RMSD for that anchor triangle.
Widening the triangle from 12.6 to 30.6 square angstrom cut the error at 0.5 A
from 6.77 A to 2.45 A. So a tighter tolerance and wider anchors both help.
Tightening to 0.05 A cost 96 passes instead of 36.

Suggested: 0.5 A for linker-only work, about 0.05 A once proteins are attached.

---

## 7. What is in the folder

```
protac_ccd.py        the program, nine subcommands
src/                 the library: ccd_linker.py, linker_spec.py, protein_bodies.py
specs/               control files, including ANNOTATED_TEMPLATE.json
data/                the six benchmark structures from the paper
example_output/      results from our run, to compare against
output/              empty; your results land here
tests/               42 tests:  PY -m pytest tests -q
scripts/             the drivers that produced report.md
report.md            the full write-up of both layers
README.md            the detailed reference
```

---

## 8. What this does not do

An accepted closure is **geometrically** valid, not physically valid. There is
no clash detection, no torsion strain, no solvation and no energy of any kind,
and hydrogens are excluded. The program reports the closest approach between the
two proteins but never rejects on it, since clashes belong to the minimisation
step. Scoring and Monte Carlo are the next layer.

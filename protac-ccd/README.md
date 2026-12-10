# protac-ccd

Cyclic coordinate descent closure of a PROTAC linker, as a standalone
command-line program. No Rosetta, no OpenMM, no energy function — the geometry
is numpy, the structure I/O is Biopython.

Given a ligand and three anchor atoms **you choose**, it answers one question:
can the linker place those three atoms on three target points, and if so, in how
many different ways? That is the move filter a ternary-complex search needs —
reject any protein arrangement the linker cannot bridge.

---

## 1. Install

Python 3.9 or newer.

```powershell
cd $HOME\Desktop\protac-ccd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run every command through that interpreter:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py protac_ccd.py selftest --spec specs/synthetic_8joint.json
```

Calling `python.exe` directly avoids `Activate.ps1`, which Windows blocks by
default with "running scripts is disabled on this system". If you would rather
activate the environment normally, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first; that applies
only to the open window. You can also skip the virtual environment entirely and
`pip install numpy biopython` against your system Python.

Linux / macOS / WSL:

```bash
cd ~/Desktop/protac-ccd
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Two dependencies: `numpy` and `biopython`. Nothing else.

---

## 2. Thirty-second check that it works

```powershell
python protac_ccd.py selftest --spec specs/synthetic_8joint.json
```

Six checks run against a synthetic chain, no PDB needed: the closed-form
rotation angle beats a 20,000-point brute-force scan, extension puts every
torsion at 180° without changing a bond length, no conformation exceeds the
reach bound, a reachable target closes, and an impossible one is refused at its
geometric floor. It prints `ALL CHECKS PASSED`.

---

## 3. The workflow, on your own molecule

### Step 1 — build the control file

You give it a PDB, the ligand to use, and **three atom names**. It writes the
JSON control file. Picking the anchors is your decision; the program will not
choose for you.

```powershell
python protac_ccd.py make-spec `
    --pdb data\5t35.pdb --chain D --resname 759 --resseq 301 `
    --anchors CAB CL1 NBJ `
    --out specs\my_mz1.json
```

```
wrote specs\my_mz1.json
  residue        759 301 chain D: 69 heavy atoms, 75 bonds
  anchors        CAB CL1 NBJ  (triangle area 12.6 A^2)
  rotatable      16 torsions, root atom CBC
  held fixed     8 conjugated/amide, 1 off-path
  anchors rigid  True   reach bound 33.0 A (crystal 11.1 A)
```

The three anchors must be **mutually rigid** — all in the same rigid piece of
the molecule — otherwise a torsion would change the shape of the anchor
triangle and the problem would be ill-posed. If you pick badly it refuses and
lists atoms you *can* use:

```powershell
python protac_ccd.py make-spec --pdb data\5t35.pdb --chain D `
    --resname 759 --resseq 301 --anchors CAB CL1 CAA --out specs\bad.json
```

```
error: the three anchor atoms are not mutually rigid -- they lie in
       different rigid fragments, ...
       Pick all three from one fragment, for example from the largest (23 atoms):
         CCL NBH CCG NBK NBJ CCB CAB NCP CCJ SBS CCC CAC CCD CAD CCI CBX CCE ...
```

To see every atom name in a ligand before choosing, open the PDB and look at
the `HETATM` lines for that residue, or run `make-spec` with any three names —
the error message prints the candidates.

The control file is plain JSON and is meant to be edited: the atom list, the
connectivity, the `rotatable_bonds` and the `anchors` are all there, and
re-running uses whatever you change.

### Step 2 — look at what you got

```powershell
python protac_ccd.py info --spec specs\my_mz1.json --span
```

`reach bound` is a rigorous limit — no torsion conformation can put the anchor
centroid further than that from the root. `attainable span` (with `--span`) is
what a multi-start search actually reaches. A target beyond the bound is
provably unreachable; the program says so before it starts.

### Step 3 — close it

The search starts from the **fully extended linker**, every rotatable torsion
at 180°, so the result does not inherit the deposited conformation.

```powershell
python protac_ccd.py close --spec specs\my_mz1.json `
    --start extended `
    --out output\mz1_closed.pdb --trajectory output\mz1_search.pdb
```

```
start            fully extended linker (every rotatable torsion at 180 deg)
targets          the spec's own (crystal) anchor positions
geometric floor  0.000 A
target distance  11.10 A from root, bound 33.01 A
initial RMSD     26.709 A
result           CLOSED (converged) after 28 passes, 440 bond rotations
final RMSD       0.500 A  (tolerance 0.5 A)
```

`--trajectory` writes one model per pass; open it in ChimeraX or PyMOL and play
it to watch the linker reel itself in from full extension.

Exit code is `0` when it closes and `1` when it refuses, so it drops into a
shell loop or a Monte Carlo wrapper directly.

### Step 4 — how many different ways can it close?

CCD returns one answer per run. The protocol in the paper randomises the
starting linker conformation, closes each, and keeps the best. `sample` does
exactly that and then counts how many of the results are genuinely **different**
structures rather than the same one found repeatedly.

```powershell
python protac_ccd.py sample --spec specs\my_mz1.json --trials 60 `
    --out output\mz1_conformations.pdb --csv output\mz1_sample.csv
```

```
trials           60
closed           60  (100%)
distinct         54 conformations at a 1 A cutoff
pairwise RMSD    min 0.72 A, median 3.02 A, max 6.40 A
anchor spread    max 0.968 A  (all within tolerance of the same target)
```

Read that as: the same three target points are satisfied by 54 structurally
distinct linker conformations, differing by up to 6.4 Å all-atom, while every
one of them puts the anchors within tolerance of the same targets. The output
PDB holds one model per distinct conformation.

Conformations are compared **without superposition**, because the molecule is
rooted — the atoms on the far side of the first torsion never move, so two
closures are already in a common frame and superimposing them would hide real
differences.

---

## 4. Targets other than the crystal pose

By default the targets are the anchor atoms' own positions in the input
structure. Three other ways to set them:

| option | meaning |
|---|---|
| `--targets x y z x y z x y z` | nine numbers, one triple per anchor |
| `--targets-pdb FILE --targets-chain C --targets-resname R --targets-resseq N` | take the same three atom names from another structure |
| `--targets-atoms A B C` | with `--targets-pdb`, use different atom names there |

A worked refusal, using the second copy of the same PROTAC in 5T35 (chain H)
as the target for the chain D linker:

```powershell
python protac_ccd.py close --spec specs\my_mz1.json --start extended `
    --targets-pdb data\5t35.pdb --targets-chain H `
    --targets-resname 759 --targets-resseq 301
```

```
target distance  64.34 A from root, bound 33.01 A (beyond reach: NO closure exists)
result           REFUSED (stalled) after 107 passes, 1712 bond rotations
final RMSD       38.176 A  (tolerance 0.5 A)
```

The two copies sit 64 Å apart in the crystal and the linker reaches 33 Å at
most, so the refusal is certain rather than a search failure — and the program
says which it is before running.

---

## 6. Subcommand reference

```
protac_ccd.py make-spec   --pdb --chain [--resname --resseq --altloc]
                          --anchors A B C --out
                          [--root-atom --tolerance --allow-conjugated
                           --include-hydrogens --rmsd-tolerance
                           --max-iterations --min-triangle-area --name]

protac_ccd.py info        --spec [--span --span-starts --seed]

protac_ccd.py close       --spec [--start extended|crystal|random] [--randomize]
                          [target options] [--displace --displace-translation]
                          [--out --trajectory --rmsd-tolerance
                           --max-iterations --stall-passes --seed]

protac_ccd.py sample      --spec [--trials] [target options] [--randomize]
                          [--rmsd-cluster --out --csv --max-models
                           --rmsd-tolerance --max-iterations --stall-passes --seed]

protac_ccd.py attach      --spec --fixed-chains C.. --mobile-chains C..
                          [--fixed-pdb --mobile-pdb --fixed-name --mobile-name --out]

protac_ccd.py move        --spec [--rotation --translation --pivot --start
                           --rmsd-tolerance --max-iterations --stall-passes
                           --seed --out]

protac_ccd.py scan        --spec --trials [move options] [--csv --out-dir
                           --max-write]

protac_ccd.py selftest    --spec [--seed]
```

Useful flags:

- `--stall-passes N` — give up after N passes with no improvement. Refusals cost
  a median 217 passes instead of the full 10,000 cap, with no change to which
  trials succeed (checked on 560 paired runs).
- `--rmsd-tolerance` — convergence threshold in Å, default 0.5.
- `--allow-conjugated` — also rotate amide and conjugated bonds, which are held
  fixed by default because they are not freely rotatable.
- `--root-atom` — fix which end of the molecule stays put; by default it is the
  rigid fragment furthest from your anchors.

---

## 7. What is in the box

```
protac_ccd.py        the command-line program
src/ccd_linker.py    the library: CCD, geometry, feasibility bounds, PDB output
src/linker_spec.py   bond perception and linker-path analysis
src/protein_bodies.py  rigid protein bodies for layer two
specs/               ready-made control files for the six benchmark systems,
                     plus ANNOTATED_TEMPLATE.json explaining every field
data/                the six benchmark PDBs, as downloaded from RCSB
tests/               38 pytest tests
scripts/             the research drivers behind report.md (benchmarks,
                     refusal test, figures) — not needed for normal use
report.md            the full write-up: method, benchmark, refusal test
output/              where the examples write their results
```

Run the test suite with `python -m pytest tests -q` (needs `pip install pytest`).

Benchmark specs are named by ligand and PDB: `mz1_5t35_auto.json` (5T35),
`rn6_6boy.json` (6BOY), `fx8_6hay.json` (6HAY), `rn3_6bn7.json` (6BN7),
`tky_6w8i.json` (6W8I), `wep_7khh.json` (7KHH).

---

## 8. Layer two: adding the two proteins

Layer one closes a linker in isolation. Layer two attaches the target protein
and the E3 ligase and asks the question the search actually needs answered:
**given this arrangement of the two proteins, can the linker span it?** The two
proteins are rigid, one is held fixed, the other is given a rigid-body move, and
the linker is closed onto it by the same CCD. A move the linker cannot span is
rejected. There is no energy function, no scoring and no Monte Carlo at this
layer.

### Attach the proteins

The protein holding the **root** end of the linker is fixed. The protein holding
the **anchor** end is mobile, because that is the end the linker swings. For
5T35 the JQ1 warhead sits in BRD4 and the other warhead sits in VHL, and our
anchors are on the JQ1 end, so BRD4 moves and the VHL complex stays put:

```powershell
& $py protac_ccd.py attach --spec specs\my_mz1.json `
    --fixed-chains B C D --mobile-chains A `
    --fixed-name "VHL-ElonginB-ElonginC (E3 ligase)" `
    --mobile-name "BRD4 bromodomain (target)" `
    --out specs\my_complex.json
```

```
  fixed    VHL-ElonginB-ElonginC (E3 ligase) chains B,C,D: 2718 atoms (holds the root end, 4.0 A away)
  mobile   BRD4 bromodomain (target) chains A: 885 atoms (holds the anchor end, 2.0 A away)
  contact  closest approach between them is 2.80 A in this structure
```

Get the two the wrong way round and it refuses, because moving the protein bonded
to the fixed end would move nothing the linker can respond to.

### One move

```powershell
& $py protac_ccd.py move --spec specs\my_complex.json `
    --rotation 15 --translation 2 --rmsd-tolerance 0.05 `
    --out output\complex_moved.pdb
```

BRD4 is rotated and translated, the warhead it holds carries the three target
points with it, CCD closes the linker onto them, and the protein is then placed
by the exact rigid transform the anchor fragment underwent. The output PDB holds
the fixed protein, the closed linker as chain L, and the moved protein.

### Many moves

```powershell
& $py protac_ccd.py scan --spec specs\my_complex.json --trials 60 `
    --rotation 90 --translation 15 --rmsd-tolerance 0.05 --csv output\scan.csv
```

This is the number the method exists to produce: the fraction of protein
arrangements the linker can actually bridge. For MZ1 in 5T35:

| rigid-body move | accepted |
|---|---|
| 20 deg / 4 A | 100% |
| 45 deg / 8 A | 96.7% |
| 90 deg / 15 A | 71.7% |
| 180 deg / 25 A | 36.7% |
| 180 deg / 40 A | 28.3% |

Small rearrangements are all reachable, so near the crystal pose the linker is
not the limiting factor. Once the rearrangement is large, the linker rejects
most of what a blind docking search would propose, which is the point: those
arrangements never need to be scored.

### Set the tolerance tighter than 0.5 A when proteins are attached

The 0.5 A convergence tolerance is a tolerance on the **three anchor atoms**, and
the protein is much larger than the triangle they form, so the same angular slop
appears magnified at the protein. Measured on MZ1 in 5T35 for one fixed move:

| anchor tolerance | protein pose error, 12.6 A^2 triangle | 30.6 A^2 triangle |
|---|---|---|
| 0.5 A | 6.77 A | 2.45 A |
| 0.25 A | 3.39 A | |
| 0.1 A | 1.39 A | |
| 0.05 A | 0.70 A | 0.23 A |

The relationship is linear, roughly 14x the anchor RMSD for the narrower anchor
triangle and about 5x for the wider one. Two levers follow: tighten
`--rmsd-tolerance` (0.05 A costs about 96 passes instead of 36, which is
nothing), and spread the anchors as widely as the warhead allows. Use 0.5 A for
linker-only work, where it is a tolerance on exactly the thing you measure.

---

## 9. What this does not do

An accepted closure is **geometrically** valid, not physically valid. There is
no clash detection, no torsion strain, no solvation, no energy of any kind, and
hydrogens are excluded by default. Two atoms may overlap in a structure this
program calls closed. Scoring and minimisation belong to the next layer; this
one decides only whether the linker can span the gap at all.

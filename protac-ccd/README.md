# protac-ccd

A standalone command-line tool for modelling PROTAC ternary complexes, built in layers. Cyclic coordinate descent (CCD) closes the linker, rigid-body moves place the two proteins, a CHARMM energy function scores the arrangement, and simulated annealing searches over it. The geometry is NumPy and Biopython; the energy adds SciPy, and OpenMM for hydrogen placement and as a second, independent implementation of the same energy.

Given a ligand and three anchor atoms you select, `protac-ccd` determines whether the linker can position those three atoms onto three target points, and how many distinct conformations can achieve it. That acts as a geometric filter during ternary-complex searches to quickly rule out protein arrangements the linker cannot bridge. Arrangements that survive the filter can then be scored and searched.

The energy function and the Monte Carlo protocol follow Villegas JA, Vaid TM, Johnson ME, Moore TW, "Mapping the energy landscape of PROTAC-mediated protein-protein interactions", *Computational and Structural Biotechnology Journal* 21 (2023) 1885-1892, [doi:10.1016/j.csbj.2023.02.049](https://doi.org/10.1016/j.csbj.2023.02.049). Section 7 below says exactly which parts are reproduced and which are approximated.

## 1. Installation

Requires Python 3.9 or newer. Geometry needs `numpy` and `biopython`. Scoring also needs `scipy`, and `openmm` for building hydrogens onto crystal structures.

### Windows (PowerShell)

```powershell
cd $HOME\Desktop\protac-ccd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run commands directly through the virtual environment's Python executable to avoid Windows script-execution policies blocking `Activate.ps1`:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py protac_ccd.py selftest --spec specs/synthetic_8joint.json
```

(Alternatively, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` to activate the environment normally in your current terminal, or install the dependencies globally.)

### Linux / macOS / WSL

```bash
cd ~/Desktop/protac-ccd
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Quick Verification

Run the built-in self-test against a synthetic chain (no PDB file required):

```bash
python protac_ccd.py selftest --spec specs/synthetic_8joint.json
```

This runs seven checks:

1. the three anchors are mutually rigid
2. the closed-form rotation angle matches a 20,000-point brute-force scan
3. full extension sets every rotatable torsion to 180 degrees
4. extension preserves every bond length
5. no conformation exceeds the reach bound
6. a reachable target closes
7. a geometrically impossible target is refused

It will output `ALL CHECKS PASSED`.

## 3. Basic Workflow

### Step 1: Build the control file

Provide a PDB file, the target ligand, and three anchor atom names to generate a JSON control file. You must choose the anchors yourself.

```bash
python protac_ccd.py make-spec \
  --pdb data/5t35.pdb --chain D --resname 759 --resseq 301 \
  --anchors CAB CL1 NBJ \
  --out specs/my_mz1.json
```

Output:

```text
wrote specs/my_mz1.json
  residue        759 301 chain D: 69 heavy atoms, 75 bonds
  anchors        CAB CL1 NBJ  (triangle area 12.6 A^2)
  rotatable      16 torsions, root atom CBC
  held fixed     8 conjugated/amide, 1 off-path
  anchors rigid  True   reach bound 33.0 A (crystal 11.1 A)
```

All three anchor atoms must belong to the same rigid fragment of the molecule so that rotatable bonds do not distort the triangle they form. If you select atoms across different rigid fragments, the tool will exit and list valid atom groups:

```bash
python protac_ccd.py make-spec --pdb data/5t35.pdb --chain D \
  --resname 759 --resseq 301 --anchors CAB CL1 CAA --out specs/bad.json
```

```text
error: the three anchor atoms are not mutually rigid -- they lie in
       different rigid fragments, ...
       Pick all three from one fragment, for example from the largest (23 atoms):
         CCL NBH CCG NBK NBJ CCB CAB NCP CCJ SBS CCC CAC CCD CAD CCI CBX CCE ...
```

To check available atom names beforehand, inspect the HETATM records in your PDB file, or run `make-spec` with placeholder names to print the valid groups. The resulting JSON file is human-readable and can be edited manually to adjust atom lists, connectivity, rotatable bonds, or anchors.

### Step 2: Inspect reach bounds

```bash
python protac_ccd.py info --spec specs/my_mz1.json --span
```

- **Reach bound:** The strict mathematical limit of how far the anchor centroid can reach from the root atom. Targets beyond this distance are impossible to bridge, and the program will reject them immediately.
- **Attainable span (`--span`):** The practical reach found via a multi-start search.

### Step 3: Close the linker

By default, the search starts from a fully extended linker (all rotatable torsions set to 180 degrees) so the result is unbiased by the crystal structure.

```bash
python protac_ccd.py close --spec specs/my_mz1.json \
  --start extended \
  --out output/mz1_closed.pdb --trajectory output/mz1_search.pdb
```

Output:

```text
start            fully extended linker (every rotatable torsion at 180 deg)
targets          the spec's own (crystal) anchor positions
geometric floor  0.000 A
target distance  11.10 A from root, bound 33.01 A
initial RMSD     26.709 A
result           CLOSED (converged) after 28 passes, 440 bond rotations
final RMSD       0.500 A  (tolerance 0.5 A)
```

Using `--trajectory` saves each pass as a separate model in the PDB file, allowing you to animate the closure in PyMOL or ChimeraX. The command returns exit code 0 on closure and 1 on refusal, making it easy to integrate into shell scripts or Monte Carlo loops.

### Step 4: Sample multiple conformations

Because a single CCD run returns only one solution, use `sample` to randomize the starting linker conformation across multiple trials and cluster the distinct closures.

```bash
python protac_ccd.py sample --spec specs/my_mz1.json --trials 60 \
  --out output/mz1_conformations.pdb --csv output/mz1_sample.csv
```

Output:

```text
trials           60
closed           60  (100%)
distinct         54 conformations at a 1 A cutoff
pairwise RMSD    min 0.72 A, median 3.02 A, max 6.40 A
anchor spread    max 0.968 A  (all within tolerance of the same target)
```

In this example, 54 structurally distinct linker conformations (differing by up to 6.4 A all-atom RMSD) satisfy the same target coordinates. Each distinct conformation is saved as a separate model in the output PDB.

Because the root fragment remains stationary, all conformations already share a common coordinate frame and are compared directly without superposition.

## 4. Setting Custom Targets

If you do not want to close onto the input crystal pose, you can specify alternative targets in three ways:

| Option | Description |
| --- | --- |
| `--targets x y z x y z x y z` | Nine coordinates defining the three target points directly. |
| `--targets-pdb FILE --targets-chain C --targets-resname R --targets-resseq N` | Extracts target coordinates using the same anchor atom names from a different PDB structure. |
| `--targets-atoms A B C` | Used alongside `--targets-pdb` to map onto different atom names in the target structure. |

### Example: Refusing an unreachable target

Here, we use the second copy of the PROTAC in 5T35 (chain H) as the target for the chain D linker:

```bash
python protac_ccd.py close --spec specs/my_mz1.json --start extended \
  --targets-pdb data/5t35.pdb --targets-chain H \
  --targets-resname 759 --targets-resseq 301
```

Output:

```text
target distance  64.34 A from root, bound 33.01 A (beyond reach: NO closure exists)
result           REFUSED (stalled) after 107 passes, 1712 bond rotations
final RMSD       38.176 A  (tolerance 0.5 A)
```

Because the two copies are 64.34 A apart and the linker's maximum reach is 33.01 A, the program immediately flags the target as geometrically unreachable before running.

## 5. Subcommand Reference

```text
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
                           --max-write] [--score] [energy options]

protac_ccd.py cgenff      [--resname | --resname-list | --check FILE.str]
                          [--spec --out-dir]

protac_ccd.py score       --spec [energy options] [--ligand-pdb --conformers
                           --beta --engine numpy|openmm|both --csv]

protac_ccd.py mc          --spec [move options] [energy options]
                          [--steps --runs --t-start --tau --conformers --beta
                           --displace --displace-translation --out --csv]

protac_ccd.py selftest    --spec [--seed]
```

Energy options, shared by `score`, `scan --score` and `mc`:

```text
--cgenff FILE.str          CGenFF stream file for the PROTAC
--charmm-rtf FILE.rtf ...  CHARMM topology files
--charmm-prm FILE.prm ...  CHARMM parameter files
--cutoff 8.0               nonbonded cutoff, Angstrom
--pair-cap 1000.0          cap on each pairwise term, kcal/mol
--ligand-cap 30.0          cap on the PROTAC conformational energy, kcal/mol
--clash-threshold 2.5      distance below which an atom pair counts as clashing
```

All three resolve the parameter files in the same order: the command line first, then the spec's own `parameters` block, then `cgenff/<resname>.str` beside the program. Recording them once with `attach --cgenff --charmm-prm` means `score --spec <spec>` then needs nothing else.

### Common Flags

- `--stall-passes N`: Stops the search early after N passes without improvement. This reduces failed closure attempts to a median of ~217 passes instead of hitting the 10,000-pass cap, without affecting success rates (verified across 560 paired runs).
- `--rmsd-tolerance`: Sets the convergence threshold in Angstroms (default: 0.5).
- `--allow-conjugated`: Allows amide and conjugated bonds to rotate (held rigid by default).
- `--root-atom`: Manually sets the stationary root atom. Defaults to the rigid fragment furthest from the anchors.

## 6. Repository Structure

- `protac_ccd.py`: Main CLI entry point.
- `src/ccd_linker.py`: Core CCD solver, geometry math, reach bounds, and PDB output.
- `src/linker_spec.py`: Bond perception and linker-path analysis.
- `src/protein_bodies.py`: Rigid-body protein handling for ternary complexes.
- `src/charmm_params.py`: Readers for CHARMM `rtf`, `prm` and PSF files, CGenFF stream files, and OpenMM `ffxml`.
- `src/prepare.py`: Builds hydrogens and missing side chains onto crystal structures, and caches the result.
- `src/energy.py`: The paper's energy function in NumPy.
- `src/energy_openmm.py`: The same function through OpenMM's `CustomNonbondedForce`, as an independent check.
- `src/scoring.py`: Assembles a spec, its parameter files and its structures into a scorable complex.
- `src/solvation.py`: C-beta burial geometry for the section 2.4 environmental potential.
- `src/ligand_prep.py`: Builds the mol2 file for the CGenFF server and validates what comes back.
- `src/monte_carlo.py`: Simulated annealing, independent of any protein or force field.
- `cgenff/`: CGenFF stream files for the six benchmark PROTACs, generated on the web server.
- `params/`: CHARMM parameter files. Not in the repository; see `params/README.md` for the download.
- `specs/`: Pre-built control files for six benchmark systems, plus `ANNOTATED_TEMPLATE.json` documenting all fields.
- `data/`: Benchmark PDB files downloaded from RCSB.
- `tests/`: Pytest suite (119 tests). Run with `python -m pytest tests -q`.
- `scripts/`: Analysis scripts used to generate benchmarks and figures for `report.md`.
- `report.md`: Detailed write-up covering methodology, benchmarks, and refusal tests.
- `output/`: Default directory for generated files.

Benchmark specs included: `mz1_5t35.json` (5T35), `rn6_6boy.json` (6BOY), `fx8_6hay.json` (6HAY), `rn3_6bn7.json` (6BN7), `tky_6w8i.json` (6W8I), and `wep_7khh.json` (7KHH).

## 7. Working with Protein Complexes

Beyond closing isolated linkers, protac-ccd can evaluate whether a linker can bridge a target protein and an E3 ligase in a specific rigid-body arrangement. One protein is held fixed while the other is moved; if CCD cannot close the linker onto the moved warhead, the arrangement is rejected. That filter is purely geometric: it asks only whether the linker reaches, not whether the result is physically sensible. Scoring is the next layer, covered in section 9.

### Attach the proteins

Assign the protein bound to the root end of the linker as fixed, and the protein bound to the anchor end as mobile. In 5T35, the VHL complex holds the root warhead and BRD4 holds the JQ1 anchor warhead:

```powershell
& $py protac_ccd.py attach --spec specs/my_mz1.json \
  --fixed-chains B C D --mobile-chains A \
  --fixed-name "VHL-ElonginB-ElonginC (E3 ligase)" \
  --mobile-name "BRD4 bromodomain (target)" \
  --out specs/my_complex.json
```

Output:

```text
fixed    VHL-ElonginB-ElonginC (E3 ligase) chains B,C,D: 2718 atoms (holds the root end, 4.0 A away)
mobile   BRD4 bromodomain (target) chains A: 885 atoms (holds the anchor end, 2.0 A away)
contact  closest approach between them is 2.80 A in this structure
```

(Swapping the fixed and mobile chains will cause an error, as moving the protein attached to the stationary root does not change the target geometry.)

### Test a single rigid-body move

```powershell
& $py protac_ccd.py move --spec specs/my_complex.json \
  --rotation 15 --translation 2 --rmsd-tolerance 0.05 \
  --out output/complex_moved.pdb
```

This rotates and translates BRD4 along with its bound warhead, closes the linker onto the new anchor positions, and applies the resulting rigid transform to position the protein. The output PDB contains the fixed protein, the closed linker (chain L), and the moved protein.

### Scan across multiple random moves

Use `scan` to estimate the fraction of random rigid-body perturbations that the linker can geometrically bridge:

```powershell
& $py protac_ccd.py scan --spec specs/my_complex.json --trials 60 \
  --rotation 90 --translation 15 --rmsd-tolerance 0.05 --csv output/scan.csv
```

Acceptance rates for MZ1 in 5T35 across different perturbation magnitudes:

| Rigid-Body Move | Accepted |
| --- | --- |
| 20 deg / 4 A | 100% |
| 45 deg / 8 A | 96.7% |
| 90 deg / 15 A | 71.7% |
| 180 deg / 25 A | 36.7% |
| 180 deg / 40 A | 28.3% |

Near the crystal pose, almost all perturbations are geometrically reachable. At larger displacements, the linker rules out the majority of arrangements before expensive physical scoring is needed.

### Choosing an RMSD tolerance for protein complexes

Because the three anchor atoms form a small triangle relative to the size of a full protein, small angular errors at the anchors translate into much larger positional shifts across the protein body.

Measured on MZ1 in 5T35 for a single fixed move:

| Anchor Tolerance | Protein Pose Error (12.6 A^2 triangle) | Protein Pose Error (30.6 A^2 triangle) |
| --- | --- | --- |
| 0.5 A | 6.77 A | 2.45 A |
| 0.25 A | 3.39 A | n/a |
| 0.1 A | 1.39 A | n/a |
| 0.05 A | 0.70 A | 0.23 A |

Protein pose error scales linearly with anchor RMSD (about 14x for a narrow anchor triangle, about 5x for a wider one). When working with attached proteins:

- Tighten `--rmsd-tolerance` to 0.05 A (this increases solver runtime only slightly, from about 36 to about 96 passes).
- Space your three anchor atoms as widely as possible within the rigid warhead.
- Use the default 0.5 A tolerance only when evaluating isolated linkers.

## 8. Scoring an arrangement

`score` computes the energy function of Villegas et al. 2023 section 2.3: van der Waals, electrostatic and dihedral terms only, CHARMM parameters, a distance-dependent dielectric with epsilon = r, an 8 Angstrom cutoff with plain truncation, a 1000 kcal/mol cap on each pairwise term and a 30 kcal/mol cap on the PROTAC conformational energy. Protein intramolecular terms are discarded entirely, as the paper specifies.

Parameters are loaded once and held in memory, so a complex can be rescored thousands of times without rebuilding anything. On a 7359-atom complex the one-time setup costs about 35 seconds and each subsequent score a few milliseconds.

### Getting the parameters

The PROTAC needs CGenFF parameters, which come from the web server at <https://cgenff.silcsbio.com> (free for academic use, account required). `cgenff --resname 759` writes the mol2 file to upload, and `cgenff --check <file>.str --spec <spec>` validates what comes back, reporting the program version, the net charge, the penalty scores and whether every atom in the spec is present.

The proteins need CHARMM parameter files, which are not in this repository. See `params/README.md`.

### Example

```bash
PY protac_ccd.py attach --spec specs/mz1_complex.json \
    --fixed-chains B C D --mobile-chains A \
    --cgenff cgenff/759.str --charmm-prm params/par_all36_cgenff.prm

PY protac_ccd.py score --spec specs/mz1_complex.json
PY protac_ccd.py score --spec specs/mz1_complex.json --engine both
```

The run prints every term separately, then the intermolecular total and the overall total, and lists every approximation it made: side-chain atoms built with no experimental density, any force field standing in for another, and the CGenFF penalty scores. On the 5T35 crystal pose MZ1 scores -169.5 kcal/mol.

`--engine both` runs the NumPy and OpenMM implementations of the same function and reports their disagreement and their relative speed. They agree to about 1e-15 relative; NumPy is roughly fifty times faster, so it is the one used inside the search.

### Checking that the energy means something

`scan --score` makes random rigid-body moves, scores each one and reports whether the arrangements that come out lower in energy are the ones with less atomic overlap. Nothing is accepted or rejected on energy, so it surveys the landscape rather than searching it:

```bash
PY protac_ccd.py scan --spec specs/mz1_complex.json --trials 60 \
    --rotation 12 --translation 2 --score --start crystal --csv scan.csv
```

## 9. Searching with Monte Carlo

`mc` runs simulated annealing over rigid-body arrangements, using the energy above. The protocol defaults to the paper's: 4000 steps, starting temperature 3000, exponential cooling with a time constant of 1000, maximum rotation 10 degrees, maximum translation 0.5 Angstrom, ten independent runs aggregated.

Each step perturbs the mobile protein, re-closes the linker onto the moved warhead, and scores the result. A step whose linker will not close is rejected outright rather than being given an invented energy. Acceptance is Metropolis on exp(-dE / T), with the energy in kcal/mol and T a reduced temperature on the same scale.

```bash
PY protac_ccd.py mc --spec specs/mz1_complex.json \
    --displace 20 --displace-translation 3 \
    --out output/mc_best.pdb --csv output/mc_trace.csv
```

`--displace` moves the proteins away from the crystal arrangement before the search begins, so the run has something to recover from rather than starting at the answer.

`src/monte_carlo.py` is deliberately independent of everything below it. It takes two callables, a mover and a scorer, and knows nothing about proteins, linkers or force fields, which is why `selftest` can check the search on an analytic landscape with no structure file involved.

## 10. Limitations

An accepted closure indicates geometric feasibility only. The energy function is the paper's and inherits its scope: no solvation, no entropy, no explicit water, and the protein's own internal energy discarded. The paper's own conclusion is that an all-atom force field energy does not by itself identify native-like structures, and that empirical potentials are what rank poses; the section 2.4 rescoring that does that ranking is not implemented here, because the C-beta burial energy table it needs is not in hand.

Structures are not energy-minimised at any point. The PROTAC conformational term therefore sits at its 30 kcal/mol cap for every ligand tested, which makes it a constant rather than a discriminating term.

Hydrogens are built onto crystal structures by OpenMM, whose placement search is not reproducible between processes; `prepare.py` caches the result so that repeated runs agree, but a cache rebuilt from scratch can shift the protein electrostatic term by a few kcal/mol. Side-chain atoms absent from the crystal structure are built geometrically and are flagged in every run that uses them.

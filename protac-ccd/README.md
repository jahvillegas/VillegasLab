# protac-ccd

A standalone command-line tool for cyclic coordinate descent (CCD) closure of PROTAC linkers. It uses NumPy for geometry and Biopython for structure I/O, with no external dependencies like Rosetta or OpenMM.

Given a ligand and three anchor atoms you select, `protac-ccd` determines whether the linker can position those three atoms onto three target points, and how many distinct conformations can achieve it. This acts as a geometric filter during ternary-complex searches to quickly rule out protein arrangements the linker cannot bridge.

## 1. Installation

Requires Python 3.9 or newer. The only dependencies are `numpy` and `biopython`.

### Windows (PowerShell)
```powershell
cd $HOME\Desktop\protac-ccd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Run commands directly through the virtual environment's Python executable to avoid Windows script-execution policies blocking Activate.ps1:PowerShell$py = ".\.venv\Scripts\python.exe"
& $py protac_ccd.py selftest --spec specs/synthetic_8joint.json
(Alternatively, run Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass to activate the environment normally in your current terminal, or install the dependencies globally.)Linux / macOS / WSLBashcd ~/Desktop/protac-ccd
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
2. Quick VerificationRun the built-in self-test against a synthetic chain (no PDB file required):Bashpython protac_ccd.py selftest --spec specs/synthetic_8joint.json
This runs six checks: verifying that the closed-form rotation angle outperforms a 20,000-point brute-force scan, checking that full extension sets torsions to 180° without altering bond lengths, confirming no conformation exceeds the reach bound, closing a reachable target, and rejecting an unreachable one. It will output ALL CHECKS PASSED.3. Basic WorkflowStep 1: Build the control fileProvide a PDB file, the target ligand, and three anchor atom names to generate a JSON control file. You must choose the anchors yourself.Bashpython protac_ccd.py make-spec \
  --pdb data/5t35.pdb --chain D --resname 759 --resseq 301 \
  --anchors CAB CL1 NBJ \
  --out specs/my_mz1.json
Output:   Plaintextwrote specs/my_mz1.json
  residue        759 301 chain D: 69 heavy atoms, 75 bonds
  anchors        CAB CL1 NBJ  (triangle area 12.6 A^2)
  rotatable      16 torsions, root atom CBC
  held fixed     8 conjugated/amide, 1 off-path
  anchors rigid  True   reach bound 33.0 A (crystal 11.1 A)
All three anchor atoms must belong to the same rigid fragment of the molecule so that rotatable bonds do not distort the triangle they form. If you select atoms across different rigid fragments, the tool will exit and list valid atom groups:Bashpython protac_ccd.py make-spec --pdb data/5t35.pdb --chain D \
  --resname 759 --resseq 301 --anchors CAB CL1 CAA --out specs/bad.json
Plaintexterror: the three anchor atoms are not mutually rigid -- they lie in
       different rigid fragments, ...
       Pick all three from one fragment, for example from the largest (23 atoms):
         CCL NBH CCG NBK NBJ CCB CAB NCP CCJ SBS CCC CAC CCD CAD CCI CBX CCE ...
To check available atom names beforehand, inspect the HETATM records in your PDB file, or run make-spec with placeholder names to print the valid groups. The resulting JSON file is human-readable and can be edited manually to adjust atom lists, connectivity, rotatable bonds, or anchors.Step 2: Inspect reach boundsBashpython protac_ccd.py info --spec specs/my_mz1.json --span
Reach bound: The strict mathematical limit of how far the anchor centroid can reach from the root atom. Targets beyond this distance are impossible to bridge, and the program will reject them immediately.Attainable span (--span): The practical reach found via a multi-start search.Step 3: Close the linkerBy default, the search starts from a fully extended linker (all rotatable torsions set to 180°) so the result is unbiased by the crystal structure.Bashpython protac_ccd.py close --spec specs/my_mz1.json \
  --start extended \
  --out output/mz1_closed.pdb --trajectory output/mz1_search.pdb
Output:   Plaintextstart            fully extended linker (every rotatable torsion at 180 deg)
targets          the spec's own (crystal) anchor positions
geometric floor  0.000 A
target distance  11.10 A from root, bound 33.01 A
initial RMSD     26.709 A
result           CLOSED (converged) after 28 passes, 440 bond rotations
final RMSD       0.500 A  (tolerance 0.5 A)
Using --trajectory saves each pass as a separate model in the PDB file, allowing you to animate the closure in PyMOL or ChimeraX. The command returns exit code 0 on closure and 1 on refusal, making it easy to integrate into shell scripts or Monte Carlo loops.Step 4: Sample multiple conformationsBecause a single CCD run returns only one solution, use sample to randomize the starting linker conformation across multiple trials and cluster the distinct closures.Bashpython protac_ccd.py sample --spec specs/my_mz1.json --trials 60 \
  --out output/mz1_conformations.pdb --csv output/mz1_sample.csv
Output:Plaintexttrials           60
closed           60  (100%)
distinct         54 conformations at a 1 A cutoff
pairwise RMSD    min 0.72 A, median 3.02 A, max 6.40 A
anchor spread    max 0.968 A  (all within tolerance of the same target)
In this example, 54 structurally distinct linker conformations (differing by up to 6.4 Å all-atom RMSD) satisfy the same target coordinates. Each distinct conformation is saved as a separate model in the output PDB.Because the root fragment remains stationary, all conformations already share a common coordinate frame and are compared directly without superposition.4. Setting Custom TargetsIf you do not want to close onto the input crystal pose, you can specify alternative targets in three ways:OptionDescription--targets x y z x y z x y zNine coordinates defining the three target points directly.--targets-pdb FILE --targets-chain C --targets-resname R --targets-resseq NExtracts target coordinates using the same anchor atom names from a different PDB structure.--targets-atoms A B CUsed alongside --targets-pdb to map onto different atom names in the target structure.Example: Refusing an unreachable targetHere, we use the second copy of the PROTAC in 5T35 (chain H) as the target for the chain D linker:Bashpython protac_ccd.py close --spec specs/my_mz1.json --start extended \
  --targets-pdb data/5t35.pdb --targets-chain H \
  --targets-resname 759 --targets-resseq 301
Output:Plaintexttarget distance  64.34 A from root, bound 33.01 A (beyond reach: NO closure exists)
result           REFUSED (stalled) after 107 passes, 1712 bond rotations
final RMSD       38.176 A  (tolerance 0.5 A)
Because the two copies are 64.34 Å apart and the linker's maximum reach is 33.01 Å, the program immediately flags the target as geometrically unreachable before running.   5. Subcommand Reference   Plaintextprotac_ccd.py make-spec   --pdb --chain [--resname --resseq --altloc]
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
Common Flags--stall-passes N: Stops the search early after N passes without improvement. This reduces failed closure attempts to a median of ~217 passes instead of hitting the 10,000-pass cap, without affecting success rates (verified across 560 paired runs).--rmsd-tolerance: Sets the convergence threshold in Ångströms (default: 0.5).--allow-conjugated: Allows amide and conjugated bonds to rotate (held rigid by default).--root-atom: Manually sets the stationary root atom. Defaults to the rigid fragment furthest from the anchors.6. Repository Structureprotac_ccd.py: Main CLI entry point.src/ccd_linker.py: Core CCD solver, geometry math, reach bounds, and PDB output.src/linker_spec.py: Bond perception and linker-path analysis.src/protein_bodies.py: Rigid-body protein handling for ternary complexes.specs/: Pre-built control files for six benchmark systems, plus ANNOTATED_TEMPLATE.json documenting all fields.data/: Benchmark PDB files downloaded from RCSB.tests/: Pytest suite (38 tests). Run with python -m pytest tests -q.scripts/: Analysis scripts used to generate benchmarks and figures for report.md.report.md: Detailed write-up covering methodology, benchmarks, and refusal tests.output/: Default directory for generated files.Benchmark specs included: mz1_5t35_auto.json (5T35), rn6_6boy.json (6BOY), fx8_6hay.json (6HAY), rn3_6bn7.json (6BN7), tky_6w8i.json (6W8I), and wep_7khh.json (7KHH).7. Working with Protein ComplexesBeyond closing isolated linkers, protac-ccd can evaluate whether a linker can bridge a target protein and an E3 ligase in a specific rigid-body arrangement. One protein is held fixed while the other is moved; if CCD cannot close the linker onto the moved warhead, the arrangement is rejected. No energy scoring or clash detection is performed at this stage.Attach the proteinsAssign the protein bound to the root end of the linker as fixed, and the protein bound to the anchor end as mobile. In 5T35, the VHL complex holds the root warhead and BRD4 holds the JQ1 anchor warhead:PowerShell& $py protac_ccd.py attach --spec specs/my_mz1.json \
  --fixed-chains B C D --mobile-chains A \
  --fixed-name "VHL-ElonginB-ElonginC (E3 ligase)" \
  --mobile-name "BRD4 bromodomain (target)" \
  --out specs/my_complex.json
Output:Plaintextfixed    VHL-ElonginB-ElonginC (E3 ligase) chains B,C,D: 2718 atoms (holds the root end, 4.0 A away)
mobile   BRD4 bromodomain (target) chains A: 885 atoms (holds the anchor end, 2.0 A away)
contact  closest approach between them is 2.80 A in this structure
(Swapping the fixed and mobile chains will cause an error, as moving the protein attached to the stationary root does not change the target geometry.)Test a single rigid-body movePowerShell& $py protac_ccd.py move --spec specs/my_complex.json \
  --rotation 15 --translation 2 --rmsd-tolerance 0.05 \
  --out output/complex_moved.pdb
This rotates and translates BRD4 along with its bound warhead, closes the linker onto the new anchor positions, and applies the resulting rigid transform to position the protein. The output PDB contains the fixed protein, the closed linker (chain L), and the moved protein.Scan across multiple random movesUse scan to estimate the fraction of random rigid-body perturbations that the linker can geometrically bridge:PowerShell& $py protac_ccd.py scan --spec specs/my_complex.json --trials 60 \
  --rotation 90 --translation 15 --rmsd-tolerance 0.05 --csv output/scan.csv
Acceptance rates for MZ1 in 5T35 across different perturbation magnitudes:Rigid-Body MoveAccepted20° / 4 Å100%45° / 8 Å96.7%90° / 15 Å71.7%180° / 25 Å36.7%180° / 40 Å28.3%Near the crystal pose, almost all perturbations are geometrically reachable. At larger displacements, the linker rules out the majority of arrangements before expensive physical scoring is needed.Choosing an RMSD tolerance for protein complexesBecause the three anchor atoms form a small triangle relative to the size of a full protein, small angular errors at the anchors translate into much larger positional shifts across the protein body.Measured on MZ1 in 5T35 for a single fixed move:Anchor ToleranceProtein Pose Error (12.6 Å² triangle)Protein Pose Error (30.6 Å² triangle)0.5 Å6.77 Å2.45 Å0.25 Å3.39 Å—0.1 Å1.39 Å—0.05 Å0.70 Å0.23 ÅProtein pose error scales linearly with anchor RMSD (~14× for a narrow anchor triangle, ~5× for a wider one). When working with attached proteins:Tighten --rmsd-tolerance to 0.05 Å (this increases solver runtime only slightly, from ~36 to ~96 passes).Space your three anchor atoms as widely as possible within the rigid warhead.Use the default 0.5 Å tolerance only when evaluating isolated linkers.8. LimitationsAn accepted closure indicates geometric feasibility only, not physical validity. protac-ccd does not evaluate steric clashes, torsional strain, solvation, or interaction energies, and ignores hydrogen atoms by default. Closed structures may contain overlapping atoms and should be passed to a downstream scoring or energy-minimization pipeline.

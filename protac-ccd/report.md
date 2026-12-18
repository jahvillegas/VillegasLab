# Layer One: CCD Closure on Linker Coordinates — Test and Benchmark Report

This report covers cyclic coordinate descent (CCD) applied directly to a molecule's rotatable torsions, without protein context, energy functions, or force fields. The implementation lives in `src/ccd_linker.py`, and all data below comes from `scripts/benchmark.py` (2,400 trials recorded in `results/benchmark_trials.csv`).

## 1. The Rotation Step (Canutescu & Dunbrack, 2003)

When rotating around an axis passing through origin $O$ with unit direction $\mathbf{t}$, consider a mobile anchor $M_i$ and its fixed target $F_i$:

```text
O_i = O + ((M_i − O) · t) t               # Foot of the perpendicular from M_i
R_i = |M_i − O_i|                         # Perpendicular (lever-arm) distance
r_i = (M_i − O_i) / R_i                   # Unit vector in the rotation plane
s_i = t × r_i                             # In-plane normal vector
p_i = (F_i − O_i) − ((F_i − O_i) · t) t   # Target projected into the rotation plane

M_i(α) = O_i + R_i cos(α) r_i + R_i sin(α) s_i
```

Because the axial component of $F_i - M_i$ does not change with $\alpha$, the squared distance objective simplifies to:

$$S(\alpha) = \sum_i \vert{}F_i - M_i(\alpha)\vert{}^2 = \text{const} - 2 \sum_i R_i \left[ (p_i \cdot r_i) \cos\alpha + (p_i \cdot s_i) \sin\alpha \right]$$

Minimizing $S(\alpha)$ is equivalent to maximizing $b \cos\alpha + c \sin\alpha$, where:

$$b = \sum_i R_i (p_i \cdot r_i), \quad c = \sum_i R_i (p_i \cdot s_i), \quad \alpha^* = \mathrm{atan2}(c, b)$$

The lever-arm factor $R_i$ is essential. Each anchor's contribution to $S$ scales with its perpendicular distance from the rotation axis, meaning an anchor 5 Å away carries more weight than one 0.3 Å away. Omitting $R_i$ solves for the angle that best aligns three *directions* rather than three *positions*. Two unit tests verify this behavior:
* `test_lever_arm_weighting_is_required` constructs a geometry where the unweighted angle yields a strictly worse sum of squares.
* `test_angle_matches_brute_force_for_three_anchors` checks the closed-form solution against a 36,000-point brute-force scan across random three-anchor geometries.
* `test_angle_recovers_a_known_rotation_exactly` confirms that a single anchor rotated by a known angle $\phi$ is recovered to within $10^{-9}$ Å.

## 2. Protocol

In each trial, the current anchor coordinates are saved as targets, the molecule is perturbed, and CCD iterates over the rotatable bonds in spec order, applying $\alpha^*$ to each bond. A trial converges once the anchor-to-target RMSD reaches $\le 0.5$ Å, or terminates after 10,000 full passes over the rotatable bond list. Each test cell runs 200 independent trials with fixed random seeds.

Two perturbation modes are evaluated:
* **Rigid:** Applies a random rotation (uniform angle in $[0, \theta_{\max}]$ around a random axis through the centroid) and a random translation (uniform magnitude in $[0, d_{\max}]$). Internal bond geometry remains intact, so target reachability is not guaranteed.
* **Torsion:** Randomizes every rotatable torsion by a uniform deviate. Because the perturbed pose is generated via torsion moves, a valid closure is guaranteed to exist; any failure reflects CCD getting trapped in a local minimum rather than geometric impossibility.

## 3. Results

| Case | Torsions | Perturbation | Median Initial RMSD (Å) | Success | Median Passes | Median Bond Rotations | Median Final RMSD (Å) | Median Failed RMSD (Å) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| synthetic-3joint | 3 | torsion ±60.0° | 2.54 | 100.0% | 2 | 4 | 0.399 | — |
| synthetic-3joint | 3 | torsion ±180.0° | 5.10 | 54.0% | 3 | 8 | 0.402 | 0.91 |
| synthetic-3joint | 3 | rigid 180.0° / 5.0 Å | 3.82 | 9.0% | 2 | 4 | 0.472 | 1.56 |
| synthetic-8joint | 8 | rigid 10.0° / 0.5 Å | 0.38 | 100.0% | 0 | 0 | 0.330 | — |
| synthetic-8joint | 8 | rigid 30.0° / 1.0 Å | 1.06 | 100.0% | 1 | 2 | 0.416 | — |
| synthetic-8joint | 8 | rigid 60.0° / 2.0 Å | 1.96 | 96.5% | 3 | 18 | 0.492 | 0.58 |
| synthetic-8joint | 8 | rigid 180.0° / 5.0 Å | 5.69 | 84.0% | 9 | 70 | 0.497 | 0.87 |
| MZ1-5T35 | 12 | rigid 10.0° / 0.5 Å | 0.60 | 100.0% | 1 | 1 | 0.409 | — |
| MZ1-5T35 | 12 | rigid 30.0° / 1.0 Å | 1.69 | 100.0% | 3 | 30 | 0.494 | — |
| MZ1-5T35 | 12 | rigid 60.0° / 2.0 Å | 3.15 | 100.0% | 11 | 124 | 0.497 | — |
| MZ1-5T35 | 12 | rigid 180.0° / 5.0 Å | 8.58 | 98.0% | 27 | 321 | 0.498 | 0.90 |
| MZ1-5T35 | 12 | torsion ±180.0° | 13.05 | 100.0% | 27 | 322 | 0.498 | — |

For converged MZ1 trials, the pass distribution (p50 / p90 / max) is:
* **10° / 0.5 Å:** 1 / 2 / 3 passes
* **30° / 1.0 Å:** 3 / 15 / 32 passes
* **60° / 2.0 Å:** 11 / 44 / 97 passes
* **180° / 5.0 Å:** 27 / 155 / 2,784 passes

Only trials that fail to close reach the 10,000-pass limit.

### Synthetic Chains (`specs/synthetic_3joint.json`, `specs/synthetic_8joint.json`)
These ideal-geometry chains terminate in a rigid three-atom tip carrying the anchors. With three joints and moderate torsion perturbations, closure succeeds 100% of the time in a median of 2 passes (4 individual bond rotations).

The 3-joint chain also illustrates the degrees-of-freedom (DOF) limit: against a full 6-DOF rigid displacement, it closes only 9% of the time because three torsions cannot generally satisfy six independent spatial constraints. Under ±180° torsion perturbations, a solution is guaranteed to exist, yet it closes 54% of the time because coordinate descent stalls in local minima on the remaining 46%. Expanding to eight joints increases rigid-displacement success rates to 100%, 100%, 96.5%, and 84% across the four perturbation levels.

*(Note: At the smallest 10° / 0.5 Å perturbation, 74% of 8-joint trials and 38% of MZ1 trials already start within the 0.5 Å threshold, resulting in a median of 0 passes.)*

### Real Linker: MZ1 from 5T35 (`specs/mz1_5t35.json`)
Using PDB `5T35` (chain D, ligand 759 — the VHL/PEG3/JQ1 degrader MZ1), 69 heavy atoms were parsed with Biopython and connectivity was inferred from covalent radii. Twelve acyclic single bonds along the path between the two warheads (`CCN–NBN`, `CBT–CBD`, and the PEG3 chain through `CAW–NBL`) were designated as rotatable, while both amide C–N bonds (1.337 Å and 1.369 Å) and all ring bonds were held rigid. The anchors (`OAI`, `CAB`, and `CL1`) sit across the rigid JQ1 warhead (pairwise distances of 7.7, 8.6, and 10.1 Å; triangle area 32 Å²), distal to all rotatable bonds.

MZ1 closes in 100% of trials up to 60° / 2 Å and 98% at 180° / 5 Å (where anchors start a median of 8.6 Å off target, closing in a median of 27 passes). Because the twelve PEG torsions provide ample flexibility beyond the required six degrees of freedom, a rejected closure at the protein-complex stage reliably indicates that the linker cannot geometrically span the arrangement.

### Internal Geometry Preservation
Across 50 MZ1 closures at 180° / 5 Å, the maximum deviation across all 75 bond lengths was $3.4 \times 10^{-12}$ Å, and the maximum change in the anchor triangle geometry was $3.0 \times 10^{-12}$ Å. All moves are strictly torsional to machine precision.

## 4. Key Takeaways Before Layer Two

1. **Final RMSD clusters just below the tolerance:** Because CCD terminates on the first pass that crosses the threshold (median 0.40–0.50 Å), reported values reflect the exit condition rather than the closest achievable fit. Tightening `rmsd_tolerance` increases pass counts but converges reliably (verified down to 0.05 Å in tests).
2. **Failed trials are computationally expensive:** Unsolvable trials run all 10,000 passes (~20 seconds for MZ1), whereas successful closures finish in milliseconds. For Monte Carlo loops calling closure after every rigid-body move, adding a stall detector to abort when RMSD stops improving significantly reduces the cost of rejected moves.
3. **Two geometric preconditions govern feasibility:** Every anchor must lie distal to every rotatable bond, and at least six effective torsions are required to place three anchors in 3D space. `spec.anchor_reachability()` verifies both conditions upfront.
4. **Bond perception is heuristic:** `scripts/propose_spec.py` infers connectivity from covalent radii and flags bonds too short to be single bonds (amide, conjugated, or double bonds). For ligands with unusual chemistry, inspect the `_review` block in the generated JSON before running.
5. **No physical scoring is performed:** Hydrogen atoms are excluded by default, and no steric clash or torsional strain checks are applied. A closed conformation is strictly geometrically feasible and must be validated downstream.

## 5. Reproducing Part One

```bash
python -m pytest tests -q                 # Runs 21 unit tests
python scripts/propose_spec.py --pdb data/5t35.pdb --chain D \
       --resname 759 --resseq 301 --out specs/mz1_5t35_draft.json
python scripts/benchmark.py --trials 200  # Add --cases k --tag _ck to split runs
```

Structure `5T35` was downloaded from RCSB (`https://files.rcsb.org/download/5T35.pdb`).

---

# Part Two: Six Benchmark Systems and Viewable Closures

Layer one was expanded to cover six PROTAC ternary-complex crystal structures. Aside from adding PDB output functionality, `src/ccd_linker.py` required no algorithmic changes; each system is defined by a JSON spec generated via `scripts/curate_spec.py`.

## 6. Automated Spec Curation

While `scripts/propose_spec.py` lists candidate torsions, `scripts/curate_spec.py` automates warhead and anchor selection in a single command:

1. Partition the molecule at every acyclic single bond between non-terminal heavy atoms, treating each resulting rigid fragment as a node in a tree.
2. Select the two warhead cores as the pair of fragments that maximizes the size of the smaller fragment, subject to having at least six rotatable bonds between them.
3. Define rotatable bonds as the free single bonds along the path connecting the two cores, oriented so the anchor core is always distal. Off-path torsions cannot alter core-to-core geometry and are held fixed.
4. Select the three off-axis atoms on the anchor core that form the largest-area triangle. Excluding atoms on rotation axes ensures every anchor responds to every torsion.

Alternative heuristics failed on edge cases: picking the ends of the longest torsion chain placed anchors on small terminal rings (triangle areas of 3–6 Å², yielding poor rotational leverage), while simply picking the two largest fragments placed both on the same warhead in `6W8I` with only two torsions between them. The rule above yields 13–16 torsions across all six systems.

## 7. Benchmark Results Across Six Systems

Each cell represents 100 trials (4,200 trials total in `results/benchmark_trials_all.csv`) with a 0.5 Å tolerance and a 10,000-pass cap:

| System | Heavy Atoms | Torsions | Anchors (Triangle Area) | Success (60°/2 Å) | Success (180°/5 Å) | Median Passes (180°/5 Å) | Median Final RMSD (Å) | Success (Torsion ±180°) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| MZ1-5T35 | 69 | 16 | NBJ, CAC, CL1 (30.6 Å²) | 100% | 100% | 11 | 0.496 | 100% |
| RN6-6BOY | 59 | 14 | C, C39, N6 (14.9 Å²) | 100% | 100% | 18 | 0.497 | 100% |
| FX8-6HAY | 65 | 15 | O9, C11, O14 (5.1 Å²) | 100% | 100% | 17 | 0.496 | 100% |
| RN3-6BN7 | 62 | 13 | C, C3, C42 (12.2 Å²) | 100% | 99% | 20 | 0.498 | 100% |
| TKY-6W8I | 85 | 16 | C12, C15, O8 (8.0 Å²) | 100% | 100% | 11 | 0.498 | 100% |
| WEP-7KHH | 77 | 14 | C53, C67, C80 (17.4 Å²) | 100% | 100% | 27 | 0.498 | 100% |
| MZ1-5T35 (manual) | 69 | 12 | OAI, CAB, CL1 (32.1 Å²) | 100% | 93% | 35 | 0.499 | 100% |

Every linker closes reliably. The only deviations from 100% at the largest displacement are RN3/6BN7 (99%) and the manual 12-torsion MZ1 spec (93%). Increasing MZ1 to 16 torsions raises closure to 100% and reduces median passes from 35 to 11.

Computational cost scales with initial anchor displacement and torsion distribution rather than total atom count: `TKY` (6W8I) is the largest ligand at 85 heavy atoms yet closes in a median of 11 passes, whereas `WEP` (7KHH) requires 27 passes.

*(Note: `FX8` in `6HAY` has a small anchor triangle of 5.1 Å² because its warheads fragment into smaller rigid pieces. While it closes 100% of trials, closely spaced anchors constrain orientation weakly and may benefit from manual anchor selection before protein-complex docking.)*

## 8. Viewable Closures

`scripts/visualize_closure.py` outputs two PDB files per system with role encoded in the B-factor column (`100` = anchor, `75` = rotatable-bond atom, `50` = moved by at least one torsion, `0` = fixed):
* **Trajectory (`*_trajectory.pdb`):** A multi-MODEL animation where Model 1 is the crystal reference, Model 2 is the displaced start, and subsequent models show each CCD pass until closure (with anchor RMSD recorded in `REMARK` lines).
* **Overlay (`*_overlay.pdb`):** A single-model structure containing four chains: `A` (crystal reference), `B` (displaced start), `C` (closed result), and `T` (target anchor positions). Chains `A` and `C` align at the anchor triangle while taking different paths along the linker.

| System | Trajectory File | Overlay File | Closure Summary (Seed 3, 180°/5 Å) |
| :--- | :--- | :--- | :--- |
| MZ1 / 5T35 | `mz1_5t35_trajectory.pdb` | `mz1_5t35_overlay.pdb` | 8.70 → 0.494 Å (22 passes) |
| RN6 / 6BOY | `rn6_6boy_trajectory.pdb` | `rn6_6boy_overlay.pdb` | 8.82 → 0.500 Å (23 passes) |
| FX8 / 6HAY | `fx8_6hay_trajectory.pdb` | `fx8_6hay_overlay.pdb` | 4.38 → 0.499 Å (20 passes) |
| RN3 / 6BN7 | `rn3_6bn7_trajectory.pdb` | `rn3_6bn7_overlay.pdb` | 5.93 → 0.500 Å (31 passes) |
| TKY / 6W8I | `tky_6w8i_trajectory.pdb` | `tky_6w8i_overlay.pdb` | 8.91 → 0.423 Å (4 passes) |
| WEP / 7KHH | `wep_7khh_trajectory.pdb` | `wep_7khh_overlay.pdb` | 8.24 → 0.491 Å (23 passes) |
| Synthetic 8-joint | `synthetic_8joint_trajectory.pdb` | `synthetic_8joint_overlay.pdb` | 7.32 → 0.496 Å (28 passes) |

## 9. Reproducing Part Two

```bash
python scripts/curate_spec.py --pdb data/6boy.pdb --chain B \
       --resname RN6 --resseq 502 --out specs/rn6_6boy.json
python scripts/visualize_closure.py --spec specs/rn6_6boy.json --seed 3 --out viz
python scripts/benchmark.py --trials 100 --out results2
```

Ligand selections for the six RCSB structures: `5T35` (chain D, `759` / 301), `6BOY` (chain B, `RN6` / 502), `6HAY` (chain B, `FX8` / 301), `6BN7` (chain B, `RN3` / 502), `6W8I` (chain D, `TKY` / 502), and `7KHH` (chain C, `WEP` / 301).

---

# Part Three: The Refusal Test

To ensure unbridgeable protein arrangements are rejected without discarding valid ones, `scripts/refusal_test.py` evaluates 11,550 trials across all seven specs.

## 10. Refinements to Ground-Truth Classification

Three adjustments were made to ensure the refusal benchmarks were geometrically rigorous:

1. **Analytical upper reach bound:** Multi-start distance maximization yields an *attainable span*, which is a lower bound on the true maximum reach. Declaring targets beyond that span as provably infeasible would misclassify points the optimizer simply missed. `ccd_linker.reach_upper_bound` instead sums the invariant segment distances along the chain (`root -> j_1 -> ... -> j_n -> anchor centroid`), establishing a strict triangle-inequality upper bound. The attainable span typically reaches 83–88% of this bound; targets falling between the span and the upper bound are treated as an indeterminate band and excluded from error-rate scoring.
2. **Separating Kabsch floor from reachability:** Scaling a small anchor triangle (such as `FX8`) by $s = 1.2$ produces a Kabsch RMSD floor of 0.46 Å, which sits below the 0.5 Å acceptance threshold. Such cases are *not provably infeasible*, though they may still be unreachable in 3D space. Ground truth is therefore classified into three categories—infeasible, feasible, and indeterminate—and error rates are calculated only on provable classes.
3. **Constructive positive controls:** A target inside the reach bound can still be unreachable due to orientation constraints. To measure false refusal rates accurately, a fifth test condition was added where targets are generated directly from valid random torsion perturbations, guaranteeing a reachable solution.

Additionally, `anchors_are_rigid` explicitly verifies that no rotatable torsion alters inter-anchor distances across all seven specs.

## 11. Stall Detector

Because unsolvable targets are common in refusal testing, `ccd_close` now accepts `stall_passes=k`, aborting early if anchor RMSD improves by less than `stall_tol` over $k$ consecutive passes. Since CCD is monotonically non-increasing, a stalled trajectory cannot recover. These benchmarks use $k = 50$, `stall_tol = 1e-3` Å, and a 2,000-pass cap.

Validation via `scripts/validate_stall.py` across 560 paired feasible trials showed zero outcome disagreements and identical median pass counts (17 rigid, 27 torsion) compared to the 10,000-pass protocol. Across 6,135 refusals, 6,060 exited via stall detection and 75 hit the cap, reducing median failure cost from 10,000 passes to 217 passes.

## 12. Two-Sided Results

| System | Provably Infeasible Trials | False Accepts | Provably Feasible Trials | False Refusals | False Refusal (DOF-Starved) | Span / Bound (Å) | Anchor Triangle (Å²) | Flip Accepted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MZ1-5T35 | 550 | **0** | 100 | **0** | 22.8% | 29.3 / 33.5 | 30.6 | 100% |
| RN6-6BOY | 450 | **0** | 100 | **0** | 22.8% | 23.0 / 26.0 | 14.8 | 100% |
| FX8-6HAY | 350 | **0** | 100 | **0** | 25.6% | 26.2 / 29.9 | 5.1 | 100% |
| RN3-6BN7 | 450 | **0** | 100 | **0** | 24.4% | 21.1 / 24.0 | 12.2 | 0% |
| TKY-6W8I | 450 | **0** | 100 | **0** | 29.6% | 22.2 / 26.2 | 8.0 | 100% |
| WEP-7KHH | 450 | **0** | 100 | **0** | 32.0% | 23.9 / 27.7 | 17.4 | 100% |
| synthetic-8joint | 250 | **0** | 100 | **0** | 16.8% | 11.8 / 14.3 | 2.5 | 0% |

* **Zero false acceptances:** 0 out of 2,950 provably infeasible trials were accepted across all systems.
* **Zero false refusals (full DOF):** 0 out of 700 provably feasible trials were rejected.
* **Convergence to the geometric floor:** On infeasible scaled targets, CCD descends directly to the theoretical Kabsch floor and stalls (median ratio of final RMSD to Kabsch floor is `1.0000` across 1,950 trials, with 99.8% within 1% of the floor and none below it). In scale sweeps, every trial with a floor $\le 0.5$ Å closes (100%), while every trial above 0.5 Å is rejected (0%).

## 13. Reach Envelope and Orientation Constraints

Rather than dropping off at $f = 1.0$ (the attainable span), acceptance drops well before full extension, with every system refusing 100% of trials at $f = 1.0$ and majority acceptance ending between $f = 0.50$ (`RN6`) and $f = 0.95$ (`TKY`). Because the attainable span maximizes *centroid* reach without constraining *orientation*, nearly extended linkers lack the remaining degrees of freedom needed to rotate the warhead into place. Consequently, the practical reach envelope for ternary complexes is substantially smaller than raw linker length suggests.

Orientation-flip tests demonstrate the same constraint: reflecting the coplanar anchor triangle yields a congruent shape with a Kabsch floor of zero, yet flipped targets are accepted 100% of the time in five systems and 0% of the time in `RN3/6BN7` and the synthetic chain.

## 14. Degrees-of-Freedom (DOF) Starvation

| Effective Torsions | False Refusal (Constructively Reachable) | Acceptance (Generic Rigid Displacement) |
| :---: | :---: | :---: |
| 8 | 1.1% | 89.4% |
| 6 | 21.1% | 48.9% |
| 5 | 40.0% | 26.3% |
| 4 | 44.9% | 10.9% |
| 3 | 17.1% | 2.9% |

Generic acceptance falls monotonically from 89.4% at 8 torsions down to 2.9% at 3 torsions, crossing 48.9% at the 6-DOF constraint threshold. However, on constructively reachable targets (median initial RMSD ~14 Å across all levels), false refusal peaks at intermediate flexibility (40.0% at 5 torsions, 44.9% at 4 torsions) and drops back to 17.1% at 3 torsions. Three-torsion search spaces are small enough for coordinate descent to find the global basin, while 8-torsion chains have enough redundancy to route around local minima. Mid-length linkers (4–5 torsions) benefit most from randomized restarts or shuffled bond orderings.

## 15. Viewable Refused Closures

| Case | Trajectory | Overlay | Behavior Observed |
| :--- | :---: | :---: | :--- |
| MZ1, triangle scaled $s = 1.5$ | `trajectory` | `overlay` | Stalls at 2.513 Å RMSD, matching the exact Kabsch floor of 2.513 Å |
| MZ1, target at $f = 1.4$ of span | `trajectory` | `overlay` | Extends toward target and stalls at 13.65 Å RMSD upon reaching length limit |

In overlay files, chain `A` shows the crystal pose, chain `C` shows the best-effort result, and chain `T` marks the unreachable targets.

## 16. Reproducing Part Three

```bash
python scripts/refusal_test.py --trials 50 --cap 2000 --stall-passes 50
python scripts/validate_stall.py --trials 40
python scripts/visualize_refusal.py --spec specs/mz1_5t35_auto.json \
       --condition scale --value 1.5
```

All geometric functions (`kabsch_rmsd`, `reach_upper_bound`, `max_reach`, `torsion_chain`, `anchors_are_rigid`, and `fixed_atoms`) operate purely on spec geometry without molecule-specific constants.

---

# Part Four: Standalone Command-Line Tool

`protac_ccd.py` packages the solver into a standalone CLI requiring only `numpy` and `biopython`.

## 17. User-Selected Anchors

`make-spec` takes a PDB file, ligand identifiers, and three user-specified anchor atom names to generate a JSON control file:

```bash
python protac_ccd.py make-spec --pdb data/5t35.pdb --chain D \
    --resname 759 --resseq 301 --anchors CAB CL1 NBJ --out specs/my_mz1.json
```

All three anchors must belong to the same rigid fragment so rotatable torsions do not distort the anchor triangle. If atoms from separate rigid fragments are provided, the tool exits and lists valid rigid atom groups:

```text
error: the three anchor atoms are not mutually rigid -- they lie in
       different rigid fragments, ...
       Pick all three from one fragment, for example from the largest (23 atoms):
         CCL NBH CCG NBK NBJ CCB CAB NCP CCJ SBS CCC CAC CCD CAD CCI ...
```

Rotatable bonds are automatically assigned as the free single bonds along the path from the furthest rigid fragment to the anchor fragment (overridable via `--root-atom`).

## 18. Fully Extended Starting Conformation

`ccd_linker.extend_linker` sets all rotatable torsions to 180° while preserving bond lengths and angles. Both `close` and `sample` use this extended state by default to avoid bias from the input crystal pose. For MZ1, extending the chain places the anchors 26.7 Å from their targets and the centroid 28.1 Å from the root (against a 33.0 Å upper bound), closing in 28 passes.

## 19. Sampling Conformational Ensembles

`sample` randomizes all rotatable torsions from the extended state, closes against a fixed target across multiple trials, and clusters successful poses by all-atom RMSD without superposition (since the root fragment establishes a shared coordinate frame):

| System | Trials | Closed | Distinct (1 Å Cutoff) | Pairwise RMSD (Min / Median / Max) | Anchor Spread |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MZ1 / 5T35 (16 torsions) | 60 | 60 (100%) | 54 | 0.72 / 3.02 / 6.40 Å | 0.97 Å |
| RN6 / 6BOY (15 torsions) | 40 | 40 (100%) | 13 | 0.59 / 1.22 / 2.32 Å | 0.21 Å |

Multiple distinct linker conformations can satisfy the exact same anchor coordinates within the 0.5 Å tolerance (54 conformations differing by up to 6.40 Å RMSD for MZ1, compared to 13 for RN6). Because ensemble diversity depends on linker chemistry, sampling depth should be tuned per ligand before passing poses to downstream energy scoring.

## 20. Refusal Handling in the CLI

Both reach bounds are evaluated prior to running CCD, allowing impossible targets to be flagged immediately. Testing the chain D linker against the second copy of MZ1 in `5T35` (chain H) outputs:

```text
target distance  64.34 A from root, bound 33.01 A (beyond reach: NO closure exists)
result           REFUSED (stalled) after 107 passes, 1712 bond rotations
```

`close` exits with status `0` on closure and `1` on refusal for integration into shell scripts and Monte Carlo pipelines.

## 21. Package Layout

* `protac_ccd.py`: Main CLI exposing `make-spec`, `info`, `close`, `sample`, `attach`, `move`, `scan`, and `selftest`.
* `src/ccd_linker.py`: Core CCD solver, reach bounds, and PDB output routines.
* `src/linker_spec.py`: Shared bond perception and linker-path analysis (consolidated from `scripts/propose_spec.py` and `scripts/curate_spec.py`).
* `tests/`: Automated suite of 38 `pytest` unit and integration tests.


# Part 5 — the energy function

Layers one and two answer whether the linker can span an arrangement of the two
proteins. That is geometry, and it says nothing about whether the arrangement is
any good. This part adds the energy, which is what the Monte Carlo layer will
sample against.

## 22. What the paper actually specifies

The source is Villegas, Vaid, Johnson and Moore, *Computational and Structural
Biotechnology Journal* 21 (2023) 1885 to 1892, section 2.3. Read closely, the
energy is far smaller than a force field:

| item | the paper's value |
|---|---|
| terms | van der Waals, electrostatic, dihedral. Nothing else |
| parameters | CHARMM22, PROTAC from the CGenFF web server |
| dielectric | distance dependent, epsilon = r |
| protein internal energy | ignored entirely |
| nonbonded cutoff | 8 Angstrom |
| cap per pairwise term | 1000 kcal/mol |
| cap on PROTAC conformational energy | 30 kcal/mol |
| ensemble score | Boltzmann weighted mean over 100 conformers, beta = 0.5 |
| optimisation | IPOPT |

Section 2.4 then filters to complexes below minus 100 kcal/mol and rescores with
a C-beta density solvation potential and with DFIRE.

Two things the paper does not state, which are therefore options in the code with
CHARMM's convention as the default and both recorded in `assumptions`:

1. Which intramolecular PROTAC pairs are excluded. CHARMM excludes 1-2 and 1-3
   neighbours and gives 1-4 pairs their own parameters, and that is the default.
2. Whether the 1000 kcal/mol cap applies to each pairwise term separately or to
   the sum for a pair. "all pairwise energy terms" reads as the former.

One dimensional oddity worth raising: beta carries units of inverse energy, so
"beta set to 0.5 kcal/mol" cannot be read literally. The value is used exactly as
written and is a command-line option.

## 23. Why this is not a job for a stock force field engine

The energy was built twice, in numpy and on OpenMM, because the choice of library
was an open question. Both are faithful, which the agreement below demonstrates,
but the paper's function is awkward for OpenMM in three specific ways:

- `epsilon = r` is not a dielectric option in any standard force. It has to be
  written out longhand in a `CustomNonbondedForce` expression.
- The per pair cap has no equivalent in any standard force. It goes inside the
  pair energy as `max(-cap, min(cap, ...))`.
- Dropping the protein internal energy would otherwise need an exclusion for
  every pair inside each protein, millions of them. `addInteractionGroup` avoids
  that by never enumerating those pairs.

A fourth point only showed up on measurement. OpenMM's CPU platform refuses a
System whose `CustomNonbondedForce` objects carry different exclusion lists, with
"All Forces must have identical exclusions". Adding the PROTAC's exclusions to
the intermolecular force as well fixes it and changes no energy, since that
force's interaction groups never pair two ligand atoms. Without that, only the
Reference platform is available, which is five times slower again.

## 24. The two engines agree

Checked on the real 5T35 complex, over random rigid-body poses and linker
conformations:

| engine | worst relative disagreement with numpy | one energy call |
|---|---|---|
| numpy | reference implementation | 1.97 ms |
| OpenMM, Reference platform | 2.5e-14 | 304 ms |
| OpenMM, CPU platform | 2.2e-06 | 60 ms |

Machine precision on the Reference platform is the useful result: it means the
two implementations compute the same function, so the numbers below are not an
artefact of either. The CPU platform's 2.2e-06 is its single precision
arithmetic, not a disagreement about the physics.

## 25. Speed, and what it implies for layer three

Measured on 5T35 at all-atom size, 7359 particles:

| what | cost |
|---|---|
| numpy, complete energy | 1.97 ms |
| numpy, protein pair term alone | 0.83 ms |
| numpy, linker-dependent terms alone | 1.06 ms |
| OpenMM CPU, complete energy | 60 ms |
| OpenMM Reference, complete energy | 304 ms |

The protein to protein term depends only on the rigid-body transform, not on
which linker conformer is being scored, so one Monte Carlo step evaluates it once
and reuses it across all 100 conformers. `protein_protein` and `ligand_terms` are
separate entry points for exactly that reason. Projecting a 4000 step annealing
run at 100 conformers per step:

| engine | per step | per run |
|---|---|---|
| numpy, protein term reused | 107 ms | 7 minutes |
| OpenMM CPU | 6.0 s | 6.7 hours |
| OpenMM Reference | 30 s | 34 hours |

The paper aggregated ten runs per landscape. At seven minutes a run that is about
an hour; on OpenMM it is two to fourteen days. The recommendation is therefore
numpy for the energy, with OpenMM kept in the package as the independent check
that validates it.

## 26. Parameters are loaded once, which was the requirement

The whole point of this layer was that no structure is rebuilt per score.
Measured on 5T35:

```
one-time setup (read files, protonate, assign, build trees):  35.83 s
scoring 100 conformers after that:                             0.12 s
per conformer:                                                  1.2 ms
ratio:                                                         290x
```

Scoring the same complex twice returns bit-identical numbers. Most of the 35.8
seconds is OpenMM protonating the two proteins, which a supplied CHARMM PSF
removes entirely.

## 27. Preparing a crystal structure for an all-atom force field

CHARMM22 is all-atom and layers one and two are heavy-atom only, so this is not a
formality. Four separate problems came up on 5T35, each of which silently
produces a wrong energy rather than an error:

- **Ten residues have missing heavy atoms**, all disordered surface side chains
  (four Lys, three Arg, two Asp, one Met). The paper built these in Maestro.
  `prepare.complete_side_chains` builds acyclic side chains in an extended
  rotamer from ideal geometry and records every atom it added. Rings are refused
  rather than guessed. 44 atoms were built across the two bodies of 5T35.
- **Chains end without OXT, and break internally.** A C-terminal residue with a
  bare carbonyl is indistinguishable from a residue whose neighbour is simply
  absent from the file, so no force field can apply a terminal patch. Chain
  segments are detected by a C to N distance above 2 Angstrom, OXT is added at
  each end, and the written file separates segments with TER. The fixed body of
  5T35 has four segments, not three chains.
- **PDB and CHARMM disagree on names.** HIS against HSD, HSE and HSP; isoleucine
  CD1 against CD.
- **A five column residue field is not a number.** Columns 23 to 27 hold a four
  character sequence number and a one character insertion code. Re-justifying a
  stripped `"47"` into five columns turns it into residue 4 with insertion code
  7, which parses cleanly everywhere and is a different residue. The raw slice is
  now kept and written back verbatim, and a test pins it.

After preparation, both bodies come out with exactly integer net charge, minus 5
for VHL with Elongin B and Elongin C and 0 for the BRD4 bromodomain, and no
observed heavy atom moves by more than 5e-4 Angstrom, which is PDB coordinate
rounding.

**OpenMM's hydrogen placement is not reproducible, and that had to be fixed
rather than noted.** `Modeller.addHydrogens` optimises the positions of
rotatable hydrogens with a random search and does not seed it. Three separate
runs on the BRD4 bromodomain of 5T35 placed the hydrogens about 0.1 Angstrom
apart, which moved the protein to protein electrostatic term by several kcal/mol:
minus 110.2, minus 113.2 and minus 118.4 across runs of the same input. An energy
that changes between runs is worse than a slow one, so `prepare.prepare_protein`
protonates once and caches the result, keyed on the hash of the source file, the
chains and the force field. Every later number refers to the run that wrote the
cache. Three runs now agree exactly, and the repeat cost falls from 39 seconds to
1.1 seconds as a side effect. `refresh=True` or deleting `data/.prepared`
protonates again.

A second detail about OpenMM worth recording: it does not store CHARMM's
Lennard-Jones per atom. It carries one `type` index per particle and a pair of tabulated
functions, so the energy reads `acoef(type1,type2)/r^12 - bcoef(type1,type2)/r^6`.
The per particle sigma and epsilon on the plain `NonbondedForce` are placeholders,
zero and one nanometre. Reading those gives a force field with no van der Waals at
all, and no error. The diagonal of the tables inverts to `eps = B^2/4A` and
`Rmin = (2A/B)^(1/6)`, which is what `prepare.charmm_lj_from_system` does.

## 28. Measured on 5T35, crystal pose

The protein to protein term is a real number, from charmm36 protein parameters:

```
protein-protein      vdW  -20.609     electrostatic  -110.222   kcal/mol
```

Minus 131 kcal/mol in total, which sits in the range the paper's own minus 100
kcal/mol rescoring cutoff implies. 13201 pairs fall inside the 8 Angstrom cutoff
and none hits the 1000 kcal/mol cap at the crystal pose.

### Does the protein force field choice matter here? Measured: barely.

The paper used CHARMM22. The current toppar release ships CHARMM36m instead, and
CGenFF v5.0 alongside a v4.6 set kept for back compatibility. That raises an
obvious question, and because the paper discards the protein internal energy the
answer is measurable rather than a matter of judgement.

Only two things survive into this energy for a protein atom: its partial charge
and its Lennard-Jones pair. The charges are **identical** between CHARMM22 and
CHARMM36 for protein, which was checked residue by residue against the templates.
Of twelve CHARMM22 Lennard-Jones types checked, ten match charmm36 exactly and
two do not: CT1, the aliphatic CH carbon that every residue has at CA, and HB1,
the backbone HA. Setting those two back to CHARMM22 values across the 523 CT1 and
434 HB1 atoms of the 5T35 complex:

| protein parameters | vdW | electrostatic | sum |
|---|---|---|---|
| charmm36 as shipped | -20.476 | -113.236 | **-133.711** |
| CT1 and HB1 at CHARMM22 values | -20.196 | -113.236 | **-133.432** |

A difference of 0.28 kcal/mol, 0.21% of the term, and zero in the electrostatics
as expected. CT1 is a buried aliphatic carbon that rarely sits at a
protein-protein interface, so changing its radius by 14% moves almost nothing.

The practical consequence is that `toppar_c32b1.tar.gz` is not needed. The
February 2026 release is sufficient, and the protein force field is not a
decision worth spending a download on for this particular energy function. It
would matter a great deal for anything that kept the protein internal energy,
which this does not.

### CGenFF versions do not mix

Atom types change between CGenFF releases, so a stream file written by the v5.0
program and the v4.6 parameter file do not describe the same force field. Nothing
fails loudly if they are mixed: types that exist in both are found and the rest
raise as missing, which looks like an entirely different problem.
`charmm_params.cgenff_version` reads the version out of the header of either file
and `ligand_from_str` refuses a mismatch with the names of the two files and the
versions each declares. The February 2026 release ships both,
`par_all36_cgenff.prm` for v5.0 and `par_all36_cgenff_v4.6.prm` for v4.6, so
matching them is a matter of reading the stream file's first line.

The protein to ligand and PROTAC internal terms are **not** reported here. They
need CGenFF parameters, which require an academic account on the CGenFF server.
A labelled fixture, `tests/fixtures/mz1_TESTONLY_not_real_parameters.str`,
exercises the code path and is not a source of any number.

## 29. What the solvation term needs

The paper's own conclusion is the reason this matters:

> although energies obtained from all-atom forcefield potentials are unable to
> identify native-like structures on the landscape, empirical potentials can
> consistently identify native-like regions as local minima

So the CHARMM energy alone is not expected to rank poses, and a layer that
computes only section 2.3 will look broken while behaving exactly as published.

`solvation.py` implements the geometry of section 2.4: one C-beta site per
residue, a virtual C-beta built from the backbone for glycine, and neighbour
counts within a radius. On the BRD4 bromodomain of 5T35 the burial runs from 7 to
24 neighbours within 10 Angstrom, median 13, and 14 residues gain burial from the
partner. Turning those counts into an energy is a lookup of residue type against
burial bin, and that table comes from the empirical potential the paper cites.
Without it `EnvironmentPotential.score` raises rather than returning a number. A
fabricated table would produce a plausible landscape that means nothing, which is
the one outcome worth avoiding.

## 30. Still outstanding

| what | why it is needed | who |
|---|---|---|
| CGenFF `.str` for each of the six PROTACs | no ligand parameters, so no protein to ligand or PROTAC internal energy | academic account at cgenff.silcsbio.com |
| `toppar_c36_feb26.tgz` | the matching `par_all36_cgenff.prm` or `par_all36_cgenff_v4.6.prm`, where the standard ligand parameters live | mackerell.umaryland.edu |
| the C-beta burial energy table | section 2.4 rescoring, which is what actually ranks poses | the empirical potential cited at that point |
| a CHARMM PSF per structure, optional | removes protonation, the hydrogen placement problem and every naming problem | CHARMM-GUI PDB Reader |

`toppar_c32b1.tar.gz`, the CHARMM22 archive, was on this list and has been
removed: the measurement above shows it would change the protein term by 0.21%.

## 31. Reproducing part 5

```
python protac_ccd.py selftest --spec specs/synthetic_8joint.json
python protac_ccd.py score --spec specs/mz1_complex.json \
    --cgenff <your>.str --engine both
python protac_ccd.py score --spec specs/mz1_complex.json \
    --cgenff <your>.str --conformers output/mz1_conformations.pdb --beta 0.5
python -m pytest tests -q
```

`selftest` gained four checks that need no PDB and no downloaded parameters: the
Lennard-Jones minimum against its exact value, the 1/r^2 Coulomb form, score
reproducibility, and agreement between the two engines. The suite is 83 tests,
two of which skip until `score` has been run once and populated the prepared
cache they check.

New modules, all under `src/`:

| file | holds |
|---|---|
| `charmm_params.py` | readers for CHARMM rtf, prm, PSF, CGenFF str and OpenMM ffxml |
| `prepare.py` | side chain completion, terminal capping, protonation, parameter extraction |
| `energy.py` | the paper's energy in numpy, with the Boltzmann ensemble average |
| `energy_openmm.py` | the same function through `CustomNonbondedForce` |
| `scoring.py` | assembles a scorable complex from a spec and reports every approximation |
| `solvation.py` | C-beta burial geometry for section 2.4 |


# Part 6 — the real parameters, and what arrived with them

Part 5 was built against a labelled fixture because the CGenFF parameters needed
an academic account. The real files are now in: six stream files from the CGenFF
program and `toppar_c36_feb26.tgz`. Four things turned up that the fixture could
not have shown.

## 32. The CGenFF program is version 4.0, and v5.0 parameters are the right pair

Every stream file declares `CGenFF program version 4.0`, older than either
parameter set the February 2026 release ships. Which to pair it with is an
empirical question, not a judgement, so it was measured. Atom type coverage and
dihedral coverage, over all six ligands:

| ligand | atoms | types | LJ types missing, v5.0 | missing, v4.6 | dihedrals | unmatched v5.0 | unmatched v4.6 |
|---|---|---|---|---|---|---|---|
| 759 | 130 | 30 | 0 | 0 | 336 | **0** | 32 |
| RN6 | 105 | 26 | 0 | 0 | 287 | **0** | 47 |
| FX8 | 125 | 31 | 0 | 0 | 343 | **0** | 30 |
| RN3 | 108 | 28 | 0 | 0 | 290 | **0** | 50 |
| TKY | 164 | 29 | 0 | 0 | 440 | **0** | 57 |
| WEP | 144 | 37 | 0 | 0 | 405 | **0** | 25 |

Every atom type resolves in both. The dihedrals decide it: `par_all36_cgenff.prm`
covers all of them and `par_all36_cgenff_v4.6.prm` leaves 25 to 57 per ligand
unparameterised, which would silently zero those torsions. So v5.0 is the pairing,
despite the version numbers not matching. The version check in
`charmm_params.py` was therefore softened from an error to a recorded note: the
string is weak evidence and coverage is the real test, which does raise.

## 33. The penalties are high, and they belong in any write-up

CGenFF reports how far it had to extrapolate. Its own guidance is that above 50
validation is recommended and above 100 extensive validation is required.

| ligand | parameter penalty | charge penalty |
|---|---|---|
| 759 (MZ1) | **130.0** | 53.0 |
| RN6 | **130.0** | 53.0 |
| RN3 | **130.0** | 53.0 |
| FX8 | 72.5 | 34.3 |
| WEP | 52.0 | 43.1 |
| TKY | 39.0 | 44.3 |

Three of the six are over 100 on parameters and five of six are over 50 on
charges. These are not clean parameters, and the published energies for these
systems rest on the same kind of extrapolation. Every penalty is printed by
`score` as an APPROXIMATION line rather than buried.

## 34. CGenFF adds a halogen lone pair, which is easy to lose

The three chlorinated ligands came back with one atom more than went in: `LP1`,
type `LPH`, a massless site placed by

```
LONEPAIR COLI LP1  CL1  CBY  DIST 1.6400 SCAL 0.0
```

This is the halogen sigma hole, the positive patch opposite the carbon that makes
chlorine a weak electrophile. It carries +0.050 e and, having `eps` and `Rmin/2`
of exactly zero, contributes only electrostatics. Two ways to get it wrong:
dropping it leaves the ligand at -0.050 e instead of neutral, and keeping it
without the exclusion gives a spurious contact with its own host chlorine 1.64 A
away. Both are handled. The site is recomputed from its hosts on every
evaluation, and a synthetic bond puts it in the exclusion list without letting it
generate dihedrals, which is why `LigandBody` carries `bonds` and
`exclusion_bonds` separately.

## 35. Ligand hydrogens have to be built, and they move

The crystal has no ligand hydrogens and the spec of layers one and two is
heavy-atom only. CGenFF's topology has all of them with a charge each, so they
cannot be left out. `prepare.add_ligand_hydrogens` places them by completing the
parent's coordination at standard bond lengths, reading the geometry from the
stream file's own connectivity. For MZ1 that is 60 hydrogens onto 69 heavy atoms,
and the result is a neutral molecule to four decimal places.

They are rebuilt on every evaluation rather than stored, because a torsion
rotation moves their parents. For a terminal hydrogen that is exact and not an
approximation: the parent's heavy neighbours fix the position completely.
`LigandBody.to_all_atom` accepts heavy-atom, hydrogen-complete or fully expanded
coordinates, so every caller upstream can keep working in heavy atoms.

## 36. MZ1 on 5T35, with real parameters throughout

| term | vdW | electrostatic |
|---|---|---|
| protein to protein | -20.476 | -113.236 |
| protein to ligand | -75.811 | -5.190 |
| ligand internal | 117.165 | 34.934 |
| ligand dihedral | | 71.329 |

Intermolecular **-214.712 kcal/mol**, PROTAC conformational energy 223.429 raw
and 30.000 after the cap, total **-184.712 kcal/mol** over 19929 pairs with none
hitting the per pair cap. The two engines agree to **1.1e-15 relative** on this,
with real parameters rather than a fixture.

**The conformational term is pinned at its cap, and that is a problem to raise.**
223 kcal/mol against a 30 kcal/mol ceiling means the term carries no information:
it would be the same constant at every Monte Carlo step and could be deleted
without changing a single acceptance. The cause is that the paper minimised its
input in Maestro with heavy atoms constrained to within 0.3 Angstrom, and this
crystal geometry with geometrically built hydrogens is not minimised. Without
that minimisation step the PROTAC conformational energy is not doing the job the
paper gave it.

## 37. Correction to section 28: five types differ, not two, and by 0.3%

Section 28 reported a 0.21% difference between CHARMM22 and CHARMM36 protein
parameters, from a reference set written from memory. With the real
`par_all22_prot.prm` in hand, that reference was eight of twelve values right,
and the comparison is withdrawn. Two specific errors: CT2 and CT3 were wrong, and
HB1 does not exist in CHARMM22 at all, so "HB1 differs" was meaningless.

Measured properly, by comparing the two files directly, **five** Lennard-Jones
types differ:

| type | CHARMM22 eps | Rmin/2 | CHARMM36 eps | Rmin/2 |
|---|---|---|---|---|
| CT1 | 0.0200 | 2.2750 | 0.0320 | 2.0000 |
| CT2 | 0.0550 | 2.1750 | 0.0560 | 2.0100 |
| CT3 | 0.0800 | 2.0600 | 0.0780 | 2.0400 |
| CPT | 0.0900 | 1.8000 | 0.0990 | 1.8600 |
| CY | 0.0700 | 1.9924 | 0.0730 | 1.9900 |

Swapping those five across the 1341 affected atoms of the 5T35 complex, 18.4% of
it, with every charge held identical, moves the protein pair term from -133.711
to -133.283 kcal/mol. **A difference of 0.43 kcal/mol, 0.32% of the term**, and
2.1% of its van der Waals part. The charges are identical between the two force
fields, so the electrostatics do not move at all.

The conclusion of section 28 survives with a corrected number: for an energy that
discards protein internal terms, the protein force field version is worth a
fraction of a percent. An attempt to run the swap through the residue topology
instead produced a net charge of -1.525 e where -5 was required, because the two
force fields name hydrogens differently (CHARMM36's HB3 against CHARMM22's HB1,
and H against HN); that route needs a naming map and was abandoned in favour of
the direct type comparison above.


# Part 7 — does it generalise?

Part 6 scored one system. The question that matters for the larger project is
whether anything in the energy layer is specific to 5T35. Tested by building two
further systems from nothing but their PDB entry and their CGenFF file.

## 38. What generalised without changes

**Chain assignment.** `attach` was given both possible assignments for each
structure and refused the wrong one both times, on the geometric test that the
protein bonded to the root end cannot be the one that moves:

| structure | fixed | mobile | verdict |
|---|---|---|---|
| 6BOY | A,C | B | refused, "the two proteins look swapped" |
| 6BOY | B | A,C | accepted |
| 6W8I | A | D | accepted |
| 6W8I | D | A | refused |

**Ligand handling.** Every one of the six CGenFF files resolved completely:
every atom type found, every proper dihedral parameterised, net charge zero to
four decimal places, hydrogens built, halogen lone pairs placed where present.

| ligand | heavy | H built | lone pairs | dihedrals matched | unmatched |
|---|---|---|---|---|---|
| 759 | 69 | 60 | 1 | 416 | 0 |
| RN6 | 59 | 45 | 1 | 355 | 0 |
| TKY | 85 | 79 | 0 | 529 | 0 |

**Anchor validation.** A first guess at RN6's anchors was refused for a 1.05
Angstrom squared triangle, which is the check working rather than failing. The
largest rigid fragment of RN6 admits a 14.85 Angstrom squared triangle, found by
maximising the area over the fragment, and that spec built cleanly.

## 39. What did not generalise, and the fix

Protonation failed on 6BOY and 6W8I, both on an incomplete aromatic ring:
`No template found for residue 310 (TYR)`. Part 5 refused to rebuild rings on
the grounds that walking a chain outward cannot close one.

Surveying all six structures showed the problem is both small and uniform:

| structure | residues | missing heavy atoms | all in rings? |
|---|---|---|---|
| 5T35 | 901 | 0 | |
| 6BOY | 1310 | 7 | yes, 1 TYR |
| 6HAY | 930 | 11 | yes, 1 PHE and 1 HSD |
| 6BN7 | 1305 | 7 | yes, 1 TYR |
| 6W8I | 1044 | 31 | yes, 3 TYR, 2 PHE, 1 HSD |
| 7KHH | 470 | 0 | |

Nine ring residues in all, and in every case the whole ring was missing from CG
outwards with CB resolved. That is the tractable case, because the ring is a
rigid planar unit: once CB is placed only chi1 and chi2 are free, and both are
rotamer choices recorded as guesses like any other built atom. `RING_BUILD` now
holds standard geometry for PHE, TYR, TRP and the histidine tautomers, and
proline is still refused, since its ring closes onto the backbone nitrogen and
ideal geometry would leave that closure strained. A test checks that a rebuilt
phenylalanine ring closes, with every bond between 1.30 and 1.45 Angstrom, and
is planar to an out-of-plane singular value below 1e-6.

After that, every one of the six structures completes with zero missing heavy
atoms.

## 40. Three systems scored end to end

| system | protein-protein vdW | elec | protein-ligand vdW | elec | intermolecular | total | per call |
|---|---|---|---|---|---|---|---|
| 5T35 / MZ1 | -20.58 | -103.33 | -73.82 | -1.75 | **-199.49** | -169.49 | 5.6 ms |
| 6BOY / RN6 | -98.79 | -256.62 | -57.49 | -38.63 | **-451.53** | -421.53 | 15.3 ms |
| 6W8I / TKY | -4.41 | -38.50 | -67.50 | -10.25 | **-120.65** | -90.65 | 5.5 ms |

The spread is mostly interface size: 6BOY's mobile body is chains A and C
together, 7308 atoms, against 727 for 6W8I's chain D. Two cautions on these
numbers. The chain pairings were chosen to satisfy the linker, which is not the
same as being the biological interface, and for an entry with several copies in
the asymmetric unit that choice deserves checking. And the PROTAC conformational
term is at its 30 kcal/mol cap in all three, for the reason given in section 36.

## 41. A reproducibility limit the cache does not remove

Clearing the prepared cache and rebuilding it moved the 5T35 protein
electrostatic term from -113.24 to -103.33 kcal/mol. The cache makes a number
reproducible for as long as it stands, which is what section 27 claimed, but it
does not make the number canonical: a different protonation run gives a
different cache and a shift of several kcal/mol. The honest reading is that
OpenMM's hydrogen placement is a source of a few percent uncertainty in the
electrostatic term, and the way to remove it rather than freeze it is to hand in
a CHARMM PSF, where the hydrogens were placed once by CHARMM-GUI or Maestro and
never move again.


# Part 8 — does the energy mean anything, and can a search use it?

Written after the meeting of 17 December 2026.  Two things were settled there.
Dr. Villegas asked for a specific check before any search: generate random
moves, do not accept or reject any of them, and see whether the arrangements
that come out lower in energy are the ones with less clashing.  And he ruled out
a separate minimisation step, on the grounds that the Monte Carlo is what brings
the energy down.  Section 42 is the check he asked for and section 44 tests the
claim he made.


## 42. Random moves, scored, with nothing accepted or rejected

`scan --score` makes random rigid-body moves of the target protein, closes the
linker onto each one, scores it and counts how many atom pairs end up closer
than 2.5 Angstrom.  No move is ever rejected on energy, so this surveys the
landscape rather than searching it.  The clash count is computed by
`PaperEnergy.clashes`, on exactly the coordinates the energy saw, hydrogens
included, so the two numbers cannot drift apart.

717 arrangements of MZ1 on 5T35, at six displacement magnitudes from 1 degree
and 0.2 Angstrom up to 30 degrees and 5 Angstrom, 60 trials each, in two
conditions.

| linker start | n | energy, min / median / max (kcal/mol) | clashing pairs, min / median / max | Pearson | Spearman |
|---|---|---|---|---|---|
| crystal torsions | 360 | -181 / -132 / 189 837 | 30 / 53 / 824 | +0.983 | +0.632 |
| re-closed from extended | 357 | 2 465 / 78 791 / 314 853 | 78 / 336 / 1 196 | +0.971 | +0.942 |

The answer to the question as asked is yes, in both conditions and on both
correlation measures.  Splitting the crystal-start set at its quartiles, the
lowest energy quarter has a median of 53 clashing pairs and the highest quarter
145.  The energy is measuring overlap, which is the least it had to do.

Two things in that table matter more than the correlation.

**The linker conformation dominates, not the protein pose.**  The first run of
this check used `scan`'s default, which re-closes the linker from fully extended
on every trial.  Under that default a 1 degree move scored a median of 81 706
kcal/mol and a 30 degree move 65 354: no trend at all, because the randomly
closed linker was jamming into the protein and swamping everything the protein
move did.  Holding the linker at its crystal torsions instead recovers the trend
completely:

| displacement | 1 deg | 3 deg | 6 deg | 12 deg | 20 deg | 30 deg |
|---|---|---|---|---|---|---|
| median energy, kcal/mol | -169 | -169 | -140 | +1 208 | +4 617 | +10 603 |

That is the behaviour a usable energy landscape has to show, and it is also the
explanation for the Boltzmann average of +2 451 kcal/mol reported at the
meeting: that number came from 50 independently re-closed conformers, every one
of which overlapped the protein.  It is a property of how the conformers were
generated, not of the energy function.

**The closest contact distance is useless as a clash measure here.**  Its
Spearman correlation with energy across the whole set is +0.015.  Almost every
arrangement has some pair at around 0.3 Angstrom, so the minimum saturates
immediately and carries no information.  The count of pairs below a threshold
does carry information.  Anything built on `min_protein_distance` alone, which
layer two reports, would therefore be measuring nothing.

**An honest result that did not have to come out this way.**  The lowest energy
found anywhere in the crystal-start set is -181.4 kcal/mol, which is 12 kcal/mol
below the crystal pose itself at -169.5.  So this energy function does not place
its minimum exactly on the deposited structure.  That is consistent with the
paper's own conclusion that an all-atom force field energy does not by itself
identify native-like structures, and it is the reason section 2.4 exists.


## 43. The Monte Carlo layer

`src/monte_carlo.py` takes two callables and drives them:

```
mover(state, rng)  ->  (new_state, info)   or (None, info) if impossible
scorer(state)      ->  energy, or None if it cannot be scored
```

That is the interface Dr. Villegas described: feed in the energy from the last
step, get back a trial move, hand it to the mover, score what comes back, hand
that to the Monte Carlo.  The module imports nothing from the rest of the
project.  It knows nothing about proteins, linkers or force fields, which is
what lets `selftest` check the search on an analytic landscape with no structure
file in sight, and what lets the 26 tests in `tests/test_monte_carlo.py` fail
only when the search itself is wrong.

The protocol defaults to the paper's section 2.3: 4000 steps, starting
temperature 3000, exponential cooling with a time constant of 1000, maximum
rotation 10 degrees, maximum translation 0.5 Angstrom, ten independent runs.

Acceptance is Metropolis on `exp(-dE / T)` with the energy in kcal/mol and no
Boltzmann constant, so T is a reduced temperature on the same scale as the
energies.  The paper gives no units for its 3000, and this is the only reading
under which the schedule behaves like a cooling schedule: at T = 3000 a 100
kcal/mol uphill step is taken about 97 percent of the time, and by step 4000,
where T has fallen to 55, about 16 percent.  Both ends are pinned by a test, so
a later change to the constants cannot silently destroy the annealing.

Two decisions worth recording.

**A step whose linker will not close is rejected outright, never scored.**  It
is not given a large energy and allowed to compete; it does not reach the
acceptance test at all.  Giving it a number would mean inventing one, and the
number chosen would set how often the search wandered into geometrically
impossible regions.

**The pose is carried as a transform back to the crystal frame, not as
accumulated coordinates.**  Each state stores the rotation and translation that
map the original protonated coordinates onto the current pose, and every score
is computed from the originals.  Over 4000 steps, transforming coordinates by
the previous pose each time would accumulate rounding into the trajectory.


## 44. Does the search actually bring the energy down?

Starting at the crystal pose answers nothing, because the search is being asked
to improve on the answer.  A short run confirms it cannot: over 2 runs of 60
steps the best energy stayed at the starting -169.486 and never improved.  The
useful experiment is to displace the proteins first and ask whether the search
finds its way back, which is Dr. Villegas's claim that the Monte Carlo does the
minimising.  `mc --displace` sets that up.

Ten runs of 4000 steps, from a pose displaced 20 degrees and 3 Angstrom, with
everything else at the published values.  40 000 steps in 1705 s, 42.6 ms each.

| | kcal/mol |
|---|---|
| crystal pose, for reference | -169.486 |
| start, after the displacement | +1 012.956 |
| best found, over all ten runs | **-151.363** |
| best per run, median | -81.069 |
| best per run, worst | -54.833 |
| final state per run, median | +67.770 |

So the claim holds in the direction that matters.  The search recovered 1 164
kcal/mol without any minimisation step, and the structure it found has 39
clashing pairs against 77 at the displaced start and 53 in the crystal pose
itself.  It did not quite get back to -169.5, stopping about 18 kcal/mol short,
which for a rigid-body search on a 10 degree step size is a reasonable place to
stop.

Of the 40 000 proposed steps, 529 were refused because the linker would not
close: a median of 59 per run, about 1.5 percent.  Layer two's geometric filter
is therefore doing real work inside the search without dominating it.


## 45. The schedule does not converge, and the units are the likely reason

The run above succeeds and still shows something wrong.  Two numbers give it
away.

**Nine of the ten runs found their best energy in the first 250 steps and never
came back to it.**  Run 2 reached -151.4 at step 93 and finished at +166.5.  Run
9 reached -122.2 at step 26 and finished at +211.9.  Over the last 500 steps the
median accepted energy across runs is +94, which is 175 kcal/mol above where
those same runs had already been.  The remaining 3 900 steps of each run did no
useful work.

**The acceptance rate barely moves.**  Pooled over all ten runs:

| steps | mean T | accepted | median accepted energy |
|---|---|---|---|
| 0 to 500 | 2 362 | 85.5 % | +1 161 |
| 500 to 1 500 | 1 151 | 84.3 % | +1 173 |
| 1 500 to 2 500 | 423 | 80.3 % | +381 |
| 2 500 to 3 500 | 156 | 79.2 % | +122 |
| 3 500 to 4 000 | 71 | 76.8 % | +94 |

A simulated annealing run is supposed to end with an acceptance rate in the low
single digits.  This one ends at 77 percent, and the share of accepted moves
that go uphill is 33 percent at the start and still 33 percent at the end.  The
temperature falls by a factor of 55 and the search does not notice.  It is not
annealing; it is a random walk with a slowly tightening leash.

The reason is a unit ambiguity in the paper, and it is the same ambiguity as the
one in beta.  Section 2.3 gives the starting temperature as 3000 and does not
say in what.  Implemented as written, with the energy in kcal/mol and no
Boltzmann constant, T = 3000 means an uphill step of 100 kcal/mol is taken 97
percent of the time, and the final T = 55 still takes it 16 percent of the time.
Near the basin, where neighbouring poses differ by tens of kcal/mol, the search
can never settle.

Read as Kelvin, with k_B = 0.0019872 kcal/mol/K, the same schedule runs from
5.96 to 0.109 kcal/mol, which is 500 times colder and freezes hard.  That is the
reading under which 3000 and 1000 are ordinary numbers for an annealing run, and
it is almost certainly what was meant.  Section 46 tests it.


## 46. Testing the two readings against each other

The same problem, the same code, the same displaced starting pose, the same
cooling time constant of 1000 and the same 4000 steps.  The only difference is
the number passed to `--t-start`.

| | as written, 3000 to 55 | as Kelvin, 5.96 to 0.109 |
|---|---|---|
| runs | 10 | 3 |
| best found | -151.4 | **-197.5** |
| best per run, median | -81.1 | **-189.0** |
| best per run, worst | -54.8 | -144.2 |
| final per run, median | +67.8 | **-189.0** |
| gap between best and final, per run | 57 to 334 | **0.000, every run** |
| step at which the best was first reached | 26 to 256, except one at 3944 | 2 664, 3 191, 3 658 |
| uphill moves accepted, last 500 steps | 25.3 % | **0.0 %** |
| steps whose linker would not close | 59 per run | 0 per run |

Every run of the Kelvin reading finished sitting exactly on its own best
structure, with a gap of 0.000 kcal/mol, and had accepted no uphill move since
step 2 544.  That is a converged anneal.  Every run of the reading as written
finished between 57 and 334 kcal/mol above a structure it had already visited
and thrown away.  The difference is not marginal and it is not a tuning
preference: one of these is a search and the other is a random walk.

All three Kelvin runs also finished below the crystal pose, at -144.2, -189.0
and -197.5 against -169.5, and the best structure has 47 clashing pairs against
the crystal pose's 53.  This is the clearest statement yet of the limitation the
paper itself reports: once the search is actually able to converge, what it
converges on is not the deposited structure.  The energy function is doing what
it was asked to do, and what it was asked to do is not enough to identify the
native pose.  That is the argument for section 2.4, and for the empirical
potentials generally.

**What is not established.**  That k_B times Kelvin is what the paper meant is
an inference from the numbers behaving correctly under it, not something the
paper states.  3000 K is also a physically odd temperature to anneal a protein
complex at, so "3000" may be a reduced temperature in units the methods section
did not record.  What the comparison above does establish is that the schedule
as literally written does not converge on this energy scale, so some such factor
has to be present.  The question is worth putting to Dr. Villegas directly, and
it is the same unit question as the one hanging over beta in section 2.3.

Until it is settled, `--t-start` stays a command-line argument with the
published default, so the tool reproduces the paper as written and the
alternative is one flag away.


## 47. Still outstanding after part 8

1. The temperature units, above, and beta's units from section 22.
2. The C-beta burial energy table for section 2.4, which is still the piece that
   would let the pipeline rank poses rather than only score them.
3. The PROTAC conformational term is still pinned at its 30 kcal/mol cap in
   every run, so it contributes a constant and discriminates nothing.
4. `--conformers` above 1 is implemented and untested at the paper's value of
   100, which would cost a hundred closures and a hundred energy calls per step.
5. A port of the energy to PyRosetta, agreed at the meeting of 17 December as
   the step after this one.


## 48. Reproducing part 8

```bash
# section 42, the sanity check, one magnitude of six
protac_ccd.py scan --spec specs/mz1_complex.json --trials 60 \
    --rotation 12 --translation 2 --score --start crystal --seed 7 \
    --csv scan_12deg.csv

# section 44, the published schedule
protac_ccd.py mc --spec specs/mz1_complex.json \
    --steps 4000 --runs 10 --seed 1 \
    --displace 20 --displace-translation 3 \
    --out output/mz1_mc_best.pdb --csv mc_trace_displaced.csv

# section 46, the Kelvin reading
protac_ccd.py mc --spec specs/mz1_complex.json \
    --steps 4000 --runs 3 --seed 1 --t-start 5.96 \
    --displace 20 --displace-translation 3 \
    --out output/mz1_mc_best_kelvin.pdb --csv mc_trace_kelvin.csv

# the search mathematics, no PDB and no parameters needed
protac_ccd.py selftest --spec specs/synthetic_8joint.json
python -m pytest tests -q
```

Timings on the machine used here: 28 minutes for the ten published-schedule
runs, 5 minutes for the three Kelvin runs, 42.6 and 26.3 ms per step
respectively.  The difference in cost per step is the acceptance rate: a
rejected move costs only the closure, while an accepted one also costs the
bookkeeping, and the warm schedule accepts three times as often.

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

$$b = \sum_i R_i (p_i \cdot r_i), \quad c = \sum_i R_i (p_i \cdot s_i), \quad \alpha^* = \operatorname{atan2}(c, b)$$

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

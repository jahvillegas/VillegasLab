# Layer one — CCD closure on linker coordinates: test and benchmark report

Cyclic coordinate descent acting on a molecule's own torsions, with no protein,
no energy function and no force field. The module is `src/ccd_linker.py`; the
numbers below come from `scripts/benchmark.py` (2,400 trials,
`results/benchmark_trials.csv`).

## 1. The rotation step, derived from Canutescu & Dunbrack 2003

Rotating about an axis through `O` with unit direction **t**, an anchor **M**_i
with permanent target **F**_i:

```
O_i = O + ((M_i − O)·t) t          foot of the perpendicular from M_i
R_i = |M_i − O_i|                  perpendicular (lever-arm) distance
r_i = (M_i − O_i)/R_i              unit vector in the rotation plane
s_i = t × r_i                      its in-plane normal
p_i = (F_i − O_i) − ((F_i − O_i)·t) t    target projected into the plane

M_i(α) = O_i + R_i cos α · r_i + R_i sin α · s_i
```

The axial component of **F**_i − **M**_i does not change with α, so

```
S(α) = Σ_i |F_i − M_i(α)|² = const − 2 Σ_i R_i [ (p_i·r_i) cos α + (p_i·s_i) sin α ]
```

Minimising `S` means maximising `b cos α + c sin α`, hence

```
b = Σ_i R_i (p_i·r_i)      c = Σ_i R_i (p_i·s_i)      α* = atan2(c, b)
```

**The `R_i` factor is not optional.** It is the perpendicular-distance weighting
that falls out of the derivation: each anchor's contribution to `S` scales with
its own lever arm, so an anchor 5 Å from the axis must outweigh one 0.3 Å from
it. Without `R_i` the formula solves a different problem — the angle that best
matches three *directions*, not three *positions*. Two tests pin this down:
`test_lever_arm_weighting_is_required` constructs a geometry where the
unweighted angle gives a strictly larger sum of squares, and
`test_angle_matches_brute_force_for_three_anchors` checks the closed form against
a dense 36,000-point scan over all angles for random three-anchor geometries.
A single anchor rotated by a known φ is undone to within 1e-9 Å
(`test_angle_recovers_a_known_rotation_exactly`).

## 2. Protocol

Each trial: record the current anchor coordinates as permanent targets, displace
the molecule, then run CCD — iterate over the rotatable bonds in spec order, and
for each one apply α* as above. Converged when the anchor/target RMSD ≤ 0.5 Å;
discarded after 10,000 iterations, where one iteration is one full pass over the
rotatable-bond list. 200 independent trials per cell, fixed seeds.

Two perturbation modes:

- **rigid** — the specified displacement: random rotation (uniform angle on
  [0, θmax] about a uniformly random axis, applied about the centroid) plus a
  random translation of magnitude uniform on [0, dmax]. Internal geometry
  untouched. Whether the anchors can be recovered is not guaranteed.
- **torsion** — every rotatable torsion is randomised by a uniform deviate. The
  perturbed state is reachable from the start by torsion moves, so a solution
  provably exists and any failure is CCD descending into a local minimum rather
  than a geometric impossibility. This mode is what isolates the mathematics.

## 3. Results

| case | torsions | perturbation | median initial RMSD (Å) | success | median iterations | median bond rotations | median final RMSD (Å) | median RMSD when failed (Å) |
|---|---|---|---|---|---|---|---|---|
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

Iteration spread for the real linker (converged trials): 10°/0.5 Å → p50 1,
p90 2, max 3; 30°/1 Å → 3 / 15 / 32; 60°/2 Å → 11 / 44 / 97; 180°/5 Å → 27 /
155 / 2,784. Nothing approaches the 10,000-iteration cap except trials that
never close at all.

### Synthetic case (`specs/synthetic_3joint.json`, `specs/synthetic_8joint.json`)

An ideal-geometry chain capped by a rigid three-atom tip that carries the
anchors. With three joints and a moderate torsion-space perturbation the closure
is exact and immediate: 100% at a median of 2 passes (4 individual bond
rotations). This is the trivial-geometry confirmation that the math closes.

The three-joint chain also shows the geometric limit cleanly. Against a full
6-DOF rigid displacement it closes 9% of the time — three torsions cannot in
general place three anchor points, which impose six independent constraints, no
matter how exact each rotation is. At ±180° in torsion space it closes 54%:
a solution exists by construction, but CCD is a descent method and the remaining
46% stall in local minima. Eight joints lift the rigid-displacement success rate
to 100% / 100% / 96.5% / 84% across the four magnitudes.

Caveat on the easiest cell: at 10°/0.5 Å, 74% of the 8-joint trials start
already within the 0.5 Å tolerance (median initial RMSD 0.38 Å), hence the
median of 0 iterations. The corresponding figure for MZ1 is 38%.

### Real linker: MZ1 from 5T35 (`specs/mz1_5t35.json`)

PDB 5T35 chain D, ligand `759` — MZ1, the VHL-ligand/PEG3/JQ1 degrader —
69 heavy atoms read with Biopython. Connectivity inferred from covalent radii;
12 rotatable bonds taken as the acyclic single bonds on the path between the two
warheads (CCN–NBN, CBT–CBD and the PEG3 chain through CAW–NBL), with both amide
C–N bonds (1.337 Å, 1.369 Å) and all ring bonds held fixed. Anchors: OAI, CAB
and CL1 — three mutually rigid atoms spread across the JQ1 warhead (pairwise
7.7 / 8.6 / 10.1 Å, triangle area 32 Å²), the fragment distal to every rotatable
bond.

Closure is essentially always possible for this linker: 100% at displacements up
to 60°/2 Å and 98% even at 180°/5 Å, where the anchors start a median 8.6 Å off
target. Median cost is 27 passes at the hardest setting. The twelve PEG torsions
give the JQ1 end far more reach than the six degrees of freedom it needs, which
is the geometric reason this method is worth building: at layer three, a
rejected closure means the linker genuinely cannot span that protein–protein
arrangement.

### Internal geometry

Over 50 MZ1 closures at 180°/5 Å the largest change in any of the 75 bond
lengths was 3.4e-12 Å, and the largest change in the anchor triangle was
3.0e-12 Å — torsional moves only, to machine precision. The same invariance is
asserted in the test suite for every bond of the synthetic chain.

## 4. Things to know before layer two

1. **Final RMSD clusters just under tolerance** (median 0.40–0.50 Å). CCD stops
   at the first pass that crosses the threshold, so these numbers report where
   the loop exits, not how close it could get. Tightening `rmsd_tolerance`
   costs iterations but converges fine — exercised at 0.05 Å in the tests.
2. **Failures are expensive.** A trial that cannot close burns all 10,000
   iterations (≈20 s for MZ1), while a successful one takes milliseconds.
   For a Monte Carlo loop that calls closure after every rigid-body move, a
   stall detector — abort when the RMSD has not improved over the last k passes
   — would cut the cost of rejected moves by orders of magnitude. Not
   implemented here, since the specified protocol is a hard 10,000-iteration
   cap.
3. **Two geometric preconditions** decide feasibility before the algorithm gets
   a say: every anchor must lie distal to every rotatable bond (a bond cannot
   move an atom on its near side), and at least six effective torsions are
   needed to recover three anchors after a rigid-body move.
   `spec.anchor_reachability()` reports both.
4. **Bond perception is a heuristic.** `scripts/propose_spec.py` infers
   connectivity from covalent radii and flags bonds too short for a single bond
   (amide, conjugated, double) instead of guessing; the final rotatable-bond
   list is a curated spec file, not a program output. For benchmark structures
   with unusual chemistry, check the `_review` block before running.
5. **Hydrogens are excluded by default** and no clash or torsion-strain check is
   applied — a closed conformation here is geometrically closed, not physically
   reasonable. That is layer two's job.

## 5. Reproducing

```
python -m pytest tests -q                 # 21 tests
python scripts/propose_spec.py --pdb data/5t35.pdb --chain D \
       --resname 759 --resseq 301 --out specs/mz1_5t35_draft.json
python scripts/benchmark.py --trials 200  # add --cases k --tag _ck to split
```

5T35 was downloaded from RCSB (`https://files.rcsb.org/download/5T35.pdb`).
No Rosetta, no OpenMM, no energy function anywhere in this layer.


---

# Part 2 — all six benchmark systems, and viewable closures

Layer one now runs on every PROTAC ternary-complex structure in the benchmark
set. Nothing in `src/ccd_linker.py` changed to accommodate them except the
addition of PDB output: each system is a spec file produced by
`scripts/curate_spec.py` and edited if needed.

## 6. Curating a spec automatically

`scripts/propose_spec.py` lists candidate torsions; `scripts/curate_spec.py`
makes the two decisions a PROTAC closure actually needs, so a new structure is
one command rather than an afternoon of picking atoms.

1. Cut the molecule at every acyclic single bond between two non-terminal heavy atoms, and treat each resulting rigid fragment as a node of a tree.
2. Take the two warhead cores to be the fragment pair that maximises the size of the smaller one, subject to at least six free bonds lying between them. Six is the degree-of-freedom floor for three anchors, and maximising the smaller core guarantees both ends can carry a well-spread anchor triangle.
3. Rotatable bonds are the free bonds on the tree path between those two cores, oriented so the anchor side is always distal. Torsions off that path cannot change core-to-core geometry and are held fixed and reported.
4. Anchors are the three off-axis atoms of the anchor-side core with the largest triangle area. Excluding atoms that lie on a rotation axis means every anchor is driven by every torsion.

Two alternatives were tried and rejected on these molecules. Taking the ends of
the longest torsion chain puts the anchors on small terminal rings (triangle
areas of 3–6 Å², poor leverage on orientation). Taking simply the two largest
fragments fails on 6W8I, where both land on the same warhead and leave only two
torsions between them. The rule above gives 13–16 torsions on all six.

## 7. The six systems

100 trials per cell, tolerance 0.5 Å, cap 10,000 passes; 4,200 trials in total
(`results/benchmark_trials_all.csv`).

| system | heavy atoms | torsions | anchors (triangle area) | success 60°/2 Å | success 180°/5 Å | median passes at 180°/5 Å | median final RMSD (Å) | success, torsion ±180° |
|---|---|---|---|---|---|---|---|---|
| MZ1-5T35 | 69 | 16 | NBJ, CAC, CL1 (30.6 Å²) | 100% | 100% | 11 | 0.496 | 100% |
| RN6-6BOY | 59 | 14 | C, C39, N6 (14.9 Å²) | 100% | 100% | 18 | 0.497 | 100% |
| FX8-6HAY | 65 | 15 | O9, C11, O14 (5.1 Å²) | 100% | 100% | 17 | 0.496 | 100% |
| RN3-6BN7 | 62 | 13 | C, C3, C42 (12.2 Å²) | 100% | 99% | 20 | 0.498 | 100% |
| TKY-6W8I | 85 | 16 | C12, C15, O8 (8.0 Å²) | 100% | 100% | 11 | 0.498 | 100% |
| WEP-7KHH | 77 | 14 | C53, C67, C80 (17.4 Å²) | 100% | 100% | 27 | 0.498 | 100% |
| MZ1-5T35-manual | 69 | 12 | OAI, CAB, CL1 (32.1 Å²) | 100% | 93% | 35 | 0.499 | 100% |

![Median passes to close against displacement magnitude for all six benchmark linkers]({{artifact:9c362c9c-a33f-41f5-a701-8ffa2c5d56db}})

Every linker closes. The two deviations from 100% are RN3/6BN7 at 99% and the
hand-curated 12-torsion MZ1 spec at 93%, both at the largest displacement.
The automatic 16-torsion MZ1 spec closes 100% of the same trials and in a
median of 11 passes rather than 35 — more torsions means both a higher success
rate and a cheaper descent, which is the expected behaviour for a method whose
only failure mode at this layer is running out of degrees of freedom.

Cost scales with displacement, not with molecule size: TKY from 6W8I is the
largest ligand at 85 atoms and is among the cheapest to close, while WEP from
7KHH needs the most passes at 27. What matters is how far the anchors start
from their targets and how the torsions are distributed along the linker.

FX8 from 6HAY is the one spec worth a second look before layer two: its anchor
triangle is only 5.1 Å², because that ligand's warheads fragment into smaller
rigid pieces than the others. It closes 100% of trials regardless, but three
anchors that close together constrain orientation weakly, so a hand-picked
anchor set would be a reasonable edit to its spec file.

## 8. Viewable closures

`scripts/visualize_closure.py` writes two PDB files per system, both viewable
directly. B-factors encode the role of each atom, so colouring by B-factor shows
the mechanism: 100 = anchor, 75 = rotatable-bond atom, 50 = moved by at least
one torsion, 0 = held fixed.

**Trajectory** (`*_trajectory.pdb`) — a multi-MODEL animation. Model 1 is the
crystal conformation the targets were taken from, model 2 the displaced start,
then one model per CCD pass until closure. Each model carries its anchor RMSD
in a REMARK line.

**Overlay** (`*_overlay.pdb`) — one model, four chains: A the crystal reference,
B the displaced start, C the closed result, T three single atoms at the
permanent anchor targets. Chains A and C should superimpose at the anchor end
and differ along the linker, which is exactly the point: CCD recovers the anchor
positions without recovering the original linker conformation.

| system | trajectory | overlay | closure shown |
|---|---|---|---|
| MZ1 / 5T35 | [mz1_5t35_trajectory.pdb]({{artifact:5955890d-64d8-4d87-af11-7b2e5e20666a}}) | [mz1_5t35_overlay.pdb]({{artifact:adb50696-8744-46a2-80f7-c36befcf8f89}}) | 8.70 → 0.494 Å, 22 passes |
| RN6 / 6BOY | [rn6_6boy_trajectory.pdb]({{artifact:3c508c4b-9639-4478-bf8b-d61e587cac31}}) | [rn6_6boy_overlay.pdb]({{artifact:f4a3d89d-7cba-4bc1-a31f-d17ad900a543}}) | 8.82 → 0.500 Å, 23 passes |
| FX8 / 6HAY | [fx8_6hay_trajectory.pdb]({{artifact:faa1ab6c-9686-410a-aff0-b9fa30dcca35}}) | [fx8_6hay_overlay.pdb]({{artifact:95df54b2-5959-46d4-b8fb-a9499c48e1e8}}) | 4.38 → 0.499 Å, 20 passes |
| RN3 / 6BN7 | [rn3_6bn7_trajectory.pdb]({{artifact:008b75a7-2796-4282-bba6-69152679ea06}}) | [rn3_6bn7_overlay.pdb]({{artifact:a99c1f7f-e22f-4267-a341-b69e6182a617}}) | 5.93 → 0.500 Å, 31 passes |
| TKY / 6W8I | [tky_6w8i_trajectory.pdb]({{artifact:6dc89790-0fa5-440f-8cda-b82a8993fda3}}) | [tky_6w8i_overlay.pdb]({{artifact:c5ff066c-d84d-4f49-adf3-f48bbfea6a3f}}) | 8.91 → 0.423 Å, 4 passes |
| WEP / 7KHH | [wep_7khh_trajectory.pdb]({{artifact:4af5d5c4-b203-4069-8fc0-a3a1aefb1b3f}}) | [wep_7khh_overlay.pdb]({{artifact:258c6bd0-a6e9-4cee-a0b7-3f02b565f258}}) | 8.24 → 0.491 Å, 23 passes |
| synthetic 8-joint | [synthetic_8joint_trajectory.pdb]({{artifact:436b69df-6339-4195-b1fc-dc525bfee455}}) | [synthetic_8joint_overlay.pdb]({{artifact:3ac9fa76-bb19-4d3a-9665-d548e148bfb5}}) | 7.32 → 0.496 Å, 28 passes |

All seven use seed 3 at the hardest setting, 180°/5 Å.

## 9. Reproducing part 2

```
python scripts/curate_spec.py --pdb data/6boy.pdb --chain B \
       --resname RN6 --resseq 502 --out specs/rn6_6boy.json
python scripts/visualize_closure.py --spec specs/rn6_6boy.json --seed 3 --out viz
python scripts/benchmark.py --trials 100 --out results2
```

The six structures were downloaded from RCSB. Ligand selections: 5T35 chain D
`759`/301, 6BOY chain B `RN6`/502, 6HAY chain B `FX8`/301, 6BN7 chain B
`RN3`/502, 6W8I chain D `TKY`/502, 7KHH chain C `WEP`/301. Still no Rosetta, no
OpenMM, no energy function.



---

# Part 3 — the refusal test

The closure benchmark shows that solvable problems get solved. This part tests
the other half, the half layer three actually depends on: that an unbridgeable
arrangement is rejected, and that a bridgeable one is not thrown away.
`scripts/refusal_test.py`, 11,550 trials across the seven specs.

## 10. Three corrections to the test design

The brief asked for four conditions with a pass/fail ground truth. Three of
those ground truths do not survive contact with the geometry, and were changed
rather than reported as if they held.

**A numerically-estimated maximum cannot certify infeasibility.** Multi-start
maximisation of the root-to-anchor distance returns a span that is *attained*,
so it is a lower bound on the true maximum. Calling `f > 1` provably infeasible
against it would count as correct refusals some cases that are merely beyond
what the optimiser found. `ccd_linker.reach_upper_bound` therefore computes a
rigorous upper bound: walking the chain root -> j1 -> ... -> jn -> anchor
centroid, where jk is the distal atom of the k-th rotatable bond, every
consecutive distance is invariant under the torsions (jk is not moved by its own
bond and is carried rigidly by every earlier one), so the triangle inequality
bounds the reach by their sum. Infeasibility is asserted only past that bound.
The attainable span runs 83-88% of it; the gap between them is an indeterminate
band, reported and not scored.

**A floor below the tolerance is not feasibility.** For a small anchor triangle
such as FX8's, scaling by s = 1.2 leaves a Kabsch floor of 0.46 A, under the
0.5 A tolerance. That makes the case *not provably infeasible*; it does not make
it reachable. Scoring such cells as false refusals would punish correct
behaviour. Ground truth is three-valued -- infeasible, feasible, indeterminate
-- and error rates are computed only on the provable classes.

**None of the four conditions is a provable positive.** A target whose centroid
is inside the reach bound can still be unreachable in orientation, so a refusal
there is not evidence of a defect. The only construction that guarantees a
solution exists is generating the target from a conformation the torsions can
actually produce. That is added as a fifth condition, the positive control, and
it is where false refusal is measured.

One assumption the whole design rests on is checked rather than trusted:
`anchors_are_rigid` verifies that no torsion changes the anchor-to-anchor
distances. If it failed, the anchor triangle would not be invariant and every
congruence argument above would collapse. It holds for all seven specs.

## 11. Stall detector

Failures are the common case here, and at the part-1 settings each one burned
the full 10,000-pass cap. `ccd_close` now takes `stall_passes=k`: abort once the
anchor RMSD has improved by less than `stall_tol` over the last k passes. CCD is
monotone, so a run that has stopped improving will not recover. These runs use
**k = 50, stall_tol = 1e-3 A, cap 2,000**; `result.stopped` reports
`converged`, `stalled` or `cap`.

`scripts/validate_stall.py` pairs 560 known-feasible trials -- same spec, same
starting conformation, same targets -- under the part-2 settings and the new
ones. **Zero disagreements**, and identical median pass counts (17 rigid,
27 torsion). The detector changes cost, not outcomes. Of the 6,135 refusals in
this part, 6,060 exited by stall and 75 by cap, at a median of 217 passes
instead of 10,000.

## 12. Two-sided results

| system | provably infeasible trials | false accepts | provably feasible trials | false refusals | false refusal, DOF-starved | span / bound (A) | anchor triangle (A^2) | flip accepted |
|---|---|---|---|---|---|---|---|---|
| MZ1-5T35 | 550 | **0** | 100 | **0** | 22.8% | 29.3 / 33.5 | 30.6 | 100% |
| RN6-6BOY | 450 | **0** | 100 | **0** | 22.8% | 23.0 / 26.0 | 14.8 | 100% |
| FX8-6HAY | 350 | **0** | 100 | **0** | 25.6% | 26.2 / 29.9 | 5.1 | 100% |
| RN3-6BN7 | 450 | **0** | 100 | **0** | 24.4% | 21.1 / 24.0 | 12.2 | 0% |
| TKY-6W8I | 450 | **0** | 100 | **0** | 29.6% | 22.2 / 26.2 | 8.0 | 100% |
| WEP-7KHH | 450 | **0** | 100 | **0** | 32.0% | 23.9 / 27.7 | 17.4 | 100% |
| synthetic-8joint | 250 | **0** | 100 | **0** | 16.8% | 11.8 / 14.3 | 2.5 | 0% |

**False acceptance is zero: 0 of 2,950 provably infeasible trials, in every
system and every condition.** Nothing that cannot be bridged was reported as
bridged.

**False refusal is zero on every full-DOF feasible set: 0 of 700.** The positive
control (targets generated from a random torsion perturbation) and the congruent
s = 1 control both close in 100% of trials.

A sharper check than either rate: on infeasible scaled targets, CCD does not
merely fail, it descends to the geometric floor and stops. Median final RMSD /
Kabsch floor = 1.0000 over 1,950 trials, 99.8% within 1% of the floor, and never
below it -- which would have been impossible and therefore a bug.

![Acceptance against the Kabsch floor of the target triangle]({{artifact:bb81bfbc-ee5a-4d91-9fd6-909ea9cc52a3}})

The scale sweep collapses onto a single step at the tolerance: every cell with a
floor <= 0.5 A is accepted in 100% of trials, every cell above it in 0%. The
convergence test is doing exactly what its definition says.

![Acceptance against target distance as a fraction of the rigorous reach bound]({{artifact:e1cbebce-4b8e-4006-87b3-dca92e0930f4}})

## 13. The reach cliff is not where the brief expected

The prediction was a sigmoid with a cliff at f = 1, the attainable span. The
measured cliff is well below it -- every system refuses 100% of trials at f = 1,
and the last cell with majority acceptance is f = 0.5 (RN6) to f = 0.95 (TKY).

This is not a solver failure. The span is maximised for the anchor *centroid*
alone, and reaching a centroid position is necessary but not sufficient: the
three anchors must also arrive in the right orientation, and the triangle is
translated here with its crystal orientation fixed. Near full extension the
linker has almost no freedom left to orient the warhead, so position becomes
reachable long before position-plus-orientation does. The usable envelope for a
ternary complex search is therefore materially smaller than linker length
suggests -- which is a point in favour of the whole method, since a search that
assumes otherwise will spend its time on arrangements that cannot be realised.

The orientation flip makes the same point from the other side. The flipped
triangle is congruent, so its Kabsch floor is exactly zero -- for three points a
mirror image is always a proper rotation away, since any three points are
coplanar. Yet it is accepted in 100% of trials for five systems and **0% for
RN3/6BN7 and the synthetic chain**. Same position, same shape, unreachable
orientation.

## 14. DOF starvation

| effective torsions | false refusal (target reachable by the retained torsions) | acceptance (generic rigid-displacement target) |
|---|---|---|
| 8 | 1.1% | 89.4% |
| 6 | 21.1% | 48.9% |
| 5 | 40.0% | 26.3% |
| 4 | 44.9% | 10.9% |
| 3 | 17.1% | 2.9% |

The right-hand column is the expected picture: generic acceptance falls
monotonically from 89% at 8 torsions to 2.9% at 3, passing through 49% at 6 --
the six-constraint floor, where three anchor points stop being placeable in
general.

The left-hand column is not monotone, and it is the more interesting result.
With targets that are solvable *by construction* at every DOF level, false
refusal peaks in the middle: 1.1% at 8 torsions, 21% at 6, 40% at 5, 45% at 4,
then back down to 17% at 3. Median initial RMSD is about 14 A at every level, so
this is not a difficulty confound. The interpretation is that a 3-torsion search
space is small enough that coordinate descent finds the basin, an 8-torsion one
is redundant enough to route around local minima, and 4-5 torsions is the worst
of both. For the Monte Carlo this means a short linker is not uniformly harder --
mid-length linkers are where closure will most often discard arrangements it
could have accepted, and where a restart or a randomised bond order would pay.

## 15. Refused closures, viewable

| case | trajectory | overlay | what it shows |
|---|---|---|---|
| MZ1, triangle scaled s = 1.5 | [trajectory]({{artifact:ffce1062-1e53-4c57-bc8a-1143e5c6df6c}}) | [overlay]({{artifact:d6c6b46d-0910-4051-8774-c6de5af13ea4}}) | best RMSD 2.513 A against a floor of 2.513 A -- the solver reaches the geometric limit and stalls |
| MZ1, target at f = 1.4 of span | [trajectory]({{artifact:7b5f433a-2976-4ecd-80d8-8b2f5bd2d7cf}}) | [overlay]({{artifact:71393b4b-c948-410c-9c6a-db81ac585522}}) | best RMSD 13.65 A; the linker extends toward the target and runs out of length |

Chain A is the crystal conformation, chain C the best-effort result, chain T the
unreachable targets; B-factors carry the same role colouring as part 2.

## 16. Reproducing part 3

```
python scripts/refusal_test.py --trials 50 --cap 2000 --stall-passes 50
python scripts/validate_stall.py --trials 40
python scripts/visualize_refusal.py --spec specs/mz1_5t35_auto.json \
       --condition scale --value 1.5
```

No molecule-specific constants were added to `src/ccd_linker.py`: the new
functions (`kabsch_rmsd`, `reach_upper_bound`, `max_reach`, `torsion_chain`,
`anchors_are_rigid`, `fixed_atoms`) take a spec and return geometry, and all
target-placement parameters live on the command line. Still no Rosetta, no
OpenMM, no energy function.


---

# Part 4 — standalone command-line tool

Addresses the four items from the 24 November meeting. The tool is
`protac_ccd.py`; it runs from a terminal with numpy and Biopython and nothing
else, and does not need an agent in the loop.

## 17. User-chosen anchors (the interface asked for)

`make-spec` takes a PDB, a ligand selection and **three atom names given on the
command line**, and writes the JSON control file:

```
python protac_ccd.py make-spec --pdb data/5t35.pdb --chain D \
    --resname 759 --resseq 301 --anchors CAB CL1 NBJ --out specs/my_mz1.json
```

Anchor choice is the user's, as requested; the program does not pick for them.
It does check the choice, because one requirement is not negotiable: the three
anchors must lie in the same rigid fragment. If they do not, a torsion would
change the shape of the anchor triangle, the target would stop being a rigid
body, and every feasibility bound in Part 3 would be invalid. Bad choices are
refused with the list of atoms that would work:

```
error: the three anchor atoms are not mutually rigid -- they lie in
       different rigid fragments, ...
       Pick all three from one fragment, for example from the largest (23 atoms):
         CCL NBH CCG NBK NBJ CCB CAB NCP CCJ SBS CCC CAC CCD CAD CCI ...
```

The rotatable set follows from the anchors: the free single bonds on the path
from the furthest rigid fragment to the anchor fragment, oriented so the anchors
are distal. `--root-atom` overrides which end is held fixed.

## 18. Fully extended start

`ccd_linker.extend_linker` sets every rotatable torsion to 180 degrees, leaving
bond lengths and angles untouched, and `close`/`sample` start there by default
rather than from the deposited conformation. On MZ1 that moves the anchors
26.7 A from their targets and puts the anchor centroid 28.1 A from the root
against a rigorous bound of 33.0 A -- the extended chain sits near its own
reach limit, as it should. It closes from there in 28 passes.

## 19. Does one target admit more than one closed conformation?

It does, and by a wide margin. `sample` randomises every torsion from the
extended start, closes against one fixed target, and clusters the successes by
all-atom RMSD. Conformations are compared **without superposition** -- the
molecule is rooted, so two closures already share a frame and superimposing
them would hide real differences.

| system | trials | closed | distinct at 1 A | pairwise RMSD (min / median / max) | anchor spread |
|---|---|---|---|---|---|
| MZ1 / 5T35, 16 torsions | 60 | 60 (100%) | 54 | 0.72 / 3.02 / 6.40 A | 0.97 A |
| RN6 / 6BOY, 15 torsions | 40 | 40 (100%) | 13 | 0.59 / 1.22 / 2.32 A | 0.21 A |

Every one of those conformations puts the three anchors within the 0.5 A
tolerance of the *same* three target points, while the linkers themselves differ
by up to 6.4 A. So a single accepted protein arrangement does not correspond to
a single linker pose: it corresponds to an ensemble, and the lowest-energy
member of that ensemble is what the next layer should score.

The two ligands differ sharply -- 54 distinct conformations for MZ1's PEG3
linker against 13 for RN6 -- which means the size of that ensemble is a property
of the linker, not a constant of the method. Sampling depth should be set per
molecule rather than fixed.

## 20. Refusal in the tool

Both Part 3 bounds are reported before the search runs, so a refusal is labelled
as certain or merely unsuccessful. Using the second copy of MZ1 in 5T35
(chain H) as a target for the chain D linker:

```
target distance  64.34 A from root, bound 33.01 A (beyond reach: NO closure exists)
result           REFUSED (stalled) after 107 passes, 1712 bond rotations
```

`close` exits 0 on closure and 1 on refusal, so it drops straight into a Monte
Carlo wrapper or a shell loop.

## 21. Packaging

`protac_ccd.py` with five subcommands -- `make-spec`, `info`, `close`,
`sample`, `selftest` -- over `src/ccd_linker.py` and `src/linker_spec.py`.
`selftest` runs six checks on a synthetic chain with no PDB required: the
closed-form angle against a 20,000-point scan, extension exactness, the reach
bound, a successful closure and a correct refusal at the geometric floor. The
test suite is 38 pytest tests. The bond-perception and path code that
`scripts/propose_spec.py` and `scripts/curate_spec.py` had duplicated now lives
in `src/linker_spec.py`, which both import.

"""Tests for ccd_linker: rotation mathematics, spec handling, closure."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ccd_linker as cl

SPEC_DIR = os.path.join(os.path.dirname(__file__), "..", "specs")


def brute_force_angle(moving, targets, origin, axis, n=36000):
    """Reference answer by dense scan, for checking the closed form."""
    grid = np.linspace(-np.pi, np.pi, n, endpoint=False)
    best, best_a = np.inf, None
    for a in grid:
        rot = cl.rotate_subset(np.asarray(moving, float), range(len(moving)),
                               origin, axis, a)
        s = float(np.sum((rot - targets) ** 2))
        if s < best:
            best, best_a = s, a
    return best_a, best


# ---------------------------------------------------------------- primitives

def test_rotation_matrix_is_a_rotation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = cl.rotation_matrix(rng.normal(size=3), rng.uniform(-np.pi, np.pi))
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_rotation_is_right_handed_about_axis():
    R = cl.rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)


def test_rotate_subset_preserves_internal_geometry():
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(8, 3)) * 3
    idx = [3, 4, 5, 6, 7]
    out = cl.rotate_subset(xyz, idx, xyz[2], xyz[2] - xyz[1], 1.1)
    before = np.linalg.norm(xyz[idx][:, None] - xyz[idx][None], axis=-1)
    after = np.linalg.norm(out[idx][:, None] - out[idx][None], axis=-1)
    assert np.allclose(before, after, atol=1e-12)
    assert np.allclose(out[:3], xyz[:3])        # untouched atoms stay put


def test_rotate_subset_leaves_axis_atoms_fixed():
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 1, 0]])
    out = cl.rotate_subset(xyz, [2], xyz[1], xyz[1] - xyz[0], 0.7)
    assert np.allclose(out[1], xyz[1])


# ------------------------------------------------- Canutescu & Dunbrack angle

def test_angle_recovers_a_known_rotation_exactly():
    """One anchor rotated by +phi must be undone by the solver's -phi."""
    rng = np.random.default_rng(2)
    for _ in range(50):
        origin = rng.normal(size=3)
        axis = rng.normal(size=3)
        target = origin + rng.normal(size=3) * 2.0
        phi = rng.uniform(-np.pi, np.pi)
        moving = cl.rotate_subset(target[None, :], [0], origin, axis, phi)
        angle, amp = cl.optimal_rotation_angle(moving, target[None, :], origin, axis)
        assert amp > 0
        closed = cl.rotate_subset(moving, [0], origin, axis, angle)
        assert np.linalg.norm(closed[0] - target) < 1e-9


def test_angle_matches_brute_force_for_three_anchors():
    rng = np.random.default_rng(3)
    for _ in range(5):
        origin = rng.normal(size=3)
        axis = rng.normal(size=3)
        moving = rng.normal(size=(3, 3)) * 3 + origin
        targets = rng.normal(size=(3, 3)) * 3 + origin
        angle, _ = cl.optimal_rotation_angle(moving, targets, origin, axis)
        ref, ref_s = brute_force_angle(moving, targets, origin, axis)
        got = cl.rotate_subset(moving, range(3), origin, axis, angle)
        got_s = float(np.sum((got - targets) ** 2))
        assert got_s <= ref_s + 1e-6            # as good as the dense scan
        assert abs(math.atan2(math.sin(angle - ref), math.cos(angle - ref))) < 1e-3


def test_lever_arm_weighting_is_required():
    """Dropping the R_i weight gives a strictly worse angle on this geometry."""
    origin = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])
    # one anchor far from the axis, one close: the far one must dominate
    moving = np.array([[5.0, 0.0, 0.0], [0.3, 0.0, 1.0]])
    targets = np.array([[0.0, 5.0, 0.0], [-0.3, 0.0, 1.0]])
    angle, _ = cl.optimal_rotation_angle(moving, targets, origin, axis)

    def unweighted(m, f, o, t):
        b = c = 0.0
        for mi, fi in zip(m, f):
            foot = o + np.dot(mi - o, t) * t
            r = mi - foot
            R = np.linalg.norm(r)
            rh = r / R
            sh = np.cross(t, rh)
            p = (fi - foot) - np.dot(fi - foot, t) * t
            p = p / np.linalg.norm(p)
            b += float(np.dot(p, rh))
            c += float(np.dot(p, sh))
        return math.atan2(c, b)

    bad = unweighted(moving, targets, origin, axis / np.linalg.norm(axis))
    s_good = np.sum((cl.rotate_subset(moving, range(2), origin, axis, angle) - targets) ** 2)
    s_bad = np.sum((cl.rotate_subset(moving, range(2), origin, axis, bad) - targets) ** 2)
    assert s_good < s_bad
    assert abs(angle - bad) > 1e-3


def test_anchor_on_the_axis_contributes_nothing():
    origin = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])
    moving = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0]])
    targets = np.array([[0.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
    angle, _ = cl.optimal_rotation_angle(moving, targets, origin, axis)
    assert np.isclose(angle, np.pi / 2, atol=1e-9)


def test_zero_length_axis_raises():
    with pytest.raises(ValueError):
        cl.optimal_rotation_angle(np.zeros((1, 3)), np.ones((1, 3)),
                                  np.zeros(3), np.zeros(3))


# ------------------------------------------------------------- spec handling

def load(name):
    return cl.load_spec(os.path.join(SPEC_DIR, name))


def test_spec_moving_sets_are_distal():
    spec = load("synthetic_3joint.json")
    for bond in spec.rotatable_bonds:
        mov = set(spec.moving_sets[bond].tolist())
        assert bond[0] not in mov and bond[1] not in mov
        assert set(spec.anchors) <= mov          # anchors ride on every torsion


def test_spec_rejects_ring_bonds():
    d = {"coords": [[0, 0, 0], [1.5, 0, 0], [2.2, 1.2, 0], [0.7, 1.2, 0]],
         "bonds": [[0, 1], [1, 2], [2, 3], [3, 0]],
         "rotatable_bonds": [[1, 2]], "anchors": [0, 2, 3]}
    with pytest.raises(ValueError, match="ring"):
        cl.load_spec(d)


def test_spec_rejects_unknown_rotatable_bond():
    d = {"coords": [[0, 0, 0], [1.5, 0, 0], [2.2, 1.2, 0]],
         "bonds": [[0, 1], [1, 2]], "rotatable_bonds": [[0, 2]], "anchors": [0, 1, 2]}
    with pytest.raises(ValueError, match="connectivity"):
        cl.load_spec(d)


def test_spec_accepts_atom_names_as_references():
    d = {"coords": [[0, 0, 0], [1.5, 0, 0], [2.2, 1.2, 0], [3.0, 1.2, 1.0]],
         "atom_names": ["C1", "C2", "C3", "O4"],
         "bonds": [["C1", "C2"], ["C2", "C3"], ["C3", "O4"]],
         "rotatable_bonds": [["C2", "C3"]], "anchors": ["O4", "C3", "C1"]}
    spec = cl.load_spec(d)
    assert spec.anchors == [3, 2, 0]
    assert spec.rotatable_bonds == [(1, 2)]


def test_reachability_report():
    spec = load("synthetic_8joint.json")
    rep = spec.anchor_reachability()
    assert rep["n_effective_bonds"] == 8
    assert rep["all_anchors_distal_to_all_bonds"] is True


# -------------------------------------------------------------------- closure

def test_targets_shape_is_validated():
    spec = load("synthetic_3joint.json")
    with pytest.raises(ValueError):
        cl.ccd_close(spec, spec.coords, np.zeros((2, 3)))


def test_already_closed_returns_zero_iterations():
    spec = load("synthetic_3joint.json")
    res = cl.ccd_close(spec, spec.coords, spec.coords[spec.anchors])
    assert res.converged and res.iterations == 0 and res.rmsd == 0.0


def test_rmsd_never_increases():
    spec = load("synthetic_8joint.json")
    rng = np.random.default_rng(7)
    start, _ = cl.random_rigid_displacement(spec.coords, rng, 30.0, 1.0)
    res = cl.ccd_close(spec, start, spec.coords[spec.anchors],
                       max_iterations=200, record_history=True)
    h = np.array(res.rmsd_history)
    assert np.all(np.diff(h) <= 1e-9)


def test_closure_preserves_bond_lengths():
    spec = load("synthetic_8joint.json")
    rng = np.random.default_rng(11)
    start, _ = cl.random_rigid_displacement(spec.coords, rng, 45.0, 1.5)
    res = cl.ccd_close(spec, start, spec.coords[spec.anchors], max_iterations=500)
    for i, j in spec.bonds:
        b0 = np.linalg.norm(spec.coords[i] - spec.coords[j])
        b1 = np.linalg.norm(res.coords[i] - res.coords[j])
        assert abs(b0 - b1) < 1e-8


def test_closes_a_torsion_space_perturbation():
    """The three-joint chain: the perturbed state is reachable by torsions,
    so a solution exists and CCD should find it.  Three torsions against six
    anchor constraints is an under-determined descent, so the perturbation is
    kept moderate (+/-60 deg); at +/-180 deg CCD falls into local minima about
    half the time (see the benchmark report)."""
    spec = load("synthetic_3joint.json")
    targets = spec.coords[spec.anchors]
    rng = np.random.default_rng(5)
    for _ in range(20):
        start, _ = cl.perturb_torsions(spec, rng, 60.0)
        res = cl.ccd_close(spec, start, targets, max_iterations=2000)
        assert res.converged and res.rmsd <= spec.rmsd_tolerance


def test_tolerance_is_respected():
    spec = load("synthetic_8joint.json")
    rng = np.random.default_rng(13)
    start, _ = cl.random_rigid_displacement(spec.coords, rng, 20.0, 0.5)
    res = cl.ccd_close(spec, start, spec.coords[spec.anchors],
                       rmsd_tolerance=0.05, max_iterations=10000)
    if res.converged:
        assert res.rmsd <= 0.05


def test_iteration_cap_is_honoured():
    spec = load("synthetic_3joint.json")
    rng = np.random.default_rng(17)
    # a 6-DOF rigid displacement cannot be undone by three torsions
    start, _ = cl.random_rigid_displacement(spec.coords, rng, 180.0, 5.0)
    res = cl.ccd_close(spec, start, spec.coords[spec.anchors], max_iterations=50)
    assert not res.converged and res.iterations == 50


# ----------------------------------------------------- feasibility geometry

def test_kabsch_rmsd_is_zero_for_a_rigidly_moved_copy():
    rng = np.random.default_rng(23)
    P = rng.normal(size=(3, 3)) * 4
    R = cl.rotation_matrix(rng.normal(size=3), 1.3)
    Q = (P - P.mean(0)) @ R.T + rng.normal(size=3) * 5
    assert cl.kabsch_rmsd(P, Q) < 1e-9


def test_kabsch_rmsd_matches_the_scaling_floor():
    """A triangle scaled by s cannot be matched; the floor grows with |s-1|."""
    P = np.array([[0.0, 0, 0], [3.0, 0, 0], [0.0, 4.0, 0]])
    f1 = cl.kabsch_rmsd(P, P.mean(0) + (P - P.mean(0)) * 1.0)
    f2 = cl.kabsch_rmsd(P, P.mean(0) + (P - P.mean(0)) * 1.2)
    f3 = cl.kabsch_rmsd(P, P.mean(0) + (P - P.mean(0)) * 1.5)
    assert f1 < 1e-9 and 0 < f2 < f3


def test_kabsch_forbids_reflections():
    """A mirror image needs four non-coplanar points to be distinguishable.

    Any three points are coplanar, so their mirror image is also a proper
    rotation of them -- which is why a congruent three-anchor target always has
    a Kabsch floor of exactly zero, however it is flipped.
    """
    P3 = np.array([[0.0, 0, 0], [3.0, 0, 0], [0.0, 4.0, 1.0]])
    assert cl.kabsch_rmsd(P3, P3 * np.array([1.0, 1.0, -1.0])) < 1e-9
    P4 = np.array([[0.0, 0, 0], [3.0, 0, 0], [0.0, 4.0, 0.0], [0.5, 0.5, 2.0]])
    assert cl.kabsch_rmsd(P4, P4 * np.array([1.0, 1.0, -1.0])) > 0.1


def test_anchors_are_rigid_and_fixed_root():
    spec = load("synthetic_8joint.json")
    assert cl.anchors_are_rigid(spec)
    fixed = set(cl.fixed_atoms(spec).tolist())
    assert fixed and set(spec.anchors).isdisjoint(fixed)


def test_torsion_chain_is_nested_and_ordered():
    spec = load("synthetic_8joint.json")
    chain = cl.torsion_chain(spec)
    assert chain is not None and len(chain) == len(spec.rotatable_bonds)
    sizes = [len(spec.moving_sets[b]) for b in chain]
    assert sizes == sorted(sizes, reverse=True)


def test_reach_bound_is_never_violated():
    """No torsion conformation may put the anchor centroid past the bound."""
    spec = load("synthetic_8joint.json")
    bound, det = cl.reach_upper_bound(spec)
    root = spec.coords[det["root"]]
    rng = np.random.default_rng(31)
    for _ in range(200):
        xyz, _ = cl.perturb_torsions(spec, rng, 180.0)
        d = np.linalg.norm(xyz[spec.anchors].mean(axis=0) - root)
        assert d <= bound + 1e-9


def test_max_reach_is_attainable_and_under_the_bound():
    spec = load("synthetic_8joint.json")
    bound, det = cl.reach_upper_bound(spec)
    rng = np.random.default_rng(37)
    span, xyz = cl.max_reach(spec, rng, n_starts=4)
    root = spec.coords[det["root"]]
    assert np.isclose(np.linalg.norm(xyz[spec.anchors].mean(axis=0) - root), span)
    assert span <= bound + 1e-9


def test_closure_never_beats_the_kabsch_floor():
    """A non-congruent target cannot be matched better than its floor."""
    spec = load("synthetic_8joint.json")
    base = spec.coords[spec.anchors]
    targets = base.mean(0) + (base - base.mean(0)) * 1.6
    floor = cl.kabsch_rmsd(base, targets)
    rng = np.random.default_rng(41)
    for _ in range(5):
        start, _ = cl.perturb_torsions(spec, rng, 180.0)
        res = cl.ccd_close(spec, start, targets, max_iterations=500,
                           stall_passes=50)
        assert not res.converged
        assert res.rmsd >= floor - 1e-6


def test_stall_exit_reports_itself():
    spec = load("synthetic_8joint.json")
    base = spec.coords[spec.anchors]
    targets = base.mean(0) + (base - base.mean(0)) * 2.0
    rng = np.random.default_rng(43)
    start, _ = cl.perturb_torsions(spec, rng, 180.0)
    res = cl.ccd_close(spec, start, targets, max_iterations=5000, stall_passes=25)
    assert res.stopped == "stalled" and res.iterations < 5000


def test_stall_detector_does_not_change_a_feasible_closure():
    spec = load("synthetic_8joint.json")
    rng = np.random.default_rng(47)
    for _ in range(10):
        start, _ = cl.perturb_torsions(spec, rng, 180.0)
        a = cl.ccd_close(spec, start, spec.coords[spec.anchors], max_iterations=10000)
        b = cl.ccd_close(spec, start, spec.coords[spec.anchors], max_iterations=2000,
                         stall_passes=50)
        assert a.converged == b.converged


# ------------------------------------------------ extension and conformers

def test_dihedral_matches_a_known_angle():
    p0 = np.array([1.0, 1.0, 0.0])
    p1 = np.array([0.0, 1.0, 0.0])
    p2 = np.array([0.0, 0.0, 0.0])
    p3 = np.array([1.0, 0.0, 0.0])
    assert abs(cl.dihedral(p0, p1, p2, p3)) < 1e-12          # cis / eclipsed
    p3b = np.array([-1.0, 0.0, 0.0])
    assert abs(abs(cl.dihedral(p0, p1, p2, p3b)) - math.pi) < 1e-12   # trans


def test_extension_sets_every_torsion_to_180():
    spec = load("synthetic_8joint.json")
    ext, before = cl.extend_linker(spec)
    after = cl.torsion_angles(spec, ext)
    assert len(before) == len(spec.rotatable_bonds)
    assert max(abs(abs(a) - 180.0) for a in after) < 1e-8


def test_extension_preserves_internal_geometry():
    spec = load("synthetic_8joint.json")
    ext, _ = cl.extend_linker(spec)
    for i, j in spec.bonds:
        a = np.linalg.norm(spec.coords[i] - spec.coords[j])
        b = np.linalg.norm(ext[i] - ext[j])
        assert abs(a - b) < 1e-9


def test_extension_is_idempotent():
    spec = load("synthetic_8joint.json")
    once, _ = cl.extend_linker(spec)
    twice, _ = cl.extend_linker(spec, once)
    assert np.allclose(once, twice, atol=1e-9)


def test_extension_reaches_near_the_bound():
    """A fully extended linker should sit close to its rigorous reach bound."""
    spec = load("synthetic_8joint.json")
    bound, det = cl.reach_upper_bound(spec)
    ext, _ = cl.extend_linker(spec)
    d = np.linalg.norm(ext[spec.anchors].mean(axis=0) - spec.coords[det["root"]])
    assert 0.7 * bound < d <= bound + 1e-9


def test_conformer_rmsd_is_zero_for_identical_frames():
    spec = load("synthetic_8joint.json")
    assert cl.conformer_rmsd(spec.coords, spec.coords) == 0.0


def test_cluster_conformers_groups_only_close_frames():
    spec = load("synthetic_8joint.json")
    rng = np.random.default_rng(3)
    a = spec.coords
    b = a + 0.01                      # a near-duplicate
    c, _ = cl.perturb_torsions(spec, rng, 180.0)
    reps, labels = cl.cluster_conformers([a, b, c], cutoff=1.0)
    assert labels[0] == labels[1] and labels[2] != labels[0]
    assert len(reps) == 2


# ------------------------------------------------------ layer two: proteins

import protein_bodies as pb


def test_rigid_transform_recovers_a_known_move():
    rng = np.random.default_rng(101)
    P = rng.normal(size=(3, 3)) * 5
    R0 = cl.rotation_matrix(rng.normal(size=3), 0.8)
    t0 = rng.normal(size=3) * 3
    Q = P @ R0.T + t0
    R, t = pb.rigid_transform(P, Q)
    assert np.allclose(P @ R.T + t, Q, atol=1e-9)


def test_rigid_transform_is_a_proper_rotation():
    rng = np.random.default_rng(103)
    P = rng.normal(size=(4, 3))
    R, _t = pb.rigid_transform(P, P * np.array([1.0, 1.0, -1.0]))
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)


def test_closure_moves_the_anchor_block_rigidly():
    """The attached protein rides on the anchor fragment, so that fragment must
    move as a rigid body: the transform fitted to the three anchors has to
    reproduce every other atom of the block."""
    spec = load("synthetic_8joint.json")
    rng = np.random.default_rng(107)
    start, _ = cl.perturb_torsions(spec, rng, 180.0)
    R, t = pb.rigid_transform(spec.coords[spec.anchors], start[spec.anchors])
    block = spec.moving_sets[spec.rotatable_bonds[-1]]
    assert np.allclose(spec.coords[block] @ R.T + t, start[block], atol=1e-8)


def test_min_interbody_distance_matches_brute_force():
    rng = np.random.default_rng(109)
    a = rng.normal(size=(200, 3)) * 10
    b = rng.normal(size=(150, 3)) * 10 + np.array([5.0, 0.0, 0.0])
    brute = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)))
    assert abs(pb.min_interbody_distance(a, b) - brute) < 1e-9

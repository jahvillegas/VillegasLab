"""The same energy function as ``energy.py``, built on OpenMM.

Dr. Villegas suggested OpenMM for the scoring layer, on the grounds that Rosetta
and GROMACS reload a structure for every evaluation while OpenMM already fits a
Python workflow.  The reloading concern is right, and OpenMM does avoid it: a
``Context`` is created once and fed new coordinates through ``setPositions``.

The question was whether OpenMM can express *this* energy, which is not a
standard force field but the specific function of the paper.  It can, through
one ``CustomNonbondedForce``:

  * The epsilon = r dielectric is not a built-in option, but the Coulomb term
    can be written out longhand in the energy expression.
  * The 1000 kcal/mol per pair cap has no equivalent in any standard force, but
    ``min`` and ``max`` are available in the expression parser, so the cap goes
    inside the pair energy itself.
  * Protein intramolecular terms, which the paper discards, would otherwise need
    an exclusion for every pair inside each protein, millions of them.
    ``addInteractionGroup`` does it properly instead: three groups for the three
    intermolecular pairings, and the intramolecular pairs are simply never
    enumerated.

So both engines are honest implementations of the same function, and comparing
them tests the implementation rather than the choice of library.  ``compare.py``
runs them against each other.

**Units.** OpenMM works in nanometres and kJ/mol.  The paper's dielectric is
dimensioned, in the sense that "epsilon = r" means the dielectric constant takes
the numerical value of the distance measured in Angstrom, so the conversion of
the Coulomb prefactor carries a factor of 100 as well as 4.184.  Everything is
converted on the way in and the energy is converted back to kcal/mol on the way
out, so this module's inputs and outputs match ``energy.py`` exactly.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from energy import (COULOMB, DEFAULT_CUTOFF, DEFAULT_LIGAND_CAP,
                    DEFAULT_PAIR_CAP, Body, EnergyTerms, LigandBody,
                    PaperEnergy)

_KCAL_PER_KJ = 1.0 / 4.184
_KJ_PER_KCAL = 4.184
_NM_PER_A = 0.1

# Coulomb prefactor for E = C q1 q2 / r^2 with r in nm and E in kJ/mol, given
# that the paper's dielectric equals the distance in Angstrom:
#   E[kcal] = 332.0716 q1 q2 / r_A^2,  r_A = 10 r_nm
#   E[kJ]   = 4.184 * 332.0716 q1 q2 / (100 r_nm^2)
_COULOMB_KJ_NM = COULOMB * _KJ_PER_KCAL / 100.0


class OpenMMEnergy:
    """The paper's energy through OpenMM, with one Context reused throughout.

    The System is built once at construction.  Each evaluation only writes new
    coordinates into the existing Context, so no topology is rebuilt and no
    parameter is re-read, which is the property that made OpenMM worth trying.
    """

    def __init__(self, fixed: Body, mobile: Body, ligand: LigandBody,
                 cutoff: float = DEFAULT_CUTOFF,
                 pair_cap: float = DEFAULT_PAIR_CAP,
                 ligand_cap: float = DEFAULT_LIGAND_CAP,
                 exclude_12_13: bool = True,
                 r_floor: float = 0.1,
                 platform: Optional[str] = "Reference") -> None:
        import openmm
        import openmm.unit as unit

        self.fixed, self.mobile, self.ligand = fixed, mobile, ligand
        self.cutoff = float(cutoff)
        self.pair_cap = float(pair_cap)
        self.ligand_cap = float(ligand_cap)
        self.r_floor = float(r_floor)
        self._openmm = openmm
        self._unit = unit

        nF, nM, nL = len(fixed), len(mobile), len(ligand)
        self._slices = (slice(0, nF), slice(nF, nF + nM),
                        slice(nF + nM, nF + nM + nL))
        n = nF + nM + nL

        q = np.concatenate([fixed.charge, mobile.charge, ligand.charge])
        eps = np.concatenate([fixed.eps, mobile.eps, ligand.eps]) * _KJ_PER_KCAL
        rmin2 = np.concatenate([fixed.rmin2, mobile.rmin2, ligand.rmin2]) * _NM_PER_A

        system = openmm.System()
        for _ in range(n):
            system.addParticle(1.0)

        idxF = list(range(nF))
        idxM = list(range(nF, nF + nM))
        idxL = list(range(nF + nM, n))

        # Exclusions are worked out first and then applied to *both* forces.
        # The CPU platform refuses a System whose CustomNonbondedForces carry
        # different exclusion lists ("All Forces must have identical
        # exclusions"), and without the CPU platform only Reference is left,
        # which is two orders of magnitude slower.  Adding the PROTAC's 1-2 and
        # 1-3 exclusions to the intermolecular force changes no energy, because
        # its interaction groups never pair a ligand atom with another ligand
        # atom, so those pairs are not enumerated there in the first place.
        if exclude_12_13:
            helper = PaperEnergy(fixed, mobile, ligand, cutoff=cutoff,
                                 pair_cap=pair_cap, ligand_cap=ligand_cap,
                                 exclude_12_13=True)
            self._excluded = helper._excluded
        else:
            self._excluded = set()
        exclusions = [(idxL[a], idxL[b]) for a, b in sorted(self._excluded)]

        # ---- the three intermolecular pairings, one force -----------------
        self._inter = self._make_pair_force(
            name="inter", q=q, eps=eps, rmin2=rmin2, system=system,
            exclusions=exclusions)
        self._inter.addInteractionGroup(idxF, idxM)
        self._inter.addInteractionGroup(idxF, idxL)
        self._inter.addInteractionGroup(idxM, idxL)
        self._inter.setForceGroup(0)

        # ---- the PROTAC's own nonbonded energy, a separate group ----------
        self._intra = self._make_pair_force(
            name="intra", q=q, eps=eps, rmin2=rmin2, system=system,
            exclusions=exclusions)
        self._intra.addInteractionGroup(idxL, idxL)
        self._intra.setForceGroup(1)

        # ---- the PROTAC dihedrals ----------------------------------------
        torsion = openmm.PeriodicTorsionForce()
        for a, b, c, d, k, mult, delta in ligand.dihedral_terms:
            torsion.addTorsion(idxL[a], idxL[b], idxL[c], idxL[d],
                               int(mult), float(np.radians(delta)) * unit.radian,
                               float(k) * _KJ_PER_KCAL * unit.kilojoule_per_mole)
        torsion.setForceGroup(2)
        system.addForce(torsion)
        self._torsion = torsion

        self._system = system
        integrator = openmm.VerletIntegrator(0.001)
        plat = openmm.Platform.getPlatformByName(platform) if platform else None
        self._context = (openmm.Context(system, integrator, plat) if plat
                         else openmm.Context(system, integrator))
        self._integrator = integrator
        self._positions = np.zeros((n, 3))
        self.n_atoms = n

    # -- construction helpers ----------------------------------------------

    def _make_pair_force(self, name: str, q: np.ndarray, eps: np.ndarray,
                         rmin2: np.ndarray, system,
                         exclusions: Sequence[Tuple[int, int]] = ()):
        """One CustomNonbondedForce carrying the paper's capped pair energy."""
        openmm = self._openmm
        unit = self._unit
        cap_kj = self.pair_cap * _KJ_PER_KCAL
        floor_nm = self.r_floor * _NM_PER_A
        expression = (
            # clamp each term into [-cap, +cap], as energy.py does
            f"max(-{cap_kj}, min({cap_kj}, lj))"
            f" + max(-{cap_kj}, min({cap_kj}, coul));"
            "lj = epsij*(x6*x6 - 2*x6);"
            "x6 = (rmin/rr)^6;"
            f"coul = {_COULOMB_KJ_NM}*q1*q2/(rr*rr);"
            "epsij = sqrt(eps1*eps2);"
            # OpenMM appends 1 and 2 straight onto a per-particle parameter
            # name, so the parameter is called rhalf to keep rhalf1 and rhalf2
            # readable; naming it rmin2 would give rmin21 and rmin22.
            "rmin = rhalf1 + rhalf2;"
            f"rr = max(r, {floor_nm});"
        )
        force = openmm.CustomNonbondedForce(expression)
        force.addPerParticleParameter("q")
        force.addPerParticleParameter("eps")
        force.addPerParticleParameter("rhalf")
        for k in range(len(q)):
            force.addParticle([float(q[k]), float(eps[k]), float(rmin2[k])])
        for a, b in exclusions:
            force.addExclusion(int(a), int(b))
        force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffNonPeriodic)
        force.setCutoffDistance(self.cutoff * _NM_PER_A * unit.nanometer)
        force.setUseSwitchingFunction(False)
        force.setUseLongRangeCorrection(False)
        system.addForce(force)
        return force

    # -- evaluation ---------------------------------------------------------

    def _set_positions(self, mobile_coords: np.ndarray,
                       ligand_coords: np.ndarray) -> None:
        sF, sM, sL = self._slices
        self._positions[sF] = self.fixed.coords
        self._positions[sM] = mobile_coords
        # the ligand may arrive heavy-atom only, as the rest of the pipeline
        # produces it, so hydrogens and lone pairs are rebuilt the same way the
        # numpy engine rebuilds them
        self._positions[sL] = self.ligand.to_all_atom(
            np.asarray(ligand_coords, float))
        self._context.setPositions(self._positions * _NM_PER_A)

    def _group_energy(self, groups: int) -> float:
        state = self._context.getState(getEnergy=True, groups=groups)
        return state.getPotentialEnergy().value_in_unit(
            self._unit.kilojoule_per_mole) * _KCAL_PER_KJ

    def terms(self, ligand_coords: np.ndarray,
              R: Optional[np.ndarray] = None, t: Optional[np.ndarray] = None,
              mobile_coords: Optional[np.ndarray] = None) -> dict:
        """Every quantity OpenMM can separate, in kcal/mol.

        OpenMM reports an energy per force group, not per term, so the van der
        Waals and electrostatic parts of one group cannot be split apart here
        the way ``energy.py`` splits them.  The intermolecular total, the PROTAC
        conformational energy and the grand total are directly comparable, and
        those are what the comparison checks.
        """
        mob = (PaperEnergy._place(self.mobile.coords, R, t)
               if mobile_coords is None else np.asarray(mobile_coords, float))
        self._set_positions(mob, np.asarray(ligand_coords, float))
        inter = self._group_energy(1 << 0)
        intra_nb = self._group_energy(1 << 1)
        dih = self._group_energy(1 << 2)
        raw = intra_nb + dih
        return {"intermolecular": inter, "ligand_nonbonded": intra_nb,
                "dihedral": dih, "ligand_conformational_raw": raw,
                "ligand_conformational": min(raw, self.ligand_cap),
                "total": inter + min(raw, self.ligand_cap)}

    def intermolecular(self, ligand_coords: np.ndarray,
                       R: Optional[np.ndarray] = None,
                       t: Optional[np.ndarray] = None,
                       mobile_coords: Optional[np.ndarray] = None) -> float:
        """The three intermolecular pairings, summed, in kcal/mol."""
        mob = (PaperEnergy._place(self.mobile.coords, R, t)
               if mobile_coords is None else np.asarray(mobile_coords, float))
        self._set_positions(mob, np.asarray(ligand_coords, float))
        return self._group_energy(1 << 0)

    def ligand_conformational(self, ligand_coords: np.ndarray,
                              mobile_coords: Optional[np.ndarray] = None
                              ) -> Tuple[float, float]:
        """The PROTAC's nonbonded and dihedral energy, uncapped then capped."""
        mob = self.mobile.coords if mobile_coords is None else mobile_coords
        self._set_positions(np.asarray(mob, float),
                            np.asarray(ligand_coords, float))
        raw = self._group_energy(1 << 1) + self._group_energy(1 << 2)
        return raw, min(raw, self.ligand_cap)

    def total(self, ligand_coords: np.ndarray,
              R: Optional[np.ndarray] = None, t: Optional[np.ndarray] = None,
              mobile_coords: Optional[np.ndarray] = None) -> float:
        """Intermolecular plus the capped PROTAC conformational energy."""
        mob = (PaperEnergy._place(self.mobile.coords, R, t)
               if mobile_coords is None else np.asarray(mobile_coords, float))
        self._set_positions(mob, np.asarray(ligand_coords, float))
        inter = self._group_energy(1 << 0)
        raw = self._group_energy(1 << 1) + self._group_energy(1 << 2)
        return inter + min(raw, self.ligand_cap)

    def describe(self) -> str:
        return "\n".join([
            "energy: Villegas et al. 2023 section 2.3, through OpenMM",
            f"  {self.n_atoms} particles in one System, one Context reused",
            f"  fixed  {self.fixed.name}: {len(self.fixed)} atoms",
            f"  mobile {self.mobile.name}: {len(self.mobile)} atoms",
            f"  ligand {self.ligand.name}: {len(self.ligand)} atoms",
            "  CustomNonbondedForce with three interaction groups carries the "
            "intermolecular terms; the protein internal pairs are never "
            "enumerated rather than excluded one by one",
            f"  per pair cap {self.pair_cap:g} kcal/mol written into the energy "
            "expression with min and max",
            f"  cutoff {self.cutoff:g} A, no switching function",
            f"  {len(self._excluded)} PROTAC 1-2 and 1-3 exclusions",
            f"  {len(self.ligand.dihedral_terms)} dihedral terms",
        ])

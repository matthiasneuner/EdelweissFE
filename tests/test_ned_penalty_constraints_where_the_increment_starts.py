#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _         _____ _____
# | ____|__| | ___| |_      _____(_)___ ___|  ___| ____|
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __| |_  |  _|
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \  _| | |___
# |_____\__,_|\___|_| \_/\_/ \___|_|___/___/_|   |_____|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#  2017 - today
#
#  Matthias Neuner matthias.neuner@uibk.ac.at
#
#  This file is part of EdelweissFE.
#
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissFE.
#  ---------------------------------------------------------------------
"""``NED`` estimates the penalty constraints where the next increment starts: after the contact search and after the
refinement, when they are due, so that the increment is chosen with the constraints as they act in it (theory page "The
critical time step of an explicit analysis", "Points that could close").

Before every increment, the critical time step of the parts with the penalty constraints is estimated anew
(:meth:`~edelweissfe.solvers.nonlinearexplicitdynamic.NED.prepareIncrement`). The tests take, in every increment, the
estimate the constraints have as they act in it -- on its connectivity and its mesh, at the state it starts from -- and
pin that the increment is within it:

* a point paired anew by the periodic contact search, already in the master, is in the critical time step of the first
  increment it acts in, not one increment later;
* after a refinement in the middle of a step, the penalty constraints are estimated with the smaller masses of the
  refined mesh before the first increment on it.
"""

from typing import NamedTuple

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.numerics.doflocations import DofLocations
from edelweissfe.solvers.base.criticaltimestep import (
    CriticalTimeStepWithThePenaltyConstraints,
)
from edelweissfe.solvers.nonlinearexplicitdynamic import NED
from edelweissfe.utils.inputfileparser import parseInputFile

#: A block that starts 0.035 deep in a block held at its bottom, beyond the search distance of their penalty contact,
#: and is pulled out of it: a search, every 20th increment, pairs its nodes while they are still in the master.
_SEARCH_DECK = """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
1.8e4, 0.3, 1.0

*job, name=nedPenaltyAfterTheSearch, domain=3d

*solver, solver=NED, name=theSolver
output-frequency=100000
contact-update-frequency=20

*modelGenerator, generator=boxGen, name=lower
nX=2
nY=2
nZ=1
lX=2
lY=2
lZ=1
elProvider=edelweiss
elType=C3D8

*modelGenerator, generator=boxGen, name=upper
nX=2
nY=2
nZ=2
x0=0.3
y0=0.3
z0=0.965
lX=0.6
lY=0.6
lZ=1
elProvider=edelweiss
elType=C3D8

*modelGenerator, generator=surfaceElementGenerator, name=slaveFacets
surface=upper_back
name=slaveSurf

*modelGenerator, generator=surfaceElementGenerator, name=masterFacets
surface=lower_front
name=masterSurf

*section, name=section1, material=linearelastic, type=solid
lower_all
upper_all

*constraint, name=contact, type=nodeToDeformableSurfacePenalty
slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets
penalty=5e5, type=linear, searchDistance=0.02, sliding=small

*step, type=adaptiveForExplicitSimulations, solver=theSolver
maxInc=1, minInc=1e-12, maxNumInc=100000, maxIter=25, stepLength=0.15
>>dirichlet, name=fixLower, nSet=lower_back, field=displacement, 1=0.0, 2=0.0, 3=0.0
>>dirichlet, name=pullUp, nSet=upper_front, field=displacement, 1=0.0, 2=0.0, 3=0.045
"""

#: A bar held at its left end and by stiff springs along x at its right end, refined once, live: the springs set the
#: critical time step, and the refinement lowers the masses they act on.
_REFINEMENT_DECK = """
*material, name=LinearElastic, id=linearelastic
2.0e4, 0.2, 1.0

*section, name=section1, material=linearelastic, type=solid
gen_all

*job, name=nedPenaltyAfterTheRefinement, domain=3d

*solver, solver=NED, name=theSolver
output-frequency=20
topology-check-frequency=20

*modelGenerator, generator=boxGen, name=gen
nX=2
nY=1
nZ=1
lX=20
lY=10
lZ=10
elType=C3D20R

*modelModifier, type=hAdaptivity, name=amrLive
>>marker, type=elementSet, elSet=gen_all, initialOnly=False
refineElSet=gen_all
maxLevel=1

*constraint, name=springs, type=directionalSpringPenalty
field=displacement, component=0, penalty=1e7, nSet=gen_right

*step, type=adaptiveForExplicitSimulations, solver=theSolver
maxInc=1, minInc=1e-14, maxNumInc=100000, maxIter=25, stepLength=0.1
>>dirichlet, name=holdLeft, nSet=gen_left, field=displacement, 1=0.0, 2=0.0, 3=0.0
"""


class Increment(NamedTuple):
    """What an increment that moves is taken with."""

    #: Its time increment.
    timeIncrement: float
    #: The locations of the discrete system, new after a search that paired other points.
    locations: DofLocations
    #: The number of degrees of freedom, larger after a refinement.
    nDof: int
    #: The critical time step of the parts with the penalty constraints, as ``NED`` holds it.
    held: float
    #: The same, estimated anew from the constraints as they act in the increment: on its connectivity and its mesh, at
    #: the state it starts from (the solution of the last increment, with no increment), as ``NED`` estimates them
    #: before an increment.
    asTheyAct: float
    #: The courant number of the solver.
    courantNumber: float


def _run(tmp_path, monkeypatch, deck: str) -> list[Increment]:
    """Run a deck and take every increment that moves (:class:`Increment`)."""

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    increments = []
    solveIncrement = NED.solveIncrement

    def recordingSolveIncrement(self, U_n, dU, V, netForce, internalForce, Minv, stepActions, model, timeStep, *args):
        if timeStep.timeIncrement > 0.0:
            asTheyAct = CriticalTimeStepWithThePenaltyConstraints()
            asTheyAct.estimate(
                self.system,
                self._rowSumsOfThePenaltyConstraints(U_n, self.system.locations.constructDofVector(), None, None),
                self._criticalTimeStepOfTheElements,
                self._criticalTimeStepOfTheEntities,
                self.mpcTransformation,
                self._inertiaOfTheElements,
            )
            increments.append(
                Increment(
                    timeStep.timeIncrement,
                    self.system.locations,
                    self.system.numbering.nDof,
                    self._criticalTimeStepWithThePenaltyConstraints.value,
                    asTheyAct.value,
                    self.options["courant-number"],
                )
            )
        return solveIncrement(self, U_n, dU, V, netForce, internalForce, Minv, stepActions, model, timeStep, *args)

    monkeypatch.setattr(NED, "solveIncrement", recordingSolveIncrement)
    path = tmp_path / "deck.inp"
    path.write_text(deck)
    finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    return increments


def _assertEveryIncrementIsWithinTheConstraintsAsTheyAct(increments: list[Increment]):
    for number, increment in enumerate(increments):
        message = "increment {:}".format(number)
        assert increment.held == increment.asTheyAct, message + ": the constraints were not estimated as they act in it"
        largestTimeIncrement = increment.courantNumber * increment.asTheyAct
        assert increment.timeIncrement <= largestTimeIncrement * (1.0 + 1e-14), message


def test_a_point_paired_anew_by_the_search_is_in_the_critical_time_step_of_the_first_increment_it_acts_in(
    tmp_path, monkeypatch
):
    increments = _run(tmp_path, monkeypatch, _SEARCH_DECK)

    _assertEveryIncrementIsWithinTheConstraintsAsTheyAct(increments)
    # The test proves something only if a search paired points that were already in the master: the critical time step
    # of the constraints as they act drops in the first increment on the new connectivity, and that increment is the
    # shorter one.
    asTheyAct = np.array([increment.asTheyAct for increment in increments])
    drops = np.flatnonzero(asTheyAct[1:] < 0.9 * asTheyAct[:-1]) + 1
    assert drops.size, "no search paired a point that was already in the master"
    before, first = increments[drops[0] - 1], increments[drops[0]]
    assert first.locations is not before.locations, "the first drop is not at the first increment after a search"
    assert first.timeIncrement == pytest.approx(first.courantNumber * first.asTheyAct, rel=1e-14)
    assert first.timeIncrement < 0.9 * before.timeIncrement


def test_after_a_refinement_the_penalty_constraints_are_estimated_with_the_masses_of_the_refined_mesh(
    tmp_path, monkeypatch
):
    increments = _run(tmp_path, monkeypatch, _REFINEMENT_DECK)

    _assertEveryIncrementIsWithinTheConstraintsAsTheyAct(increments)
    nDof = np.array([increment.nDof for increment in increments])
    (refined,) = np.flatnonzero(nDof[1:] > nDof[:-1]) + 1
    before, first = increments[refined - 1], increments[refined]
    # The springs set the critical time step on both meshes, and the refined one, with its smaller masses, a shorter
    # one.
    assert first.asTheyAct < 0.9 * before.asTheyAct
    assert first.timeIncrement == pytest.approx(first.courantNumber * first.asTheyAct, rel=1e-14)

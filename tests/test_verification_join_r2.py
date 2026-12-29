'''
Panels under pressure and panels with sniped stiffeners: second review round of the joined branch (2026-12-29).

Expected values come from nonlinear finite element models, statics or
invariance, not from the output of the solver under test.  MPa, mm, compression positive.
'''
import math
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from test_verification_hinge import one_side
from test_verification_join_r1 import ANGLE_3115
from test_verification_sa import s3, scale_loads, solve
from test_verification_snipe import TEE_673, plate_model, sniped, usage

TEE_400 = (3000, 700, 12, ('T-bar', 400, 12, 120, 20), 355)


# --- 1: a check does not switch off where a load is exactly zero ----------------------------------------------------

@pytest.mark.parametrize('name, loads', [
    ('axial_stress', dict(tau=193)), ('transverse_stress_1', dict(tau=193)), ('axial_stress', dict(tau=150, p=0.05)),
    ('axial_stress', dict(sy=-100, tau=100)),
])
def test_yield_of_the_buckled_plate_counts_without_axial_compression(name, loads):
    """The check of the sections was left out where the plate carries no more than the mean axial stress: 0.974 for 1.039."""
    panel = sniped(TEE_400, **loads)
    names = ('transverse_stress_1', 'transverse_stress_2') if name == 'transverse_stress_1' else (name,)
    found = [usage(replace(panel, **dict.fromkeys(names, value)), sniped_stress_convention='mechanical')
             for value in (-1e-3, -1e-7, 0.0, 1e-7, 1e-3)]
    assert max(found) <= 1.0001 * min(found)


@pytest.mark.parametrize('sx', [-60, -10, -1])
def test_plate_in_axial_tension_with_pressure_has_a_value(sx):
    """The stress of the plate changes its sign on the way: the search ended without a value."""
    panel = sniped(TEE_400, sx=sx, tau=150, p=0.05)
    assert usage(panel, sniped_stress_convention='mechanical') > 0.0


@pytest.mark.parametrize('end', ['Sniped', 'Cont'])
@pytest.mark.parametrize('left_out', ['sx', 'sy', 'tau', 'p'])
def test_no_load_that_is_exactly_zero_makes_a_step(end, left_out):
    loads = {**dict(sx=20, sy=-40, tau=130, p=0.08), left_out: 0.0}
    panel, almost = (replace(sniped(TEE_400, **{**loads, left_out: value}), stiffener_boundary=end)
                     for value in (0.0, 1e-9 if left_out == 'p' else 1e-7))
    for convention in ('mechanical', 'puls'):
        first, second = (solve(item, sniped_stress_convention=convention) for item in (panel, almost))
        assert first.valid and second.valid
        assert first.ultimate_usage_factor == pytest.approx(second.ultimate_usage_factor, rel=1e-4)
        assert first.elastic_buckling_usage_factor == pytest.approx(second.elastic_buckling_usage_factor, rel=1e-4)

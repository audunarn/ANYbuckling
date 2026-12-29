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


# --- 2: twist and bending of the buckles share the load --------------------------------------------------------------

@pytest.mark.parametrize('shape, loads, scale, expected', [
    ((2000, 750, 15, ('Flatbar', 435.5, 27, 0, 0), 355), dict(sx=100, sy=14, tau=33), 1.45, 0.923),
    ((2400, 600, 8, ('T-bar', 262.5, 7.5, 74.5, 9.5), 390), dict(sx=100, sy=10, tau=20), 1.44, 0.851),
    ((3100, 750, 10, ('T-bar', 450, 12, 120, 25), 390), dict(sx=100, sy=-20, tau=80), 1.0, 0.792),
])
def test_twist_at_the_corners_of_the_buckles_does_not_fail_a_panel_that_holds(shape, loads, scale, expected):
    """Load maxima of shell models.  With the twist of the elastic deflection 1.069, 1.042 and 1.076."""
    value = usage(scale_loads(sniped(shape, **loads), scale), sniped_stress_convention='mechanical')
    assert 0.95 * expected <= value <= 1.0


@pytest.mark.parametrize('shape, loads, scale, expected', [
    (ANGLE_3115, dict(sx=190, sy=80, tau=70), 1.0, 1.134),
    (TEE_673, dict(sx=60, sy=50, tau=-50), 1.0, 0.439),
    ((1000, 650, 16.5, ('Angle', 339, 8.5, 99.5, 16.5), 355), dict(sx=100), 1.0, 0.459),
])
def test_panels_that_need_the_bending_of_the_buckles_stay_safe(shape, loads, scale, expected):
    value = usage(scale_loads(sniped(shape, **loads), scale), sniped_stress_convention='mechanical')
    assert 0.95 * expected <= value <= 1.05 * expected


@pytest.mark.parametrize('share', [0.0, 0.3, 0.6, 1.0])
def test_every_share_of_twist_and_bending_carries_the_same_load(share):
    """``M_x,xx + 2 M_xy,xy + M_y,yy`` of the moments by finite differences is the load of the elastic plate."""
    k, m, h = 2 * math.pi / 2400, 3 * math.pi / 600, 0.5

    def moments(x, y):
        wave, corner = math.sin(k * x) * math.sin(m * y), math.cos(k * x) * math.cos(m * y)
        return (k ** 2 + share * m ** 2) * wave, (m ** 2 + share * k ** 2) * wave, -(1 - share) * k * m * corner

    x, y = 370.0, 130.0
    second_x = (moments(x + h, y)[0] - 2 * moments(x, y)[0] + moments(x - h, y)[0]) / h ** 2
    second_y = (moments(x, y + h)[1] - 2 * moments(x, y)[1] + moments(x, y - h)[1]) / h ** 2
    mixed = (moments(x + h, y + h)[2] - moments(x + h, y - h)[2] - moments(x - h, y + h)[2] + moments(x - h, y - h)[2]) / (4 * h ** 2)
    load = (k ** 2 + m ** 2) ** 2 * math.sin(k * x) * math.sin(m * y)
    assert -(second_x + 2 * mixed + second_y) == pytest.approx(load, rel=1e-4)
    # hinged edges carry no moment
    assert moments(0.0, y)[0] == moments(x, 0.0)[1] == 0.0


# --- 4: moments that move and the transverse stress of the plate at that place ----------------------------------------

def strip_moment(along, across, shear, fy, t):
    """Plastic moment per length with the mean stress ``across``: uniform stress along the strip's edge, two blocks across."""
    root = math.sqrt(fy ** 2 - 3 * shear ** 2 - 0.75 * along ** 2)
    higher, lower = 0.5 * along + root, 0.5 * along - root
    part = (across - lower) / (higher - lower)
    assert 0 <= part <= 1
    # two blocks of the lengths part * t and (1 - part) * t with the lever t / 2
    return part * (1 - part) * t ** 2 / 2 * (higher - lower)


@pytest.mark.parametrize('sy, sy2', [(100, 0), (0, 100), (120, -20), (80, 40)])
def test_every_strip_carries_the_pressure_where_moments_move(sy, sy2):
    """Row 1240 with an uneven transverse stress: the mean of the half span is lower than the stress near the frame."""
    panel = s3(3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82), fy=265, sx=-30, sy=sy, sy2=sy2, tau=-100, p=0.38)
    result = one_side(panel, 'plate')
    assert result.valid and result.diagnostics['final_yield_utilization']['plastic_moments']
    whole = S.build_section_properties(panel)
    share = S._transverse_strain_shares(panel, whole)[1]
    k = S._plate_factor_under_pressure(panel, shared=False)
    used = []
    for x in np.linspace(0, 3900, 241):
        across = k * (sy + (sy2 - sy) * x / 3900)
        loaded = min(x, 3900 - x, 325)
        used.append(0.38 * loaded ** 2 / 2 / (2 * strip_moment(-30 * k + share * across, across, -100 * k, 265, 16)))
    assert max(used) == pytest.approx(1.0, abs=0.01)
    assert result.ultimate_usage_factor >= (1 - 1e-6) / k


def test_even_transverse_stress_has_one_strip():
    panel = s3(3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82), fy=265, sx=-30, sy=49.7, tau=-100, p=0.38)
    even = S._plate_factor_under_pressure(panel, shared=False)
    almost = S._plate_factor_under_pressure(replace(panel, transverse_stress_2=49.7 + 1e-9), shared=False)
    assert even == pytest.approx(almost, rel=1e-9)

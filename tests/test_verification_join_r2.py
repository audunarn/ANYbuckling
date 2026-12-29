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
from test_verification_sa import s3, scale_loads, solve, u3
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
    values = [usage(item, sniped_stress_convention='mechanical') for item in (panel, replace(panel, axial_stress=0.0))]
    # the von Mises stress of the plate with 60 MPa tension besides 150 MPa shear is 2.6 % higher
    assert 0.9 <= values[0] / values[1] <= 1.1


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
    # the twist of the moments that are left may bring the usage factor a little below the limit of the strip
    assert result.ultimate_usage_factor >= 0.999 / k


def test_even_transverse_stress_has_one_strip():
    panel = s3(3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82), fy=265, sx=-30, sy=49.7, tau=-100, p=0.38)
    even = S._plate_factor_under_pressure(panel, shared=False)
    almost = S._plate_factor_under_pressure(replace(panel, transverse_stress_2=49.7 + 1e-9), shared=False)
    assert even == pytest.approx(almost, rel=1e-9)


# --- 6, 8: what is missing, infinite, negative or not a number never removes a check -----------------------------------

BAD = [math.nan, math.inf, -math.inf, -1.0, None]
TEE_300 = (2000, 800, 12, ('T-bar', 300, 12, 100, 16), 355)


@pytest.mark.parametrize('convention', ['puls', 'mechanical'])
@pytest.mark.parametrize('kind, load', [('yield', math.nan), ('yield', math.inf), ('stability', math.nan), ('range', 100.0), ('other', 1.0)])
def test_plate_of_a_sniped_panel_without_a_failure_load(monkeypatch, convention, kind, load):
    """The panel passed with 0.850 for 1.029."""
    panel = sniped(TEE_300, sx=160)
    follow, hits = S._follow_load_path, []

    def broken(path, amplitudes, *rest):
        result = follow(path, amplitudes, *rest)
        if all(mode.family == 'local' for mode in path.runtime.modes):
            hits.append(result.kind)
            return replace(result, kind=kind, load=load)
        return result

    monkeypatch.setattr(S, '_follow_load_path', broken)
    result = solve(panel, sniped_stress_convention=convention)
    assert hits and not result.valid


def test_plate_path_that_ends_before_the_load_that_is_asked_for(monkeypatch):
    """"passed" up to the end of the load range says nothing about a higher load."""
    panel = sniped(TEE_300, sx=160)
    reference = S._path_reference

    def short(panel, elastic, config):
        return {**reference(panel, elastic, config), 'load_range': 0.3}

    model, runtime = plate_model(panel)
    assert model.capacity(1.0, 1.0) < 1.0
    monkeypatch.setattr(S, '_path_reference', short)
    model, runtime = plate_model(panel)
    assert model.capacity(1.0, 1.0) is None


@pytest.mark.parametrize('bad', BAD)
def test_capacity_of_the_sniped_plate_that_is_none(monkeypatch, bad):
    monkeypatch.setattr(S, '_sniped_plate_capacity', lambda *args: bad)
    assert not solve(sniped(TEE_300, sx=160)).valid


@pytest.mark.parametrize('bad', [value for value in BAD if value is not None])
def test_plate_under_pressure_without_a_limit(monkeypatch, bad):
    """Row 1240 times 1.3: passed with 0.966 for 1.139."""
    panel = s3(3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82), fy=265, sx=-39, sy=65, tau=-130, p=0.38)
    limit = S._plate_factor_under_pressure
    for which in (True, False):
        with monkeypatch.context() as patch:
            patch.setattr(S, '_plate_factor_under_pressure',
                          lambda panel, shared=True, which=which: bad if shared == which else limit(panel, shared))
            result = one_side(panel, 'plate')
        assert not result.valid


@pytest.mark.parametrize('load', [math.nan, math.inf])
@pytest.mark.parametrize('panel', [
    sniped(TEE_300, sx=100), s3(2500, 700, 14, ('T-bar', 350, 10, 120, 14), sx=120, sy=20), u3(2400, 800, 12, sx=100),
])
def test_load_path_without_a_finite_failure_load(monkeypatch, panel, load):
    follow = S._follow_load_path
    monkeypatch.setattr(S, '_follow_load_path', lambda *args: replace(follow(*args), kind='yield', load=load))
    assert not solve(panel).valid


FLAT_BAR = s3(2500, 550, 18, ('Flatbar', 400, 8, 0, 0), sx=160)
WIDE_FLANGE = s3(2500, 700, 14, ('Angle', 400, 10, 240, 10), sx=160, tau=20)


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf, -1.0, 0.0])
def test_elastic_candidate_without_a_value_refuses_the_panel(monkeypatch, bad):
    """Tripping (0.594 for 1.898 without it) and the flange (0.875 for 1.795); a coupled mode; the sheared plate."""
    assert solve(FLAT_BAR).diagnostics['buckling']['critical_failure_family'] == 'torsional-stiffener'
    assert solve(WIDE_FLANGE).diagnostics['buckling']['critical_failure_family'] == 'flange-local'
    for panel, name, value in (
        (FLAT_BAR, '_stiffener_torsional_buckling', {'factor': bad}),
        (WIDE_FLANGE, '_flange_outstand_critical_stress', bad),
        (WIDE_FLANGE, '_stiffener_column_factor', bad),
        (WIDE_FLANGE, 'ritz_combined_buckling_factor', {'factor': bad}),
        (WIDE_FLANGE, '_global_panel_shear_buckling', {'factor': bad, 'uncoupled_factor': bad, 'elastic_coupling_scale': 1.0}),
        (u3(2400, 800, 12, sx=100, tau=30), 'ritz_combined_buckling_factor', {'factor': bad}),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(S, name, lambda *args, value=value, **kwargs: value)
            result = solve(panel)
        assert not result.valid, name


def test_flange_stress_that_is_not_a_number(monkeypatch):
    monkeypatch.setattr(S, '_elastic_flange_stress', lambda *args: math.nan)
    assert not solve(WIDE_FLANGE).valid


@pytest.mark.parametrize('panel', [WIDE_FLANGE, u3(2400, 800, 12, sx=100, tau=30)])
def test_geometric_stiffness_that_is_not_a_number_gives_no_candidate_away(panel):
    config = S.S3SolverConfig()
    stiffened = isinstance(panel, S.S3PanelInput)
    whole = S.build_section_properties(panel) if stiffened else None
    modes = S.build_ritz_modes(panel, whole, config) if stiffened else S.build_u3_ritz_modes(panel, config)
    for index in (0, len(modes) - 1):
        spoiled = list(modes)
        spoiled[index] = replace(modes[index], geometric_stiffness=math.nan)
        found = (S.elastic_buckling_factors(panel, whole, spoiled, config) if stiffened
                 else S.elastic_u3_buckling_factors(panel, spoiled, config))
        assert S._is_undetermined(found)


def test_web_and_column_with_a_stress_that_is_not_a_number(monkeypatch):
    """The web alone is left out for a stress of one end that is NaN: ``max`` dropped it, and so did ``> EPS``."""
    panel = replace(WIDE_FLANGE, shear_stress=0.0)
    whole, stiffener = S.build_section_properties(panel), S.build_section_properties(panel)
    config = S.S3SolverConfig()
    reference = S._stiffener_effective_axial_stress
    monkeypatch.setattr(S, '_stiffener_effective_axial_stress', lambda *args, **kw: {**reference(*args, **kw), 'force_stress': math.nan})
    assert math.isnan(S._stiffener_web_reference_compression(panel, whole, stiffener, config)['stress'])
    assert math.isnan(S._stiffener_web_local_buckling(panel, whole, stiffener, config)['factor'])
    loads = S.normalized_load_components
    for name in ('buckling_axial_stress', 'compression_ny'):
        with monkeypatch.context() as patch:
            patch.setattr(S, 'normalized_load_components', lambda panel, name=name: {**loads(panel), name: math.nan})
            assert math.isnan(S._stiffener_column_factor(panel, whole, config))


@pytest.mark.parametrize('bad', [math.nan, math.inf, -1.0])
@pytest.mark.parametrize('which', [0, 1])
def test_design_usage_that_is_not_a_usable_number(monkeypatch, bad, which):
    panel = s3(3000, 600, 18, ('Flatbar', 300, 8, 0, 0), sx=60, p=0.05)
    config = S.S3SolverConfig()
    assert S._design_yield_usage([('end', panel)], config, 0.87, (0.5, 0.5)) is not None
    factors = S._usage_factors
    monkeypatch.setattr(S, '_usage_factors', lambda solved: tuple(bad if k == which else v for k, v in enumerate(factors(solved))))
    assert S._design_yield_usage([('end', panel)], config, 0.87, (0.5, 0.5)) is None


# --- 9: the check of yield and the check of tripping have the same moments ---------------------------------------------

def moment_of_beam_column(ends, load, parameter, length, count=4000):
    """``M'' + (2 u / L)^2 M = -q`` between the two end moments by finite differences (tension with ``-``)."""
    h = 1.0 / count
    square = math.copysign(4 * parameter ** 2, parameter) * h ** 2
    lower = np.ones(count - 1)
    middle = np.full(count - 1, -2.0 + square)
    right = np.full(count - 1, -load * (length * h) ** 2)
    right[0] -= ends[0]
    right[-1] -= ends[1]
    for i in range(1, count - 1):
        factor = lower[i] / middle[i - 1]
        middle[i] -= factor
        right[i] -= factor * right[i - 1]
    values = np.empty(count - 1)
    values[-1] = right[-1] / middle[-1]
    for i in range(count - 3, -1, -1):
        values[i] = (right[i] - values[i + 1]) / middle[i]
    return np.concatenate([[ends[0]], values, [ends[1]]])


@pytest.mark.parametrize('sx, sy, sy2, p, sign', [
    (190, 80, 20, 0.0, 0.0), (190, 0, 0, 0.05, 1.0), (150, 60, 60, 0.05, -1.0), (-150, 80, 20, 0.05, 1.0), (0.0, 80, 20, 0.0, 0.0),
])
def test_tripping_has_the_moments_of_the_yield_check(sx, sy, sy2, p, sign):
    panel = sniped(ANGLE_3115, sx=sx, sy=sy, sy2=sy2, tau=70, p=p)
    whole = S.build_section_properties(panel)
    euler = math.pi ** 2 * 210000 * whole.inertia_x / panel.length ** 2
    limit = 0.8 * euler
    moments = S._sniped_stiffener_moments(panel, whole, whole, 1.0, limit)
    x = np.linspace(0, 1, 4001)
    own, slope, curvature = S._stiffener_moment_field(panel, whole, 1.0, sign, x, column_force=limit)
    # compression of the plate is positive in the yield check, of the flange here; an axial tension is not credited
    force = max(sx, 0.0) * whole.area * whole.centroid_from_plate_midplane
    ends = [-(force + moments['strain_ends'][k]) for k in (0, 1)]
    expected = moment_of_beam_column(ends, -sign * p * panel.stiffener_spacing, moments['parameter'], panel.length)
    size = max(abs(expected))
    assert np.abs(own - expected).max() < 1e-5 * size
    if sx > 0 and sy == sy2:
        midspan = moments['eccentric_midspan'] + moments['strain_ends'][0] / math.cos(moments['parameter'])
        assert own[2000] == pytest.approx(-midspan - sign * moments['pressure_midspan'], rel=1e-9)
    h = panel.length / 4000
    assert np.abs(slope - np.gradient(expected, h))[2:-2].max() < 1e-4 * size / panel.length * 10
    assert np.abs(curvature[2:-2] - np.gradient(np.gradient(expected, h), h)[2:-2]).max() < 1e-4 * size / panel.length ** 2 * 40


def test_tripping_of_a_sniped_stiffener_uses_the_moments_that_grow(monkeypatch):
    """Row 3115 at its failure load: 1400.7 kNm in the yield check and 1314.2 kNm in the check of tripping."""
    panel, seen = sniped(ANGLE_3115, sx=190, sy=80, tau=70), []
    field = S._stiffener_moment_field

    def watched(panel, section, load, sign, x, plastic=None, column_force=None):
        result = field(panel, section, load, sign, x, plastic, column_force)
        if column_force is not None:
            middle = int(np.argmin(np.abs(x - 0.5)))
            moments = S._sniped_stiffener_moments(panel, section, section, load, column_force)
            seen.append((float(result[0][middle]), -moments['eccentric_midspan'] - moments['strain_ends'][0] / math.cos(moments['parameter'])))
        return result

    monkeypatch.setattr(S, '_stiffener_moment_field', watched)
    assert solve(panel, sniped_stress_convention='mechanical').valid
    assert seen
    for used, expected in seen:
        assert used == pytest.approx(expected, rel=1e-9)


# --- 7: two loads with a zero that lie close together --------------------------------------------------------------------

@pytest.mark.parametrize('pressure', [0.43126045, 0.4312605, 0.431262, 0.4313, 0.432])
def test_narrow_range_without_equilibrium_is_found(pressure):
    """The load where the lowest eigenvalue is least, found on a fine grid, is unstable: the first zero is below it."""
    panel = s3(1800, 700, 12, ('Flatbar', 400, 8, 0, 0), sx=-18, sy=81, sy2=76, tau=63, p=pressure)
    model = S._coupled_tripping(panel)
    centre, half = 0.9645, 1e-3
    for _ in range(4):
        grid = np.linspace(centre - half, centre + half, 41)
        lowest = [model.lowest(load, 1.0, 1.0)[0] for load in grid]
        centre, half = float(grid[int(np.argmin(lowest))]), half / 10
    assert min(lowest) < 0
    first, _ = model.factor(3.0, (1.0,), 1.0)
    assert 0.9 < first < centre
    assert model.lowest(first * (1 - 1e-7), 1.0, 1.0)[0] > 0
    assert abs(model.lowest(first, 1.0, 1.0)[0]) < 1e-9


def test_interval_that_stays_undecided_counts_as_a_zero(monkeypatch):
    model = S._coupled_tripping(s3(2500, 700, 14, ('Angle', 400, 10, 240, 10), sx=100, p=0.05))
    assert model.factor(0.5, (1.0,), 1.0) is None
    monkeypatch.setattr(type(model), '_stays_positive', lambda self, low, high, sign, scale: not low <= 0.3 <= high)
    assert model.factor(0.5, (1.0,), 1.0)[0] == pytest.approx(0.3, abs=1e-8)


# --- third review round: a load of almost nothing, and a flange without a buckling stress --------------------------

SMALL_TEE, SMALL_FLAT = ('T-bar', 300, 10, 120, 16), ('Flatbar', 200, 12, 0, 0)


@pytest.mark.parametrize('end', ['Cont', 'Sniped'])
@pytest.mark.parametrize('geometry', [(4000, 700, 16, SMALL_TEE), (2000, 600, 12, SMALL_FLAT)])
@pytest.mark.parametrize('loads, names', [
    (dict(tau=90), ('axial_stress',)), (dict(tau=90), ('transverse_stress_1', 'transverse_stress_2')),
    (dict(sy=60), ('axial_stress',)), (dict(sx=120), ('transverse_stress_1', 'transverse_stress_2')),
    (dict(sx=120), ('pressure',)), (dict(tau=90), ('pressure',)),
])
def test_a_load_of_almost_nothing_changes_nothing(end, geometry, loads, names):
    """1e-9 MPa axial stress next to shear, and 1e-13 MPa pressure, refused the panel."""
    panel = s3(*geometry, end=end, **loads)
    expected = solve(panel)
    assert expected.valid
    for value in (1e-13, 1e-11, 1e-10, 1e-9, 1e-7):
        found = solve(replace(panel, **{name: value for name in names}))
        assert found.valid, (value, found.invalid_reason)
        assert found.ultimate_usage_factor == pytest.approx(expected.ultimate_usage_factor, rel=2e-3)
        assert found.elastic_buckling_usage_factor == pytest.approx(expected.elastic_buckling_usage_factor, rel=1e-6)


@pytest.mark.parametrize('bad', [None, math.nan, -math.inf, -1.0, 0.0, math.inf])
@pytest.mark.parametrize('shape', [
    ((2500, 700, 14, ('Angle', 400, 10, 240, 10)), dict(sx=160, tau=20)),
    ((4000, 700, 14, ('Angle', 400, 10, 240, 10)), dict(tau=100, p=0.1)),
])
def test_flange_without_a_buckling_stress_refuses_the_panel(monkeypatch, bad, shape):
    """The check of the flange was left out: usage factor 0.78 for 1.47."""
    for end in ('Cont', 'Sniped'):
        panel = s3(*shape[0], end=end, **shape[1])
        with monkeypatch.context() as patch:
            assert solve(panel).valid
            patch.setattr(S, '_flange_outstand_critical_stress', lambda panel: bad)
            assert not solve(panel).valid


@pytest.mark.parametrize('panel', [
    s3(2500, 650, 12, SMALL_TEE, tau=95), s3(2500, 650, 12, SMALL_TEE, tau=95, end='Sniped'), u3(1400, 500, 6, tau=95),
    s3(1862, 463, 5.5, SMALL_FLAT, sy=-25.5, end='Sniped'),
    s3(1081, 531, 15, SMALL_TEE, sx=107, sy=-43, tau=40),
])
def test_no_refusal_for_any_small_pressure(panel):
    """The pressure was refused in a range that starts near 1e-12 MPa and ends near 1e-11, not at one value."""
    for convention in ('mechanical', 'puls') if getattr(panel, 'stiffener_boundary', '') == 'Sniped' else ('mechanical',):
        expected = solve(panel, sniped_stress_convention=convention).ultimate_usage_factor
        for value in np.geomspace(1.001e-12, 3e-9, 60):
            found = solve(replace(panel, pressure=float(value)), sniped_stress_convention=convention)
            assert found.valid, (convention, value, found.invalid_reason)
            assert found.ultimate_usage_factor == pytest.approx(expected, rel=1e-5)

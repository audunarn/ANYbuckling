'''
Stress in the stiffener of a stiffened panel (S3), verification of 2026-12-28.

1. The moments from pressure and from the bow are added at the section where they act.
2. The plate and the stiffener have the same axial strain, so transverse stress in the plate
   changes the axial stress in both (Poisson's ratio).

Expected values come from equilibrium, beam-column theory and a nonlinear FE analysis, never from
the solver under test.  The shed membrane stress, the reference stress of tripping and the global
elastic factor are not the subject here and are read from the diagnostics.
MPa, mm, compression positive.
'''
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from test_verification_sa import E, NU, s3, section


def solve(panel, **config):
    return S.solve_s3_panel(panel, S.S3SolverConfig(**config) if config else None)


def clamped_beam_column(ratio, stations=2001):
    '''x / L and the moment of a uniformly loaded beam-column with clamped ends, relative to q L^2 / 12, positive at midspan.
    Finite differences for M'' + (N / E I) M = -q with the integral of M equal to zero (no end rotation), L = q = 1.'''
    from scipy.linalg import solve_banded
    from scipy.integrate import simpson
    x = np.linspace(0, 1, stations)
    h = x[1]
    band = np.zeros((3, stations))
    band[1] = -2 / h ** 2 + ratio * math.pi ** 2
    band[0, 2:] = band[2, :-2] = 1 / h ** 2
    band[1, [0, -1]] = 1
    load, ends = np.full(stations, -1.0), np.zeros(stations)
    load[[0, -1]], ends[[0, -1]] = 0, 1
    hinged, end_moment = (solve_banded((1, 1), band, right) for right in (load, ends))
    return x, 12 * (hinged - end_moment * simpson(hinged, x=x) / simpson(end_moment, x=x))


def euler_force(panel):
    return math.pi ** 2 * E * section(panel).inertia / panel.length ** 2


def continuous_usage(panel, result):
    '''Largest flange, web root and plate usage of a continuous stiffener at the failure load, independent of the solver.'''
    state = result.diagnostics['final_yield_utilization']
    load = result.diagnostics['raw_capacity_factor']
    sec_ = section(panel)
    x, shape = clamped_beam_column(load * panel.axial_stress * sec_.area / result.diagnostics['sniped_column_force'])
    ends = panel.transverse_stress_1, panel.transverse_stress_2
    transverse = load * (ends[0] + (ends[1] - ends[0]) * x)
    shed = state['effective_axial_stress']['membrane_shed_stress']
    stiffener = load * panel.axial_stress + shed - NU * transverse * sec_.plate / sec_.area
    plate = stiffener + NU * transverse
    moment = panel.pressure * panel.stiffener_spacing * panel.length ** 2 / 12 * shape
    # Moment that a yielding flange has passed on: M'' + (N / E I) M = 0, symmetric, with the given value at the frame.
    # Hinges at the frames: smooth at midspan.  Hinge at midspan: no rotation at the frames.  Flange compression positive.
    angle, half = np.pi * np.emath.sqrt(load * panel.axial_stress * sec_.area / result.diagnostics['sniped_column_force']), np.minimum(x, 1 - x)
    signed = {1.0: -moment, -1.0: moment, 0.0: 0 * moment}
    for side, moved in state['plastic_moments'].items():
        shape = np.real(np.cos(angle * (0.5 - half)) / np.cos(angle / 2) if moved['at_frames'] else np.cos(angle * half))
        signed[{'plate': 1.0, 'stiffener': -1.0}[side]] += moved['end'] * shape
    bow = state['lateral_deformation_moment']['moment'] * np.sin(math.pi * x)
    # warping stress of the tripping imperfection: sin(m pi x / L), the envelope between the outer crests, largest of all m; and the
    # one of the coupled half-waves (test_verification_trip.py and test_verification_trip_r1.py check their size)
    torsion = state['torsional_deformation']
    warping = np.zeros_like(x)
    for m, crest in enumerate(torsion['wave_stresses'], 1):
        warping = np.maximum(warping, crest * np.sin(math.pi * np.minimum(np.minimum(x, 1 - x) * m, 0.5)))
    # the coupled half-waves belong to one direction of the pressure (1: plate side, compresses the flange at the frames; 0: absent)
    twist = {sign: np.maximum(warping, np.interp(x, np.linspace(0, 1, 41), (torsion['varying_stress'] or {}).get(sign, 0 * np.linspace(0, 1, 41))))
             for sign in (1.0, -1.0, 0.0)}
    fys, fyp = panel.yield_stress_stiffener, panel.yield_stress_plate
    usage = {}
    for name, more in (('support', 0 * bow), ('any', bow)):
        usage[name] = max(max((np.abs(stiffener + signed[sign] * sec_.top / sec_.inertia) + more * sec_.top / sec_.inertia + twist[sign]).max() / fys,
                              (np.abs(stiffener) + (np.abs(signed[sign]) + more) * abs(sec_.z - panel.plate_thickness / 2) / sec_.inertia).max() / fys,
                              (np.abs(plate) + (np.abs(signed[sign]) + more) * sec_.bottom / sec_.inertia).max() / fyp) for sign in signed)
    return usage['any'], usage


STOCKY = (1600, 410, 38), ('Angle', 200, 10, 44, 22)


# --- 2: Poisson effect ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('sx, sy, sy2', [(260, 200, 200), (150, -200, -200), (0, -250, -250), (100, 150, -50)])
def test_plate_and_stiffener_share_the_axial_force_at_equal_strain(sx, sy, sy2):
    panel = s3(*STOCKY[0], STOCKY[1], fy=315, sx=sx, sy=sy, sy2=sy2)
    result = solve(panel)
    axial = result.diagnostics['final_yield_utilization']['effective_axial_stress']
    load, sec_ = result.diagnostics['raw_capacity_factor'], section(panel)
    stiffener = axial['stress'] - axial['membrane_shed_stress']
    plate = axial['plate_stress']
    mean = load * (sy + sy2) / 2
    assert stiffener == pytest.approx(load * sx - NU * mean * sec_.plate / sec_.area, rel=1e-9)
    assert plate - NU * mean == pytest.approx(stiffener, rel=1e-9)  # E times the strain
    force = plate * sec_.plate + stiffener * (sec_.area - sec_.plate)
    assert force == pytest.approx(load * sx * sec_.area, rel=1e-12, abs=1e-6 * sec_.area)


def test_transverse_tension_loads_the_stiffener(monkeypatch):
    '''Only sigma_y = -340 and pressure: the stiffener is compressed by 0.3 x 340 x 15580 / 18548 = 85.7 MPa at the
    applied load.  Together with p s L^2 / 12 the flange exceeds yield; without the strain of the plate it does not.'''
    panel = s3(*STOCKY[0], ('Angle', 150, 8, 44, 14), fy=355, sy=-340, p=0.55)
    sec_ = section(panel)
    axial = 0.3 * 340 * sec_.plate / sec_.area
    bending = 0.55 * 410 * 1600 ** 2 / 12 * sec_.top / sec_.inertia
    assert bending < 355 < axial + bending
    # The flange passes moment on to midspan (test_verification_hinge.py): 0.980 instead of 1.006, governed by the plate at 340 / 355 = 0.958 and more.
    assert 0.958 < solve(panel).ultimate_usage_factor < 0.99
    monkeypatch.setattr(S, 'ELASTIC_MOMENTS_UP_TO', math.inf)
    assert solve(panel).ultimate_usage_factor > 1


def test_no_transverse_stress_no_pressure_is_unchanged():
    '''Values of the code before this change (commit 9014a90).  Tripping has a new critical stress since, so it is left out here;
    with it the usage factor is not lower.'''
    for args, old in UNCHANGED:
        panel = s3(*args[:3], args[3], **args[4])
        # that code multiplied the shear of sniped panels as PULS does
        assert solve(panel, sniped_stress_convention='puls', **WITHOUT_TRIPPING).ultimate_usage_factor == old
        assert solve(panel, sniped_stress_convention='puls').ultimate_usage_factor >= old * (1 - 1e-9)


# sigma_x and tau only, values of commit 9014a90 without tripping (no imperfection, no critical stress)
WITHOUT_TRIPPING = dict(torsional_imperfection_scale=0.0, torsional_restraint_factor=1e9)
UNCHANGED = [
    ((1600, 410, 38, ('Angle', 200, 10, 44, 22), dict(fy=315, sx=260)), 0.9025690119879717),
    ((3000, 700, 14, ('T-bar', 300, 11, 120, 16), dict(sx=120, tau=60)), 0.5291918806692778),
    ((4000, 800, 16, ('T-bar', 250, 10, 100, 15), dict(sx=150)), 0.6051104862147856),
    ((2500, 600, 12, ('Flatbar', 150, 12, 0, 0), dict(sx=80)), 0.3880062011447589),
    ((3000, 600, 14, ('T-bar', 250, 10, 100, 15), dict(sx=-225, end='Sniped')), 0.9356136820925555),
    ((3000, 600, 18, ('T-bar', 250, 10, 100, 15), dict(sx=120, tau=40, end='Sniped')), 0.5626854597406377),
]


# --- 1: moments at their own sections ------------------------------------------------------------------------------

@pytest.mark.parametrize('ratio, support, midspan', [(0.0, 1.0, 0.5), (1.0, 12 / math.pi ** 2, 12 / math.pi ** 2 * (math.pi / 2 - 1)),
                                                     (-1.0, 0.866, 0.386)])
def test_reference_beam_column(ratio, support, midspan):
    '''Hand values of 3 (1 - u / tan u) / u^2 and 3 (u / sin u - 1) / u^2, u = pi / 2 sqrt(N / N_E); tension hyperbolic.'''
    _, moment = clamped_beam_column(ratio)
    assert (-moment[0], moment[1000]) == pytest.approx((support, midspan), abs=1e-3)


@pytest.mark.parametrize('ratio', [0.9, 0.5, 0.01, 1e-5, 0.0, -1e-5, -0.01, -0.5, -5.0, -2000.0])
def test_clamped_beam_column_moments(ratio):
    x, expected = clamped_beam_column(ratio, 20001)
    parameter = math.copysign(math.pi / 2 * math.sqrt(abs(ratio)), ratio)
    assert S._clamped_beam_column_shape(parameter, x) == pytest.approx(expected, abs=2e-5)
    # the same beam as a hinged one with end moments
    ends, pressure = S._beam_column_shapes(parameter, x)
    if 1e-3 < abs(parameter) < 10:
        moment = S._clamped_beam_column_shape(parameter, x)
        scale = (moment[10000] - moment[0] * ends[10000]) / pressure[10000]
        assert moment == pytest.approx(moment[0] * ends + scale * pressure, abs=1e-6)


@pytest.mark.parametrize('load', [dict(sx=150, p=0.4), dict(sx=-150, p=0.4), dict(sx=150, sy=150, p=0.4),
                                  dict(sx=150, sy=-150, p=0.4), dict(sx=150, sy=-150, sy2=50, p=0.4), dict(sy=-200, p=0.65)])
def test_continuous_stiffener_yields_at_the_section_with_the_largest_stress(load):
    panel = s3(2600, 500, 28, ('T-bar', 240, 11, 100, 16), fy=355, **load)
    result = solve(panel)
    state = result.diagnostics['final_yield_utilization']
    assert result.valid and state['stiffener'] == pytest.approx(1, abs=1e-3)
    usage, _ = continuous_usage(panel, result)
    assert usage == pytest.approx(1, abs=2e-3)


def test_continuous_stiffeners_are_never_above_yield():
    r = random.Random(11)
    governed = 0
    for _ in range(250):
        kind = r.choice(['Flatbar', 'T-bar', 'Angle'])
        height, web = r.uniform(120, 350), r.uniform(8, 14)
        stf = (kind, min(height, 15 * web), web, 0, 0) if kind == 'Flatbar' else (kind, height, web, r.uniform(80, 150), r.uniform(12, 20))
        sy = r.uniform(-250, 150)
        panel = s3(r.uniform(1500, 4500), r.uniform(450, 800), r.uniform(12, 30), stf, sx=r.uniform(-200, 250), sy=sy,
                   sy2=r.choice([sy, r.uniform(-250, 150)]), tau=r.choice([0, r.uniform(0, 100)]), p=r.choice([0, r.uniform(0.02, 0.4)]))
        result = solve(panel)
        if not result.valid or result.diagnostics['collapse_state'] != 'major-yield':
            continue
        usage, _ = continuous_usage(panel, result)
        assert usage <= 1 + 1e-3, panel
        state = result.diagnostics['final_yield_utilization']
        if state['stiffener'] > 0.9999:
            governed += 1
            assert usage == pytest.approx(1, abs=2e-3), panel
    assert governed > 40


def test_both_directions_of_the_bow_load_the_plate():
    '''Stiffener with more area than the plate: the plate surface is further from the centroid.  Equal spans have
    alternating bows, so half of them compress the plate: s + M_b / W_p, not s - M_b / W_p.'''
    panel = s3(3300, 300, 12, ('T-bar', 250, 14, 200, 30), fy=355, sx=150)
    sec_ = section(panel)
    assert sec_.bottom > sec_.top
    result = solve(panel)
    state = result.diagnostics['final_yield_utilization']
    bow = state['lateral_deformation_moment']['moment'] * sec_.bottom / sec_.inertia
    axial = state['effective_axial_stress']['stress']
    assert bow > 10
    assert state['plate_induced'] == pytest.approx((axial + bow) / 355, rel=1e-6)


# Nonlinear FE of two spans and two bays, elastic, pressure on the plate side (work/fe-check, runs 185_A_p_el and 221_A_p_el): load
# factor and mean flange stress at the frame; usage factor at first yield of the flange (membrane stress, worse pressure side).
FE_PANELS = {
    185: (s3(1600, 410, 38, ('L-bulb', 200, 10, 44, 22.0298), fy=315, sx=260, sy=200, tau=-40, p=0.28), 0.929, 249, 0.83),
    221: (s3(6000, 680, 36, ('T-bar', 600, 12, 200, 50), fy=355, sx=140, sy=100, tau=-50, p=0.43), 1.056, 247, 0.54),
}


@pytest.mark.parametrize('name', FE_PANELS)
def test_flange_stress_at_the_frame_against_finite_elements(name):
    panel, load, stress, _ = FE_PANELS[name]
    config = S.S3SolverConfig()
    sec_ = S.build_section_properties(panel)
    modes = S.build_ritz_modes(panel, sec_, config)
    # no global elastic factor: no bow
    state = S.yield_utilization(panel, sec_, sec_, modes, [0.0] * len(modes), load, config)
    support = state['effective_axial_stress']['stress'] + state['pressure_moment'] * sec_.top_distance / sec_.inertia_x
    assert support == pytest.approx(stress, rel=0.07)
    assert state['stiffener_induced_stress']['stress'] >= support - 1e-6  # tripping: nothing at the frame
    # the check of the solver at the frame itself, without the initial twist
    straight = S.yield_utilization(panel, sec_, sec_, modes, [0.0] * len(modes), load, replace(config, torsional_imperfection_scale=0.0))
    assert straight['stiffener_induced_stress']['position'] == 0
    assert straight['stiffener_induced_stress']['stress'] == pytest.approx(stress, rel=0.07)


@pytest.mark.parametrize('name', FE_PANELS)
def test_usage_factor_of_the_finite_element_panels(name):
    '''Not below the FE flange yield; the distance left comes from the size of the bow and of the tripping stress, not checked here.'''
    panel, _, _, expected = FE_PANELS[name]
    assert expected * 0.98 <= solve(panel).ultimate_usage_factor <= expected * 1.25


# --- sniped stiffeners ---------------------------------------------------------------------------------------------

def fibre_stresses(panel, load, moment, transverse):
    '''Stresses in a strip with the axial force N and the moment (plate compression positive) about its centroid: the strain is
    linear over the height, the plate has the extra stress nu sigma_y.  Solved from the two equilibrium equations on fibres.'''
    t, h = panel.plate_thickness, panel.stiffener_height
    edges = [(-t / 2, t / 2, panel.stiffener_spacing, True), (t / 2, t / 2 + h, panel.web_thickness, False)]
    if panel.stiffener_type != 'Flatbar':
        edges.append((t / 2 + h, t / 2 + h + panel.flange_thickness, panel.flange_width, False))
    z, a, plate = (np.concatenate(v) for v in zip(*[
        (low + (np.arange(400) + 0.5) * (high - low) / 400, np.full(400, width * (high - low) / 400), np.full(400, is_plate))
        for low, high, width, is_plate in edges]))
    centroid = (z * a).sum() / a.sum()
    extra = np.where(plate, NU * transverse, 0.0)
    force = load * panel.axial_stress * a.sum()
    arm = centroid - z
    strain = np.linalg.solve([[a.sum(), (a * arm).sum()], [(a * arm).sum(), (a * arm ** 2).sum()]],
                             [force - (extra * a).sum(), moment - (extra * a * arm).sum()])
    at = lambda place, is_plate: strain[0] + strain[1] * (centroid - place) + (NU * transverse if is_plate else 0.0)
    return at(z[-1] + (z[-1] - z[-2]) / 2, False), at(t / 2, False), at(t / 2, True), at(-t / 2, True)


@pytest.mark.parametrize('sx, sy', [(-150, 0), (-150, 120), (-150, -120), (-20, 200), (-20, -200)])
def test_sniped_stresses_at_the_first_section_next_to_the_snipe(sx, sy):
    '''Hinged end: N enters at the plate mid-plane, the moment about the centroid is N e whatever the transverse stress.'''
    panel = s3(1800, 600, 24, ('T-bar', 200, 12, 110, 16), sx=sx, sy=sy, end='Sniped')
    sec_ = section(panel)
    flange, root, inner, outer = fibre_stresses(panel, 1.0, sx * sec_.area * sec_.z, sy)
    ax = sx - NU * sy * sec_.plate / sec_.area
    end = (sx * sec_.area - NU * sy * sec_.plate) * sec_.z
    assert (flange, outer) == pytest.approx((ax - end * sec_.top / sec_.inertia, ax + NU * sy + end * sec_.bottom / sec_.inertia), rel=1e-4)
    mises = lambda s: math.sqrt(s * s - s * sy + sy * sy)
    exact = max(abs(flange), abs(root), mises(inner), mises(outer)) / 355
    assert solve(panel, sniped_stress_convention='mechanical').ultimate_usage_factor >= exact * (1 - 1e-3)


def test_transverse_compression_loads_the_flange_of_a_sniped_stiffener():
    '''The plate wants to become longer, the stiffener does not: the hinged strip bends and the flange is compressed.'''
    panel = s3(1800, 600, 24, ('T-bar', 200, 12, 110, 16), sx=-1, sy=200, end='Sniped')
    result = solve(panel, sniped_stress_convention='mechanical')
    path = result.diagnostics['stiffened_panel_path']  # the plate at the frame governs
    load = path['raw_capacity_factor']
    sec_ = section(panel)
    flange = fibre_stresses(panel, load, -load * sec_.area * sec_.z, load * 200)[0]
    assert flange > 10
    assert path['final_yield_utilization']['stiffener_induced'] >= flange / 355 * (1 - 1e-6)


# --- elastic factors -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('sx, sy, sy2', [(0, -200, -200), (100, -200, -200), (100, 200, 200), (100, 200, -100)])
def test_elastic_stiffener_buckling_uses_the_stiffener_stress(sx, sy, sy2):
    panel = s3(3000, 700, 20, ('Angle', 350, 9, 150, 10), sx=sx, sy=sy, sy2=sy2)
    sec_ = section(panel)
    share = NU * sec_.plate / sec_.area
    mean, worst = sx - share * (sy + sy2) / 2, sx - share * min(sy, sy2)
    result = solve(panel).diagnostics['buckling']
    assert result['stiffener_torsional']['factor'] == pytest.approx(result['stiffener_torsional']['critical_stress'] / mean, rel=1e-9)
    plate = lambda k, t, b: k * math.pi ** 2 * E / 12 / (1 - NU ** 2) * (t / b) ** 2
    assert result['modeled_failure_families']['flange-local']['critical_factor'] == pytest.approx(plate(0.425, 10, 150) / worst, rel=1e-9)
    assert result['stiffener_web_local']['compression_factor'] == pytest.approx(plate(4, 9, 350) / worst, rel=1e-9)


@pytest.mark.parametrize('sy', [-150, 150])
def test_elastic_flange_buckling_of_a_sniped_stiffener(sy):
    panel = s3(3000, 700, 14, ('Angle', 400, 16, 300, 7), sx=-150, sy=sy, end='Sniped')
    sec_ = section(panel)
    top = fibre_stresses(panel, 1.0, -150 * sec_.area * sec_.z, sy)[0]
    root = fibre_stresses(panel, 1.0, -150 * sec_.area * sec_.z, sy)[1]
    middle = top + (root - top) * 3.5 / 407  # mid-thickness of the flange
    critical = 0.425 * math.pi ** 2 * E / (12 * (1 - NU ** 2)) * (7 / 300) ** 2
    families = solve(panel).diagnostics['buckling']['modeled_failure_families']
    assert middle > 0
    assert families['flange-local']['critical_factor'] == pytest.approx(critical / middle, rel=1e-3)


def test_tripping_of_a_sniped_stiffener_gets_no_relief_from_transverse_compression():
    '''The mean stress of the stiffener falls, its flange stress rises.

    Without transverse stress the moment of the axial force has taken the flange out of compression: no tripping.
    '''
    panel = s3(3000, 700, 20, ('T-bar', 350, 9, 150, 14), sx=100, end='Sniped')

    def factor(sy):
        found = solve(replace(panel, transverse_stress_1=sy, transverse_stress_2=sy)).diagnostics['buckling'][
            'stiffener_torsional']
        return math.inf if found is None else found['factor']

    assert factor(100) < factor(0)
    assert factor(-100) < factor(0)

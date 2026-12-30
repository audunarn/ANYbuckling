'''
Regression tests for the semi-analytical (S3/U3) findings of the verification
of 2026-12-27 (A1, A2, B1-B3, B5, B7, B9 and F6).

Expected values come from closed forms, published coefficients, independent
elastic beam-column or plate solutions, equilibrium or invariance -- never
from the output of the solver under test.  Stresses in MPa, lengths in mm,
compression positive.
'''
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import reference_path

from anybuckling.semianalytical import solver as S

E, NU = 210000.0, 0.3


def s3(length, spacing, t, stf, fy=355.0, sx=0.0, sy=0.0, sy2=None, tau=0.0, p=0.0, end='Cont'):
    '''Stiffened panel; stf = (type, web height, web thickness, flange width, flange thickness).'''
    typ, hw, tw, bf, tf = stf
    return S.S3PanelInput(length=length, stiffener_spacing=spacing, plate_thickness=t, stiffener_type=typ,
                          stiffener_boundary=end, stiffener_height=hw, web_thickness=tw, flange_width=bf,
                          flange_thickness=tf, yield_stress_plate=fy, yield_stress_stiffener=fy, axial_stress=sx,
                          transverse_stress_1=sy, transverse_stress_2=sy if sy2 is None else sy2, shear_stress=tau,
                          pressure=p, in_plane_support='Integrated')


def u3(length, width, t, fy=355.0, sx=0.0, sx2=None, sy=0.0, sy2=None, tau=0.0, p=0.0):
    return S.U3PanelInput(length, width, t, fy, sx, sx if sx2 is None else sx2, sy, sy if sy2 is None else sy2, tau,
                          p, 'Integrated')


def section(panel):
    '''Area, centroid above plate mid-plane, inertia and extreme-fibre distances from rectangles.'''
    s, t = panel.stiffener_spacing, panel.plate_thickness
    parts = [(s * t, 0.0, t), (panel.stiffener_height * panel.web_thickness, 0.5 * (t + panel.stiffener_height),
                               panel.stiffener_height)]
    top = 0.5 * t + panel.stiffener_height
    if panel.stiffener_type != 'Flatbar':
        parts.append((panel.flange_width * panel.flange_thickness, top + 0.5 * panel.flange_thickness,
                      panel.flange_thickness))
        top += panel.flange_thickness
    area = sum(a for a, _, _ in parts)
    z = sum(a * c for a, c, _ in parts) / area
    inertia = sum(a * h * h / 12 + a * (c - z) ** 2 for a, c, h in parts)
    return SimpleNamespace(area=area, plate=s * t, z=z, inertia=inertia, top=top - z, bottom=z + 0.5 * t)


# --- A1: global (overall) shear buckling of the stiffened panel ---------------------------------------------------

def seydel_coefficient(theta):
    '''k in tau_cr t = 4 k (D11^3 D22)^(1/4) / L^2 of a long orthotropic strip with hinged edges,
    theta = sqrt(D11 D22) / H >= 1.  Seydel (1933), as tabulated by Timoshenko and Gere.'''
    return np.interp(1 / theta, [0, 1 / 40, 1 / 20, .1, .2, 1 / 3, .5, 1],
                     [8.125, 8.25, 8.4, 8.7, 9.25, 9.95, 10.8, 13.17])


@pytest.mark.parametrize('length,t,hw,tw', [(3900, 21, 60, 6), (3900, 12, 100, 8), (5000, 15, 120, 8)])
@pytest.mark.parametrize('end', ['Cont', 'Sniped'])
def test_a1_global_shear_buckling_matches_the_orthotropic_strip(length, t, hw, tw, end):
    panel = s3(length, 530, t, ('Flatbar', hw, tw, 0, 0), fy=315, tau=50, end=end)
    d22 = E * t ** 3 / 12 / (1 - NU ** 2)
    d11 = E * section(panel).inertia / 530
    h = d22 + E / 2 / (1 + NU) * hw * tw ** 3 / 3 / (2 * 530)
    tau_cr = 4 * seydel_coefficient(math.sqrt(d11 * d22) / h) * (d11 ** 3 * d22) ** 0.25 / length ** 2 / t
    result = S.solve_s3_panel(panel)
    assert result.elastic_buckling_usage_factor == pytest.approx(50 / tau_cr, rel=0.01)
    # no post-buckling reserve for a global mode
    assert result.ultimate_usage_factor >= result.elastic_buckling_usage_factor * (1 - 1e-9)


def test_a1_isotropic_limit_is_the_classical_coefficient():
    '''A vanishing stiffener leaves a plate strip of width L: k = 5.34 (pi^2/12(1-nu^2)) E (t/L)^2.'''
    panel = s3(2000, 1000, 20, ('Flatbar', 1.0, 0.1, 0, 0), tau=40)
    tau_cr = 5.34 * math.pi ** 2 * E / 12 / (1 - NU ** 2) * (20 / 2000) ** 2
    assert S.solve_s3_panel(panel).elastic_buckling_usage_factor == pytest.approx(40 / tau_cr, rel=0.003)


def test_a1_verification_panel_fails():
    '''L3900 s530 t12 FB100x8, tau 120 MPa: own critical stress 96 MPa, old ultimate UF 0.59.'''
    result = S.solve_s3_panel(s3(3900, 530, 12, ('Flatbar', 100, 8, 0, 0), fy=315, tau=120))
    assert result.ultimate_usage_factor >= 120 / 96.4


def test_a1_shear_combines_with_axial_and_transverse_compression():
    '''Each added compression destabilises the same global eigenproblem; the result is bounded by the
    linear (Dunkerley) sum of the single-load usages and by each of them from below.'''
    stf = ('Flatbar', 100, 8, 0, 0)
    use = lambda **k: S.solve_s3_panel(s3(3900, 530, 12, stf, fy=315, **k)).elastic_buckling_usage_factor
    shear, axial, transverse = use(tau=60), use(sx=60), use(sy=8)
    for combined, parts in ((use(tau=60, sx=60), (shear, axial)), (use(tau=60, sy=8), (shear, transverse)),
                            (use(tau=60, sx=60, sy=8), (shear, axial, transverse))):
        assert 1.02 * max(parts) < combined <= sum(parts) * (1 + 1e-6)
    assert use(tau=-60, sx=60) == pytest.approx(use(tau=60, sx=60), rel=1e-12)


# --- B2 / F6: load stepping --------------------------------------------------------------------------------------

def test_b2_first_step_does_not_jump_to_the_unstable_flat_branch():
    '''U3 4000 x 800 x 5.333, sigma_y = 340: elastic UF 37.  The nominal stress sigma/fy = 0.96 was returned
    from the unstable flat branch.  An effective-width bound (Karman, b_eff/b = sqrt(sigma_cr/fy) on the loaded
    4000 mm edge, sigma_cr = 9.1 MPa) gives UF >= 340/355/sqrt(9.1/355) = 5.9.'''
    assert S.solve_u3_panel(u3(4000, 800, 800 / 150, sy=340)).ultimate_usage_factor > 5.9


SCALE_CASES = [
    u3(4000, 800, 800 / 150, sy=20), u3(2400, 800, 4.0, sx=40), u3(1600, 800, 800 / 110, sx=30, sy=20),
    s3(4400, 880, 8, ('T-bar', 400, 12, 150, 20), sy=20),
    s3(3500, 700, 14, ('T-bar', 250, 10, 100, 15), sx=60),
    s3(3500, 700, 14, ('T-bar', 250, 10, 100, 15), sx=40, sy=20, tau=20),
    s3(3000, 700, 12, ('Angle', 300, 10, 90, 14), sx=60, tau=10),
    s3(3500, 750, 14, ('Flatbar', 160, 14, 0, 0), sx=60, sy=5),
]


@pytest.mark.parametrize('panel', SCALE_CASES)
def test_f6_capacity_stress_does_not_depend_on_the_applied_load_level(panel):
    '''Without pressure the capacity stress is a panel property: UF(c x load) = c x UF(load).'''
    solve = S.solve_s3_panel if isinstance(panel, S.S3PanelInput) else S.solve_u3_panel
    names = [n for n in ('axial_stress', 'axial_stress_1', 'axial_stress_2', 'transverse_stress_1',
                         'transverse_stress_2', 'shear_stress') if n in panel.__dataclass_fields__]
    base = None
    for scale in (1.0, 2.2, 3.7, 5.3, 7.9, 12.0, 17.0):
        scaled = replace(panel, **{n: scale * getattr(panel, n) for n in names})
        capacity = solve(scaled).ultimate_usage_factor / scale
        base = base or capacity
        assert capacity == pytest.approx(base, rel=0.01), scale


def test_b2_reported_state_is_a_stable_equilibrium():
    '''U 2400 x 600 x 5, x = 125, y = 50 (Astra H03): the default path stayed on a saddle from load factor
    0.52.  An independent energy minimisation gives first yield at UF 1.0753 / 1.15 = 0.935, the saddle
    gave 0.806.'''
    assert S.solve_u3_panel(u3(2400, 600, 5, sx=125, sy=50)).ultimate_usage_factor >= 0.93


LENGTHS = ('length', 'width', 'stiffener_spacing', 'plate_thickness', 'stiffener_height', 'web_thickness',
           'flange_width', 'flange_thickness')


@pytest.mark.parametrize('panel', [
    u3(4200, 3800, 26, sy=160, tau=100), u3(6000, 1200, 20, sx=150, sy=40), u3(3500, 1800, 20, sy=90, p=0.01),
    s3(4200, 1800, 39, ('Angle', 400, 12, 120, 30), fy=420, sx=-160, sy=90, sy2=140),
    s3(4000, 4000, 27, ('T-bar', 500, 14, 200, 25), sx=60, tau=160),
])
def test_b2_result_does_not_depend_on_the_absolute_size(panel):
    '''Similar panels under the same stresses and pressure have the same usage factors (dimensional analysis).
    An absolute threshold of 1e-12 on wave numbers in 1/mm removed the membrane stiffness of the longest waves
    when a panel is larger than about 2 x 2 m: the local amplitude then grew without limit.'''
    solve = S.solve_s3_panel if isinstance(panel, S.S3PanelInput) else S.solve_u3_panel
    small = replace(panel, **{n: 0.05 * getattr(panel, n) for n in LENGTHS if n in panel.__dataclass_fields__})
    full, scaled = solve(panel), solve(small)
    assert full.valid and scaled.valid
    assert full.ultimate_usage_factor == pytest.approx(scaled.ultimate_usage_factor, rel=1e-3)
    assert full.elastic_buckling_usage_factor == pytest.approx(scaled.elastic_buckling_usage_factor, rel=1e-9)


# B1 -- stress grid -----------------------------------------------------------------------------------------------------
def test_b1_long_plate_meets_the_closed_form_first_yield():
    '''Square buckles in one mode, w0 = b/200, straight edges. With W = w0 + q and d = E pi^2 (W^2 - w0^2) / (8 b^2)
    the Airy solution gives s = scr q / W + d, sx = s + d along the long edges and sy = +-d there (compression
    positive); the first yield is at mid-buckle on the edge, where sy is tension.'''
    b, t, w0, sx = 600.0, 12.0, 3.0, 245.0
    scr = 4 * math.pi ** 2 * E / (12 * (1 - NU ** 2)) * (t / b) ** 2

    def yield_ratio(q):
        d = E * math.pi ** 2 * ((q + w0) ** 2 - w0 ** 2) / (8 * b ** 2)
        s = scr * q / (q + w0) + d
        return math.sqrt((s + d) ** 2 + (s + d) * d + d ** 2) / 355.0, s

    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if yield_ratio(mid)[0] < 1 else (lo, mid)
    capacity = yield_ratio(lo)[1]
    panel = u3(4800, 600, 12, sx=sx)
    critical, _ = next(paths(panel))  # the imperfection of the closed form: 8 half-waves alone
    assert critical.ultimate_usage_factor == pytest.approx(sx / capacity, rel=0.01)
    # 7 and 9 half-waves have an elastic factor below 1.05 x the lowest: a mixture governs since review round 3.
    assert S.solve_u3_panel(panel).ultimate_usage_factor == pytest.approx(0.9419, rel=0.003)  # reference_path.plate_yield_load


@pytest.mark.parametrize('panel', [
    u3(4800, 600, 12, sx=245), u3(4000, 800, 10, sx=115, tau=69), u3(700, 4200, 10, sy=180), u3(3600, 600, 9, sx=100, sy=60),
    s3(4200, 700, 11, ('T-bar', 300, 11, 120, 16), sx=170, sy=30), s3(3600, 600, 8, ('L-bulb', 240, 10, 40, 22), sx=130),
])
def test_b1_stress_peak_is_found_between_the_configured_grid_points(panel):
    solve = S.solve_s3_panel if isinstance(panel, S.S3PanelInput) else S.solve_u3_panel
    dense = replace(S.S3SolverConfig(), membrane_hot_spot_fractions=tuple(i / 240 for i in range(241)))
    assert solve(panel).ultimate_usage_factor == pytest.approx(solve(panel, dense).ultimate_usage_factor, rel=0.005)


# B3 -- slender plates --------------------------------------------------------------------------------------------------
# First-yield usage factors of an independent large-deflection solution (Marguerre plate, straight edges, imperfection
# b/200 in the critical mode of the actual load, up to 20 x 6 sine terms, Gauss quadrature, dense stress grid).
@pytest.mark.parametrize('panel, reference', [
    (u3(4000, 800, 6.667, tau=150), 1.231),
    # 1.126 for the critical mode, see the next test; mixed with the second one (ratio below 1.05) the independent
    # reference_path.plate_yield_load gives 1.172.
    (u3(4000, 800, 6.667, sx=115, tau=69), 1.172),
    # The imperfection against the pressure governs.  It yields at 1.218 after a jump at a limit point, see the next test.
    # Until 2026-12-30 the limit point counted as the capacity (1.2797); owner: a plate without stiffeners fails when it yields.
    (u3(2400, 800, 6.667, sx=170, p=0.0197), 1.218),
    (u3(800, 800, 6.667, sx=110, sy=110), 1.069),
    (u3(2400, 800, 4, sx=140), 1.171),
    (u3(4000, 800, 5.333, sy=340), 9.033),
])
def test_b3_slender_plate_first_yield_matches_the_reference_solution(panel, reference):
    assert S.solve_u3_panel(panel).ultimate_usage_factor == pytest.approx(reference, rel=0.03)


def test_b3_limit_point_before_the_yield_of_the_reference_solution(monkeypatch):
    '''The independent path follower finds it at 1 / 1.27970: the capacity if the plate did not go over into another form.'''
    monkeypatch.setattr(S, '_in_next_form', lambda *_: None)
    assert S.solve_u3_panel(u3(2400, 800, 6.667, sx=170, p=0.0197)).ultimate_usage_factor == pytest.approx(1.2797, rel=0.03)


def test_b3_critical_mode_alone_matches_the_reference_solution():
    critical, _ = next(paths(u3(4000, 800, 6.667, sx=115, tau=69)))
    assert critical.ultimate_usage_factor == pytest.approx(1.126, rel=0.03)


def test_b3_pressure_and_end_gradient_do_not_depend_on_the_numbering_of_the_ends():
    '''Mirror image of the same plate. The favourable sign gave 0.991572 / 1.15; Astra H10: 1.005868 / 1.15.'''
    first = S.solve_u3_panel(u3(1200, 600, 14, sx=235, sy=16, sy2=0, p=0.15)).ultimate_usage_factor
    second = S.solve_u3_panel(u3(1200, 600, 14, sx=235, sy=0, sy2=16, p=0.15)).ultimate_usage_factor
    assert first == pytest.approx(second, rel=1e-9)
    assert first >= 0.998 * 1.005868 / 1.15


def test_b3_stiffened_panel_does_not_depend_on_the_numbering_of_the_ends():
    kw = dict(stf=('L-bulb', 240, 10, 40, 22), sx=130, p=0.12)
    first = S.solve_s3_panel(s3(2400, 700, 10, sy=60, sy2=10, **kw)).ultimate_usage_factor
    second = S.solve_s3_panel(s3(2400, 700, 10, sy=10, sy2=60, **kw)).ultimate_usage_factor
    assert first == pytest.approx(second, rel=5e-3)


def test_b3_elastic_combined_shear_is_converged():
    '''Astra H09: 32 x 16 sine terms, independent Gauss integration, 1.008295 / 1.15.'''
    result = S.solve_u3_panel(u3(1200, 600, 8, sx=65, tau=130))
    assert result.elastic_buckling_usage_factor == pytest.approx(1.008295 / 1.15, rel=0.003)


def test_b3_plates_without_a_converged_basis_are_marked_or_refused():
    very_slender, beyond = u3(2400, 800, 5, sx=60), u3(2400, 800, 3.9, sx=60)
    result = S.solve_u3_panel(very_slender)
    assert result.valid and result.confidence == 'low'
    assert S.solve_u3_panel(beyond).invalid_reason == 'slenderness'
    assert S.solve_u3_panel(u3(3000, 600, 12, sx=60)).confidence == 'medium'


def test_stiffened_panels_much_wider_than_long_are_marked():
    # The basis converges slowly there: up to 10 % below a much finer one at usage factors up to 2 (PULS row 5896).
    stiffener = ('T-bar', 300, 12, 150, 15)
    wide = S.solve_s3_panel(s3(700, 3400, 22, stiffener, sx=40, sy=40))
    assert wide.valid and wide.confidence == 'low'
    assert any('stiffened-panel-wider-than-long' in reason for reason in wide.confidence_reasons)
    # Length / spacing 0.44 was not marked; review round 5 found 3.1 % at 0.5.
    square = S.solve_s3_panel(s3(3400, 3400, 22, stiffener, sx=40, sy=40))
    assert square.valid and not any('wider-than-long' in reason for reason in square.confidence_reasons)


# B5 -- unequal axial end stresses of the same sign ----------------------------------------------------------------------
def flat_panel(sx1, sx2, sy=0.0, tau=0.0, p=0.0):
    '''FlatStru panel 3000 x 600 x 10 with T 250 x 10 + 100 x 15, SemiAnalytical method.'''
    from anybuckling import FlatStru
    panel = FlatStru('Flat plate, stiffened')
    panel.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
    panel.set_plate_geometry(spacing=600, thickness=10, span=3000)
    panel.set_stresses(pressure=p, sigma_x1=sx1, sigma_x2=sx2, sigma_y1=sy, sigma_y2=sy, tau_xy=tau)
    panel.set_stiffener(hw=250, tw=10, bf=100, tf=15, stf_type='T', spacing=600)
    panel.set_fixation_parameters()
    panel.set_buckling_parameters(calculation_method='SemiAnalytical S3/U3', buckling_acceptance='ultimate',
                                  stiffened_plate_effective_aginst_sigy=True)
    return panel.get_buckling_results()


@pytest.mark.parametrize('ends', [(-170, -10), (-10, -170)])
def test_b5_the_less_stressed_end_can_govern_the_yield_check(ends):
    '''sy = -340: von Mises at the end with sx = -10 is larger than at the end with sx = -170 (Astra H01).
    The plate has the strain of the stiffener, A_s / A = 4000 / 10000: its sigma_x is -10 - 0.3 x 340 x 0.4 = -50.8.'''
    exact = math.sqrt(50.8 ** 2 - 50.8 * 340 + 340 ** 2) / 355 * 1.15
    result = flat_panel(*ends, sy=-340)
    assert result['ultimate UF'] >= exact * (1 - 1e-3)


@pytest.mark.parametrize('sx1, sx2, sy, tau', [(170, 40, 60, 20), (-170, -40, -200, 0), (120, 0, 0, 60)])
def test_b5_result_is_the_envelope_of_the_two_ends(sx1, sx2, sy, tau):
    both = flat_panel(sx1, sx2, sy, tau)
    ends = [flat_panel(sx, sx, sy, tau) for sx in (sx1, sx2)]
    for key in ('ultimate UF raw', 'buckling UF raw'):
        assert both[key] == pytest.approx(max(end[key] for end in ends), rel=1e-12)

    assert flat_panel(sx2, sx1, sy, tau)['ultimate UF raw'] == both['ultimate UF raw']


@pytest.mark.parametrize('sx1, sx2', [(100, 0), (-100, 0), (100, 1), (-100, -1)])
def test_b5_an_almost_unloaded_end_does_not_invalidate_the_panel(sx1, sx2):
    both, governing = flat_panel(sx1, sx2), flat_panel(sx1, sx1)
    assert both['valid prediction'] == 1
    assert both['ultimate UF raw'] == pytest.approx(governing['ultimate UF raw'], rel=1e-12)
    assert both['buckling UF raw'] == pytest.approx(governing['buckling UF raw'], rel=1e-12)


# B7 -- flange outstand buckling -----------------------------------------------------------------------------------------
@pytest.mark.parametrize('stf, outstand', [(('Angle', 300, 12, 400, 10), 400), (('T-bar', 300, 12, 400, 10), 200)])
def test_b7_flange_outstand_buckling_is_an_elastic_candidate(stf, outstand):
    '''Long plate strip with one free edge, k = 0.425; flange outstand b_f/2 (T) or b_f (angle).'''
    critical = 0.425 * math.pi ** 2 * E / (12 * (1 - NU ** 2)) * (10 / outstand) ** 2
    result = S.solve_s3_panel(s3(3000, 700, 14, stf, sx=180))
    assert result.elastic_buckling_usage_factor == pytest.approx(180 / critical, rel=1e-3)
    # a buckled outstand leaves the stiffener without a flange: no reserve in the stiffener-induced limit state
    assert result.ultimate_usage_factor >= 180 / critical * (1 - 1e-3)


def test_b7_a_flange_in_tension_does_not_buckle():
    result = S.solve_s3_panel(s3(3000, 700, 14, ('Angle', 300, 12, 400, 10), sx=-180))
    assert result.ultimate_usage_factor == pytest.approx(180 / 355, rel=0.02)


# A2 / U4 / B9 -- sniped stiffeners ---------------------------------------------------------------------------------------
SNIPED = [
    ((3500, 800, 10), ('T-bar', 200, 12, 250, 20)),
    ((3000, 600, 10), ('T-bar', 250, 10, 100, 15)),
    ((2400, 700, 16), ('Flatbar', 200, 16, 0, 0)),
    ((4000, 650, 14), ('Angle', 300, 11, 100, 16)),
]


def beam_column_usage_factor(panel):
    '''First yield of the simply supported stiffener with its plate flange, axial force entering at the plate mid-plane.

    Secant formula: M(L/2) = N e S + (q L^2 / 8) 2 |S - 1| / u^2 +- N w0 / (1 - N / N_E), u = pi/2 sqrt(|N| / N_E),
    S = sec(u) in compression and sech(u) in tension, q = p s on the plate side, w0 = L / 1000; plate compression
    positive.  At the ends the plate alone carries N.'''
    sec_ = section(panel)
    length, sigma = panel.length, panel.axial_stress
    euler = math.pi ** 2 * E * sec_.inertia / length ** 2

    def ratio(factor):
        force = factor * sigma * sec_.area
        if force >= euler:
            return math.inf
        moments = [force * sec_.z]
        for load in (0.0, panel.pressure * panel.stiffener_spacing):
            u = 0.5 * math.pi * math.sqrt(abs(force) / euler)
            sec = 1 / math.cos(u) if force > 0 else 1 / math.cosh(u)
            bow = force * length / 1000 / (1 - force / euler)
            middle = force * sec_.z * sec + load * length ** 2 / 8 * (2 * abs(sec - 1) / u ** 2 if u > 1e-4 else 1)
            moments += [middle + bow, middle - bow]
        stress = force / sec_.area
        worst = max(max(abs(stress + m * sec_.bottom / sec_.inertia), abs(stress - m * sec_.top / sec_.inertia))
                    for m in moments)
        return max(worst, abs(force) / sec_.plate) / panel.yield_stress_plate

    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ratio(mid) < 1 else (lo, mid)
    return 1 / lo


@pytest.mark.parametrize('geometry, stf', SNIPED)
@pytest.mark.parametrize('sx', [-240, -100, 100, 180])
@pytest.mark.parametrize('p', [0.0, 0.05])
def test_a2_sniped_stiffener_is_not_below_the_eccentric_beam_column(geometry, stf, sx, p):
    panel = s3(*geometry, stf, sx=sx, p=p, end='Sniped')
    result = S.solve_s3_panel(panel)
    assert result.valid
    assert result.ultimate_usage_factor >= beam_column_usage_factor(panel) * (1 - 5e-3)


@pytest.mark.parametrize('geometry, stf', SNIPED)
@pytest.mark.parametrize('p', [0.0, 0.05])
def test_b9_sniped_stiffener_in_tension_is_the_eccentric_beam(geometry, stf, p):
    '''No buckling: the usage factor is the first yield of the section, neither lower nor higher.'''
    panel = s3(*geometry, stf, sx=-200, p=p, end='Sniped')
    assert S.solve_s3_panel(panel).ultimate_usage_factor == pytest.approx(beam_column_usage_factor(panel), rel=5e-3)


@pytest.mark.parametrize('sx, sy, tau', [(-200, 0, 0), (-150, 120, 0), (-150, 0, 90), (120, -120, 40), (90, 30, 60)])
def test_a2_plate_alone_carries_the_axial_force_at_the_snipe(sx, sy, tau):
    panel = s3(3000, 600, 14, ('T-bar', 250, 10, 100, 15), sx=sx, sy=sy, tau=tau, end='Sniped')
    sec_ = section(panel)
    plate = sx * sec_.area / sec_.plate
    exact = math.sqrt(plate ** 2 - plate * sy + sy ** 2 + 3 * tau ** 2) / 355
    assert S.solve_s3_panel(panel).ultimate_usage_factor >= exact * (1 - 2e-3)


@pytest.mark.parametrize('geometry, stf', SNIPED)
@pytest.mark.parametrize('sx', [-150, 60, 120])
def test_u4_pressure_never_lowers_the_usage_factor_of_a_sniped_panel(geometry, stf, sx):
    factors = [S.solve_s3_panel(s3(*geometry, stf, sx=sx, p=p, end='Sniped')).ultimate_usage_factor
               for p in (0.0, 0.02, 0.04, 0.06)]
    assert all(b >= a * (1 - 3e-3) for a, b in zip(factors, factors[1:]))


def test_a2_plate_membrane_action_does_not_relieve_the_beam_column():
    '''Pressure stretches the plate field; that must not bring the stiffener below its beam-column solution.'''
    panel = s3(4500, 840, 21, ('T-bar', 174, 9.3, 195, 16.6), fy=235, sx=79, p=0.038, end='Sniped')
    assert S.solve_s3_panel(panel).ultimate_usage_factor >= beam_column_usage_factor(panel) * (1 - 2e-3)


# Review round 1 of 2026-12-27 ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize('panel, reference, basis', [
    # First yield of an independent energy minimisation with the given half-waves (review of 588c78b).
    (s3(4120, 738, 13, ('Angle', 238, 11, 238, 26), fy=325, sx=16.8, sy=84.8, tau=38.8), 1.022283, (13, 2)),
    (s3(4911.919547136329, 632.6175532400342, 5.270820570211069,
        ('T-bar', 214.75840551508372, 9.62027875447307, 375.8730046972029, 21.244786421153485), fy=390,
        # 3.49494 was the yield beyond a limit point at 1 / 3.7571 with the imperfection (2,1), see test_s1_row_912.
        # The imperfection (1,1), within 1 % of the lowest elastic factor, yields at 1 / 4.0046.
        sx=218.8561719468798, sy=103.86666529140159, tau=20.02036437141193), 3.992647, (25, 4)),
    (s3(4118.3616764732315, 737.9833270617548, 12.965910476567755,
        ('Angle', 237.8705266374554, 10.946652293553255, 237.8705266374554, 25.98457173980806),
        sx=41.95812130249663, sy=211.8531972426081, tau=97.09424901935166), 2.516174, (13, 2)),
])
@pytest.mark.parametrize('step', [0.005, 0.05, 0.5])
def test_r1_unstable_equilibria_are_not_accepted(panel, reference, basis, step):
    long, short = [tuple(range(1, count + 1)) for count in basis]
    result = solve(panel, initial_load_step=step, auto_mode_count=False, longitudinal_modes=long,
                   transverse_modes=short)
    assert result.ultimate_usage_factor == pytest.approx(reference, rel=1e-3)


def random_panels(count, seed):
    import random
    r = random.Random(seed)
    for i in range(count):
        fy = r.choice([235.0, 355.0])
        spacing = r.uniform(500, 900)
        t = spacing / r.uniform(25, 70)
        sx, sy, tau = [r.choice([0, 1, 1]) * r.uniform(-0.6, 0.6) * fy for _ in range(3)]
        if max(abs(sx), abs(sy), abs(tau)) < 0.1 * fy:
            sx = 0.4 * fy
        if i % 3 == 0:
            yield u3(spacing * r.uniform(1, 4), spacing, t, fy=fy, sx=sx, sy=sy, tau=tau)
        else:
            tw = r.uniform(8, 16)
            stf = (r.choice(['T-bar', 'Angle']), tw * r.uniform(15, 40), tw, r.uniform(140, 220), r.uniform(12, 30))
            yield s3(r.uniform(1800, 3500), spacing, t, stf, fy=fy, sx=sx, sy=sy, tau=tau,
                     end='Sniped' if i % 3 == 1 else 'Cont')


def scale_loads(panel, factor):
    return replace(panel, **{name: factor * getattr(panel, name) for name in vars(panel)
                             if name.startswith(('axial_stress', 'transverse_stress', 'shear_stress'))})


def solve(panel, **config):
    solver = S.solve_u3_panel if isinstance(panel, S.U3PanelInput) else S.solve_s3_panel
    return solver(panel, S.S3SolverConfig(**config))


def test_r1_result_does_not_depend_on_the_load_step_or_the_load_level():
    '''The capacity is a property of the panel and the load ratio.'''
    for panel in random_panels(300, 1):
        factors = [solve(panel).ultimate_usage_factor, solve(panel, initial_load_step=0.5).ultimate_usage_factor,
                   solve(scale_loads(panel, 3.0), initial_load_step=0.005).ultimate_usage_factor / 3.0]
        assert max(factors) <= min(factors) * (1 + 1e-3), (panel, factors)


def end_section_stresses(panel):
    '''Stresses at the intact end section of a sniped stiffener: web root, plate surfaces (MPa, no pressure, no bow).'''
    sec_ = section(panel)
    moment = panel.axial_stress * sec_.area * sec_.z
    return {name: panel.axial_stress + moment * (sec_.z - y) / sec_.inertia
            for name, y in (('root', 0.5 * panel.plate_thickness), ('outer', -0.5 * panel.plate_thickness))}


@pytest.mark.parametrize('sx', [-190, 190])
def test_r2_web_root_of_a_sniped_stiffener_yields_at_the_end_section(sx):
    panel = replace(s3(2500, 600, 18, ('T-bar', 200, 12, 150, 16), sx=sx, end='Sniped'), yield_stress_stiffener=235)
    root = end_section_stresses(panel)['root']
    assert abs(root) == pytest.approx(245.299, abs=1e-3)
    result = S.solve_s3_panel(panel)
    assert result.ultimate_usage_factor >= abs(root) / 235 * (1 - 1e-3)
    if sx < 0:
        assert result.ultimate_usage_factor <= abs(root) / 235 * 1.05


def test_r3_sniped_plate_surface_combines_bending_with_transverse_and_shear_stress():
    panel = s3(1800, 600, 24, ('Flatbar', 140, 16, 0, 0), sx=-247, sy=80, tau=45, end='Sniped')
    outer = end_section_stresses(panel)['outer']
    exact = math.sqrt(outer ** 2 - outer * 80 + 80 ** 2 + 3 * 45 ** 2) / 355
    assert exact == pytest.approx(1.020991, abs=1e-5)
    assert S.solve_s3_panel(panel).ultimate_usage_factor >= exact * (1 - 1e-3)


def test_r3_sniped_plate_surface_on_the_stiffener_side_is_checked():
    # sy < 0 with sx > 0: the surface with the larger axial stress governs, whichever side it is on
    panel = s3(1200, 600, 24, ('Flatbar', 140, 16, 0, 0), sx=-150, sy=-300, end='Sniped')
    root = end_section_stresses(panel)['root']
    exact = math.sqrt(root ** 2 + root * 300 + 300 ** 2) / 355
    assert S.solve_s3_panel(panel).ultimate_usage_factor >= exact * (1 - 1e-3)


def beam_column_moments(panel, side, factor=1.0):
    '''Midspan moments N e, pressure and bow of the sniped stiffener (plate compression positive).  N compresses:
    sec, tension: sech; both from EI w'' + N w = -M0(x) with hinged ends.'''
    sec_ = section(panel)
    force = factor * panel.axial_stress * sec_.area
    euler = math.pi ** 2 * E * sec_.inertia / panel.length ** 2
    u = 0.5 * math.pi * math.sqrt(abs(force) / euler)
    first_order = side * panel.pressure * panel.stiffener_spacing * panel.length ** 2 / 8
    if u < 1e-6:
        return 0.0, first_order, 0.0
    sec = 1 / math.cos(u) if force > 0 else 1 / math.cosh(u)
    lateral = first_order * 2 * (sec - 1) / u ** 2 * (1 if force > 0 else -1)
    return force * sec_.z * sec, lateral, force * panel.length / 1000 / (1 - force / euler)


SNIPED_TENSION = s3(3000, 600, 14, ('T-bar', 250, 10, 100, 15), sx=-225, p=0.16, end='Sniped')


def test_r4_pressure_on_the_stiffener_side_adds_to_the_eccentricity_in_tension():
    sec_ = section(SNIPED_TENSION)
    moments = beam_column_moments(SNIPED_TENSION, -1)
    assert moments == pytest.approx([-144.944e6, -97.751e6, -7.597e6], rel=1e-3)
    exact = abs(-225 - sum(moments) * sec_.top / sec_.inertia) / 355  # at the applied load, stiffener edge
    exact = max(exact, abs(-225 + sum(moments) * sec_.bottom / sec_.inertia) / 355)
    results = {side: S.solve_s3_panel(replace(SNIPED_TENSION, pressure_side=side)).ultimate_usage_factor
               for side in ('plate', 'stiffener', 'both')}
    # UF as load factor from the review (independent beam-column); above 1 the section is overloaded as applied
    assert exact > 1
    assert results['stiffener'] >= 1.027522 * (1 - 1e-3)
    assert results['plate'] < results['stiffener']
    assert results['both'] == max(results.values())


def test_r4_pressure_side_is_validated_and_does_not_change_continuous_panels():
    assert not S.solve_s3_panel(replace(SNIPED_TENSION, pressure_side='top')).valid
    panel = replace(SNIPED_TENSION, stiffener_boundary='Cont')
    assert len({S.solve_s3_panel(replace(panel, pressure_side=side)).ultimate_usage_factor
                for side in ('plate', 'stiffener', 'both')}) == 1


def sniped_flat_panel(side):
    from anybuckling import FlatStru
    panel = FlatStru('Flat plate, stiffened')
    panel.set_material(mat_yield=355, emodule=210000, material_factor=1.0, poisson=0.3)
    panel.set_plate_geometry(spacing=600, thickness=14, span=3000)
    panel.set_stresses(pressure=0.16, sigma_x1=-225, sigma_x2=-225, sigma_y1=0, sigma_y2=0, tau_xy=0)
    panel.set_stiffener(hw=250, tw=10, bf=100, tf=15, stf_type='T', spacing=600)
    panel.set_fixation_parameters()
    panel.set_buckling_parameters(calculation_method='SemiAnalytical S3/U3', buckling_acceptance='ultimate',
                                  stiffener_support='Sniped', **({} if side is None else {'pressure_side': side}))
    return panel.get_buckling_results()['ultimate UF raw']


def test_r4_flat_panel_passes_the_pressure_side():
    direct = {side: S.solve_s3_panel(replace(SNIPED_TENSION, pressure_side=side)).ultimate_usage_factor
              for side in ('plate', 'stiffener')}
    assert sniped_flat_panel('plate side') == pytest.approx(direct['plate'], rel=1e-9)
    assert sniped_flat_panel('stiffener side') == pytest.approx(direct['stiffener'], rel=1e-9)
    assert sniped_flat_panel('both sides') == sniped_flat_panel(None) == sniped_flat_panel('stiffener side')


def test_r5_shear_at_slenderness_140_matches_the_converged_reference():
    '''Independent Gauss-integrated energy solution with 16 x 7 half-waves: 1.043128, and more half-waves raise it:
    1.068953 with 30 x 15 (reference_path.plate_yield_load, review round 4).'''
    result = S.solve_u3_panel(u3(2400, 800, 800 / 140, tau=120))
    assert 1.068953 * (1 - 5e-3) <= result.ultimate_usage_factor <= 1.068953 * (1 + 2e-3)


def scale_size(panel, factor):
    names = ('length', 'width', 'stiffener_spacing', 'plate_thickness', 'stiffener_height', 'web_thickness',
             'flange_width', 'flange_thickness')
    return replace(panel, **{name: factor * getattr(panel, name) for name in names if name in panel.__dict__})


@pytest.mark.parametrize('slenderness', [50, 80, 110, 140, 200])
@pytest.mark.parametrize('load', [dict(tau=120), dict(sx=100, sy=50), dict(sx=100, tau=70)])
def test_r5_result_does_not_jump_when_the_dimensions_are_scaled(slenderness, load):
    for panel in (u3(1600, 800, 800 / slenderness, **load),
                  s3(1600, 800, 800 / slenderness, ('T-bar', 350, 14, 180, 20), **load)):
        factors = [solve(scale_size(panel, f)).ultimate_usage_factor for f in (1, 0.69, 1.63, 1 / 3)]
        assert None not in factors
        assert max(factors) <= min(factors) * 1.005


@pytest.mark.parametrize('slenderness', [50, 80, 110, 140, 27, 45, 52, 70, 90, 115])
def test_r5_change_of_basis_is_small(slenderness):
    for load in (dict(tau=120), dict(sx=100, sy=50), dict(sx=100, tau=70), dict(sy=100)):
        below, above = [solve(u3(1600, 800, 800 / (slenderness * f), **load)).ultimate_usage_factor
                        for f in (1 - 1e-6, 1 + 1e-6)]
        assert above == pytest.approx(below, rel=5e-3)


@pytest.mark.parametrize('stf, sx', [(('T-bar', 300, 14, 250, 20), 1.0), (('T-bar', 300, 14, 250, 20), -1.0),
                                     (('Flatbar', 180, 13, 0, 0), -1.0)])
@pytest.mark.parametrize('end', ['Cont', 'Sniped'])
def test_r6_small_loads_give_the_same_capacity(stf, sx, end):
    '''The usage factor is proportional to the applied load; it is not replaced by the elastic capacity.'''
    factors = [solve(s3(3000, 600, 14, stf, sx=load * sx, end=end)).ultimate_usage_factor / load
               for load in (0.01, 1.0, 100.0)]
    assert max(factors) <= min(factors) * (1 + 2e-3)
    if end == 'Sniped':
        panel = s3(3000, 600, 14, stf, sx=sx, end=end)
        assert factors[1] >= section(panel).area / section(panel).plate / 355 * (1 - 1e-3)


def test_r6_small_loads_on_an_unstiffened_plate():
    factors = [solve(u3(2000, 700, 12, sx=load)).ultimate_usage_factor / load for load in (0.01, 1.0, 100.0)]
    assert max(factors) <= min(factors) * (1 + 2e-3)
@pytest.mark.parametrize('panel', [u3(5000, 1000, 5, tau=100, p=0.005)])
def test_r8_pressure_preload_finds_the_stable_state(panel):
    result = solve(panel)
    assert result.valid
    without = solve(replace(panel, pressure=0.0)).ultimate_usage_factor
    assert result.ultimate_usage_factor >= 0.9 * without


def final_moments(panel):
    '''Moments of the last computed state and the load factor of that state (from the end moment N e).'''
    moments = solve(panel).diagnostics['final_yield_utilization']['sniped_stiffener']['moments']
    sec_ = section(panel)
    return moments, moments['end'] / (panel.axial_stress * sec_.area * sec_.z) if panel.axial_stress else None


@pytest.mark.parametrize('load', [dict(tau=70), dict(sy=40), dict(sy=-60, tau=-50)])
def test_r7_moments_are_not_amplified_without_axial_force(load):
    moments, _ = final_moments(s3(4000, 800, 14, ('Flatbar', 130, 10, 0, 0), sx=0, p=0.01, end='Sniped', **load))
    assert moments['pressure_midspan'] == pytest.approx(0.01 * 800 * 4000 ** 2 / 8, rel=1e-9)  # 16 kNm
    assert moments['bow_midspan'] == 0


@pytest.mark.parametrize('sx', [-225, -60, 60])
def test_r7_moments_follow_the_signed_axial_force(sx):
    length, t, p = (3000, 14, 0.16) if sx < 0 else (6000, 22, 0.02)
    panel = s3(length, 600, t, ('T-bar', 250, 10, 100, 15), sx=sx, p=p, end='Sniped')  # compressed: the column buckles before the plate
    moments, factor = final_moments(panel)
    expected = beam_column_moments(panel, 1, factor)
    assert [moments[name] for name in ('eccentric_midspan', 'pressure_midspan', 'bow_midspan')] == pytest.approx(
        expected, rel=1e-4)


def test_r7_sniped_moments_are_continuous_through_zero_axial_force():
    factors = [solve(s3(4000, 800, 14, ('Flatbar', 130, 10, 0, 0), sx=sx, tau=70, p=0.01, end='Sniped')
                     ).ultimate_usage_factor for sx in (-1e-3, 0, 1e-3)]
    assert max(factors) <= min(factors) * 1.001


@pytest.mark.parametrize('sx', [-150, 150])
def test_r9_flange_outstand_of_a_sniped_stiffener_uses_the_end_section_stress(sx):
    panel = s3(3000, 700, 14, ('Angle', 400, 16, 300, 7), sx=sx, end='Sniped')
    sec_ = section(panel)
    force = sx * sec_.area
    stress = force / sec_.area - force * sec_.z * (sec_.top - 3.5) / sec_.inertia
    critical = 0.425 * math.pi ** 2 * E / (12 * (1 - 0.3 ** 2)) * (7 / 300) ** 2
    result = S.solve_s3_panel(panel)
    families = result.diagnostics['buckling']['modeled_failure_families']
    if sx < 0:
        assert (stress, critical) == pytest.approx((61.056, 43.918), abs=0.02)
        assert result.elastic_buckling_usage_factor >= stress / critical * (1 - 1e-6) >= 1.39
        assert families['flange-local']['critical_factor'] == pytest.approx(critical / stress, rel=1e-6)
    else:
        assert stress < 0 and 'flange-local' not in families  # the eccentricity stretches the flange


def test_r10_solver_config_takes_keywords_only():
    '''New options must not shift the meaning of positional values.'''
    with pytest.raises(TypeError):
        S.S3SolverConfig((1, 2, 3))
    assert S.S3SolverConfig(longitudinal_modes=(1, 2)).longitudinal_modes == (1, 2)


STOCKY = dict(geometry=(2400, 600, 25), stf=('T-bar', 250, 14, 120, 20))


@pytest.mark.parametrize('load, plate_stress', [(dict(tau=100), 100 * 3 ** 0.5), (dict(sy=-150), 150),
                                                (dict(sy=-150, tau=60), math.sqrt(150 ** 2 + 3 * 60 ** 2))])
def test_r11_sniped_transverse_and_shear_stress_follow_the_puls_convention(load, plate_stress):
    '''With 'puls' times A / A_plate in the ultimate usage factor (stocky plate: yield); default since 2026-12-29: as applied.'''
    panel = s3(*STOCKY['geometry'], STOCKY['stf'], sx=0, end='Sniped', **load)
    factor = section(panel).area / section(panel).plate
    assert factor == pytest.approx(1 + (250 * 14 + 120 * 20) / (600 * 25))
    puls, mechanical = solve(panel, sniped_stress_convention='puls'), solve(panel)
    # the initial deflection of the plate adds a little to the uniform stress state
    assert 1 - 1e-3 <= puls.ultimate_usage_factor / (factor * plate_stress / 355) <= 1.01
    assert 1 - 1e-3 <= mechanical.ultimate_usage_factor / (plate_stress / 355) <= 1.01
    assert puls.elastic_buckling_usage_factor == mechanical.elastic_buckling_usage_factor  # not in PULS either
    for result, name in ((puls, 'puls'), (mechanical, 'mechanical')):
        assert result.diagnostics['sniped_stress_convention']['convention'] == name
        assert any(f'{name} convention' in note.lower() for note in result.covered_domain_notes)


def test_r11_axial_stress_pressure_and_continuous_panels_are_not_scaled():
    for panel in (s3(*STOCKY['geometry'], STOCKY['stf'], sx=-150, p=0.05, end='Sniped'),
                  s3(*STOCKY['geometry'], STOCKY['stf'], sx=100, sy=60, tau=70, p=0.05)):
        assert (solve(panel).ultimate_usage_factor
                == solve(panel, sniped_stress_convention='puls').ultimate_usage_factor)


@pytest.mark.parametrize('call', [
    lambda path: S.benchmark_csv('x.csv'), lambda path: S.benchmark_ship_section('x'), lambda path: S.benchmark_ship_sections(['x']),
    lambda path: S.run_full_csv_verification('x.csv', path, None),
    lambda path: S.run_verification_suite(path, None),
    lambda path: S.main(['benchmark']), lambda path: S.main(['ship-section', '--input', 'x']),
    lambda path: S.write_ship_section_comparison_csv(['x'], path / 'x.csv'),
])
def test_r11_comparisons_with_puls_keep_its_stresses(monkeypatch, tmp_path, call):
    class Seen(Exception):
        pass

    def seen(rows, config, *args, **settings):
        raise Seen(config.sniped_stress_convention)

    monkeypatch.setattr(S, '_benchmark_rows', seen)
    monkeypatch.setattr(S, 'select_csv_sample_indices', lambda *args, **settings: SimpleNamespace(row_indices=None, manifest={}))
    monkeypatch.setattr(S, 'solve_s3_panel', lambda panel, config: seen(None, config))
    monkeypatch.setattr(S, 'iter_ship_section_file_rows', lambda *args, **settings: iter([(0, {})]))
    monkeypatch.setattr(S, 'row_to_s3_input', lambda row: None)
    monkeypatch.setattr(S, 'iter_csv_rows', lambda *args, **settings: iter([(0, {})]))
    with pytest.raises(Seen, match='^puls$'):
        call(tmp_path)


def test_r11_unknown_convention_is_refused():
    result = solve(s3(*STOCKY['geometry'], STOCKY['stf'], sx=100, end='Sniped'), sniped_stress_convention='x')
    assert not result.valid and result.invalid_reason == 'unsupported-sniped-stress-convention'


def test_r11_convention_is_set_through_the_puls_parameters():
    from anybuckling import FlatStru
    panel = FlatStru('Flat plate, stiffened')
    panel.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
    panel.set_plate_geometry(spacing=600, thickness=25, span=2400)
    panel.set_stresses(pressure=0.02, sigma_x1=0, sigma_x2=0, sigma_y1=0, sigma_y2=0, tau_xy=100)
    panel.set_stiffener(hw=250, tw=14, bf=120, tf=20, stf_type='T', spacing=600)
    panel.set_fixation_parameters()
    panel.set_buckling_parameters(calculation_method='SemiAnalytical S3/U3', buckling_acceptance='ultimate')

    def usage():
        result = panel.get_buckling_results()
        cache = {}
        vector = S.predict_anystructure_uf_with_acceptance(panel._FlatStructure, 20, selected_method='ultimate',
                                                           cache=cache)
        assert vector[1] == pytest.approx(result['ultimate UF raw'], rel=1e-9)
        return result['sniped stress convention'], result['ultimate UF raw'], result['ultimate UF']

    panel.set_puls_parameters(stiffener_end='Continuous')
    assert usage()[0] is None
    panel.set_puls_parameters(stiffener_end='Sniped')
    mechanical = usage()
    assert mechanical[0] == 'mechanical'
    panel.set_puls_parameters(sniped_stress_convention='puls')
    puls = usage()
    assert puls[0] == 'puls'
    assert puls[1] > 1.2 * mechanical[1] and puls[2] > 1.2 * mechanical[2]
    panel.set_puls_parameters(puls_boundary='Int')  # omitted: kept
    assert usage() == puls
    panel.set_puls_parameters(sniped_stress_convention=None)  # explicit None: default
    assert usage() == mechanical
    with pytest.raises(AssertionError):
        panel.set_puls_parameters(sniped_stress_convention='other')


def test_r1_the_load_path_does_not_jump_to_another_buckled_shape():
    '''Newton sometimes landed on a minimum beyond an energy barrier: 0.7287 for some of these, 0.613 for the others.'''
    factors = [solve(s3(2400, 800, 800 / 140 / (1 + change), ('T-bar', 350, 14, 180, 20), sx=100)
                     ).ultimate_usage_factor for change in (-3e-4, 0, 1e-6, 1e-5, 3e-4)]
    assert max(factors) <= min(factors) * 1.002
    # 23 x 13 half-waves of both parities give 0.6137
    assert factors[1] == pytest.approx(0.6137, rel=5e-3)


# Review round 2 (specs/sa-r3.md) -------------------------------------------------------------------------------------------
def paths(panel, **config):
    '''Every load path of a panel: (solver result, imperfection), the governing one or not.'''
    config, shared = S.S3SolverConfig(**config), {}
    follow = S._solve_u3_path if isinstance(panel, S.U3PanelInput) else S._solve_s3_path
    first = follow(panel, config, shared, None, None)
    assert first.valid, first.invalid_reason
    for imperfection in shared['candidates']:
        result = follow(panel, config, shared, imperfection, None)
        assert result.valid, result.invalid_reason
        yield result, reference_path.panel_energy(S, panel, config, imperfection)


FOLDS = [
    # Review: displacement-controlled continuation of the same energy, limit point at 0.762890 (15 x 9: 0.762812).
    (s3(2000, 800, 800 / 110, ('T-bar', 350, 14, 180, 20), sx=120, p=.075), 1.31080),
    # Row 776 of the random comparison: limit point at 1.210942, was 0.4194.
    (s3(4285.705159147585, 766.8980758680364, 4.179399405845645,
        ('T-bar', 354.3633381026013, 13.212282698485538, 742.418227568182, 29.028666473789198), fy=390.0,
        sx=-54.49181012662849, sy=-36.10953575335216, tau=37.62290328190947, p=0.0358565340557722), 0.8258),
]


@pytest.mark.parametrize('panel, reference', FOLDS)
@pytest.mark.parametrize('step', [0.005, 0.05, 0.5])
def test_s1_the_first_limit_point_ends_the_load_path(panel, reference, step):
    result = solve(panel, initial_load_step=step)
    assert result.ultimate_usage_factor == pytest.approx(reference, rel=1e-4)
    loss = result.diagnostics['continuation_stability_loss']
    assert loss['type'] == 'limit-point' and result.confidence == 'low'


def test_s1_reference_energy_is_consistent():
    '''Gradient and Hessian of the independent energy against finite differences.'''
    panel = replace(FOLDS[0][0], shear_stress=30.0)
    _, energy = next(paths(panel, auto_mode_count=False))
    r = np.random.default_rng(0)
    q, d = [r.normal(size=len(energy.linear)) * 2e3 / np.sqrt(energy.linear) for _ in range(2)]
    load, h = 1.7 * energy.kink, 1e-4
    gradient, hessian, rate = energy.derivatives(q, load)
    assert (energy.energy(q + h * d, load) - energy.energy(q - h * d, load)) / 2 / h == pytest.approx(gradient @ d, rel=1e-6)
    differences = [(energy.derivatives(q + h * d, load)[0] - energy.derivatives(q - h * d, load)[0]) / 2 / h - hessian @ d,
                   (energy.derivatives(q, load + h)[0] - energy.derivatives(q, load - h)[0]) / 2 / h - rate]
    for difference, value in zip(differences, (hessian @ d, rate)):
        assert np.abs(difference).max() <= 1e-6 * np.abs(value).max()


def test_s1_row_912():
    '''Imperfection (2,1): the load path ends at the limit point of the independent energy (was yield at 1 / 3.49494).'''
    panel = s3(4911.919547136329, 632.6175532400342, 5.270820570211069,
               ('T-bar', 214.75840551508372, 9.62027875447307, 375.8730046972029, 21.244786421153485), fy=390,
               sx=218.8561719468798, sy=103.86666529140159, tau=20.02036437141193)
    basis = dict(auto_mode_count=False, longitudinal_modes=tuple(range(1, 26)), transverse_modes=(1, 2, 3, 4))
    result, energy = next(paths(panel, **basis))
    assert result.diagnostics['plate_imperfection']['largest_mode'] == 'local:2,1'
    assert 1 / result.ultimate_usage_factor == pytest.approx(reference_path.first_singular_load(energy, 0.3), rel=1e-4)


def slender_panels(count, seed):
    import random
    r = random.Random(seed)
    for i in range(count):
        b = r.uniform(500, 900)
        t = b / r.uniform(60, 160)
        sx, sy, tau = [r.choice([0, 1, 1]) * r.uniform(-.3, 1) * f for f in (250, 170, 140)]
        if max(sx, sy, abs(tau)) < 20:
            sx = 140
        p = r.choice([0, 1]) * r.uniform(.1, .6) * 2 * (t / b) ** 2 * 355
        load = dict(sx=sx, sy=sy, sy2=sy * r.choice([1, .5]), tau=tau, p=p)
        if i % 3 == 0:
            yield u3(b * r.uniform(1, 3), b, t, **load)
        else:
            stf = (r.choice(['T-bar', 'Angle']), r.uniform(200, 400), r.uniform(9, 14), r.uniform(100, 200), r.uniform(12, 25))
            yield s3(min(3 * b, r.uniform(1500, 3000)), b, t, stf, end='Sniped' if i % 3 == 1 else 'Cont', **load)


def check_against_follower(panel, disturbance=1e-5, steps=(250,), **config):
    '''
    No capacity beyond the first singular point of the independent path, and no stability loss without one.

    A plate without stiffeners goes over into another form there and fails when it yields: then the independent path has its first
    singular point at the first change of form, and the independent plate, which slides down to a state of lower energy, yields at
    the capacity.  With the stresses at the points of the solver: they are few with the small bases here, see
    test_capacity_after_a_change_of_form_with_dense_stresses for the usual ones.
    '''
    lost = 0
    for result, energy in paths(panel, **config):
        capacity = result.diagnostics['yield_capacity_factor']
        loss = result.diagnostics['continuation_stability_loss']
        changes = result.diagnostics.get('changes_of_buckled_form') or ()
        assert not changes or isinstance(panel, S.U3PanelInput)
        first = changes[0] if changes else capacity
        if loss is None and not changes:
            assert reference_path.first_singular_load(energy, 0.998 * capacity, disturbance=disturbance) is None, panel
        else:
            lost += 1
            singular = reference_path.first_singular_load(energy, 1.02 * first, disturbance=disturbance)
            assert singular == pytest.approx(first, rel=2e-3), panel
            if isinstance(panel, S.U3PanelInput):
                solver = S.S3SolverConfig(**config)
                field = S._plate_membrane_field(panel, S.build_u3_ritz_modes(panel, solver, energy.q0), solver, None)
                points = np.unique(field.grid_x_fractions), np.unique(field.grid_y_fractions)
                yields = [reference_path.yield_load_through_changes_of_form(energy, panel, 1.02 * capacity, count, points)
                          for count in steps]
                assert min((load for load in yields if load), default=math.inf) == pytest.approx(capacity, rel=1e-3), panel
    return lost


@pytest.mark.parametrize('load, second, changes', [
    (dict(sx=170, p=0.0197), 170, True),
    # Review: 3.8 % less with a dense grid when the basis is 4 x 3, and then with a change of form.
    (dict(sx=170, sy=12, sy2=0, tau=33, p=0.0197), 140, False)])
def test_capacity_after_a_change_of_form_with_dense_stresses(load, second, changes):
    panel = replace(u3(2400, 800, 6.667, **load), axial_stress_2=second)
    result, energy = max(paths(panel), key=lambda path: path[0].ultimate_usage_factor)
    capacity = result.diagnostics['yield_capacity_factor']
    assert bool(result.diagnostics['changes_of_buckled_form']) is changes and result.diagnostics['continuation_stability_loss'] is None
    assert reference_path.yield_load_through_changes_of_form(energy, panel, 1.02 * capacity, 80) == pytest.approx(capacity, rel=1e-3)


def test_s1_no_capacity_beyond_the_first_limit_point():
    '''
    Small basis to keep the time short; the same check with the full basis for 330 panels is in the round 3 report.

    Plates without stiffeners fail when they yield, also after a limit point (owner, 2026-12-30), see check_against_follower.
    '''
    basis = dict(auto_mode_count=False, longitudinal_modes=(1, 2, 3, 4), transverse_modes=(1, 2, 3))
    lost = {S.S3PanelInput: check_against_follower(FOLDS[0][0], **basis), S.U3PanelInput: 0}
    for panel in slender_panels(60, 7):
        lost[type(panel)] += check_against_follower(panel, **basis)
    assert min(lost.values()) >= 1


def test_s2_pressure_does_not_hide_the_governing_imperfection_sign(monkeypatch):
    '''Review: independent energy continuation 0.961635 / 1.016334 for the two signs, both stable up to yield.'''
    panel = s3(3200, 800, 800 / 110, ('T-bar', 300, 14, 160, 20), sx=112, sy=28, tau=56, p=.0556)
    # 1.024528 with 35 x 13 half-waves of the plate (reference_path.plate_yield_load, review round 4) and the nominal sigma_x
    # in the plate; equal axial strain of plate and stiffener multiplies it by 1.027993 / 1.025106 (the same check).
    assert solve(panel).ultimate_usage_factor == pytest.approx(1.027413, rel=1e-3)
    # The review had the 18 x 7 half-waves of the adaptive basis at that time.
    long, short = tuple(range(1, 19)), tuple(range(1, 8))
    monkeypatch.setattr(S, 'plate_mode_tuples', lambda panel, config: (long, short))
    monkeypatch.setattr(S, 'plate_mode_pairs', lambda panel, config: [(m, n) for m in long for n in short], raising=False)
    # Equal axial strain: 1.019706 / 1.016758 and 0.966982 / 0.962238 with reference_path.plate_yield_load.
    assert solve(panel).ultimate_usage_factor == pytest.approx(1.019281, rel=2e-4)
    signs = [result.ultimate_usage_factor for result, _ in paths(panel)][:2]
    assert max(signs) == pytest.approx(1.019281, rel=2e-4)
    assert min(signs) == pytest.approx(0.966376, rel=1e-3)
    assert solve(panel).ultimate_usage_factor == max(signs)


@pytest.mark.parametrize('panel', [
    u3(2400, 800, 10, sx=100, p=0.02), u3(800, 800, 9, sx=100, p=0.03),
    s3(2400, 800, 12, ('T-bar', 300, 12, 150, 20), sy=70, p=0.05)])
def test_s2_both_signs_are_solved_under_pressure(panel):
    solve_all = [result.ultimate_usage_factor for result, _ in paths(panel)]
    assert len(solve_all) >= 2 and min(solve_all) < max(solve_all)
    assert solve(panel).ultimate_usage_factor == pytest.approx(max(solve_all), rel=1e-9)


@pytest.mark.parametrize('scale', [1, 0.69, 1.3])
def test_s3_tied_critical_modes_are_all_solved(scale):
    '''Aspect ratio sqrt(2): (1,1) and (2,1) have the same factor.  Independent Marguerre solution (review, 8 x 5 modes,
    Gauss integration): 0.781170 and 1.077871.  S3 at sqrt(12): 0.883234 and 1.043631.'''
    plate = u3(800 * 2 ** .5, 800, 800 / 85, sx=180)
    assert solve(scale_size(plate, scale)).ultimate_usage_factor == pytest.approx(1.077871, rel=5e-4)
    single, mixed = [], []
    for result, energy in paths(scale_size(plate, scale)):
        (single if np.count_nonzero(np.abs(energy.q0) > 1e-9 * np.abs(energy.q0).max()) == 1 else mixed).append(result.ultimate_usage_factor)
    assert sorted(single) == pytest.approx([0.781170, 1.077871], rel=5e-4)
    assert len(mixed) == 3 and solve(scale_size(plate, scale)).ultimate_usage_factor == max(single + mixed)
    panel = s3(800 * 12 ** .5, 800, 800 / 90, ('T-bar', 350, 14, 180, 20), sx=180)
    assert solve(scale_size(panel, scale)).ultimate_usage_factor == pytest.approx(1.043631, rel=2e-3)


def panels_of_all_kinds(count, seed, highest_slenderness):
    '''Every second panel has two critical modes with exactly the same factor.'''
    import random
    r = random.Random(seed)
    for i in range(count):
        b = r.uniform(500, 900)
        t = b / r.uniform(25, highest_slenderness)
        if i % 2:
            m = r.choice([1, 2, 3])
            length, sx, sy, tau = b * math.sqrt(m * (m + 1)), r.uniform(80, 250), 0.0, 0.0
        else:
            length = b * r.uniform(1, 4)
            sx, sy, tau = [r.choice([0, 1, 1]) * r.uniform(-.6, 1) * f for f in (250, 150, 140)]
            sx = sx if sx or sy or tau else 150.0
        load = dict(sx=sx, sy=sy, tau=tau, p=r.choice([0, 0, 1]) * r.uniform(.02, .4) * 2 * (t / b) ** 2 * 355)
        kind = r.choice(['plate', 'T-bar', 'Angle', 'Flatbar', 'L-bulb'])
        if kind == 'plate':
            yield u3(length, b, t, **load)
        else:
            stf = {'Flatbar': ('Flatbar', r.uniform(100, 200), 14, 0, 0),
                   'L-bulb': ('L-bulb', r.uniform(200, 400), r.uniform(9, 14), r.uniform(30, 50), r.uniform(15, 30))}.get(
                kind, (kind, r.uniform(200, 400), r.uniform(9, 14), r.uniform(80, 180), r.uniform(12, 25)))
            yield s3(length, b, t, stf, end=r.choice(['Cont', 'Cont', 'Sniped']), **load)


def test_s3_similar_panels_have_the_same_usage_factors():
    '''Item 3 (0.3 to 3) and item 7 (0.001 and 10): under equal stresses only ratios of lengths matter.'''
    for i, panel in enumerate(panels_of_all_kinds(200, 5, 90)):
        base = solve(panel)
        for factor in ((0.3, 3) if i % 4 else (0.001, 10)):
            scaled = solve(scale_size(panel, factor))
            assert scaled.valid == base.valid and scaled.invalid_reason == base.invalid_reason
            if base.valid:
                for name in ('ultimate_usage_factor', 'buckling_usage_factor', 'elastic_buckling_usage_factor'):
                    assert getattr(scaled, name) == pytest.approx(getattr(base, name), rel=1e-6), (panel, factor)


@pytest.mark.parametrize('slenderness', [45, 65, 110, 27, 52, 70, 90, 115])
def test_s3_change_of_basis_stays_small_with_tied_modes(slenderness):
    '''A guard only: it also passes on the code before the switch points were changed.'''
    for load in (dict(tau=120), dict(sx=100, sy=50), dict(sx=100, tau=70), dict(sx=60, sy=60, tau=60)):
        below, above = [solve(u3(1600, 800, 800 / (slenderness * f), **load)).ultimate_usage_factor
                        for f in (1 - 1e-6, 1 + 1e-6)]
        assert above == pytest.approx(below, rel=5e-3)


@pytest.mark.parametrize('convention, reference', [('puls', 1.009433), ('mechanical', 1.001750)])
@pytest.mark.parametrize('side', ['stiffener', 'both'])
def test_s4_yield_between_the_end_and_midspan_of_a_sniped_stiffener(convention, reference, side):
    '''Review: tensile beam-column with adverse sinusoidal bow and linearly varying sigma_y, critical at x/L = 0.655.'''
    panel = s3(3000, 600, 14, ('T-bar', 250, 10, 100, 15), sx=-218, sy=-38, sy2=38, p=.16, end='Sniped')
    result = solve(replace(panel, pressure_side=side), sniped_stress_convention=convention)
    assert result.ultimate_usage_factor == pytest.approx(reference, rel=2e-4)
    assert result.buckling_usage_factor == pytest.approx(reference, rel=2e-4)


def beam_column_scan(panel, load, stations=4001):
    '''Largest yield ratio along a sniped stiffener in tension: finite differences for E I w'' - N w = M0(x).

    The transverse stress of the plate would change its length by nu sigma_y / E: the strain stress is E eps = sigma in the
    stiffener and sigma - nu sigma_y in the plate, and both the force N and the moment N e hold for the whole section.'''
    sec_ = section(panel)
    x = np.linspace(0, panel.length, stations)
    h = x[1]
    force = -load * panel.axial_stress * sec_.area  # tension positive
    transverse = load * (panel.transverse_stress_1 + (panel.transverse_stress_2 - panel.transverse_stress_1) * x / panel.length)
    worst = 0.0
    for side in (0, 1, -1):
        for bow in (1, -1):
            lateral = side * panel.pressure * panel.stiffener_spacing * x * (panel.length - x) / 2
            straight = -force * sec_.z - NU * transverse * sec_.plate * sec_.z + lateral + bow * -force * panel.length / 1000 * np.sin(math.pi * x / panel.length)
            # M'' = N / (E I) M + (straight)'' with M = straight at both ends
            k = force / (E * sec_.inertia)
            band = np.zeros((3, stations))
            band[0, 2:], band[2, :-2], band[1, 1:-1], band[1, [0, -1]] = 1 / h ** 2, 1 / h ** 2, -2 / h ** 2 - k, 1
            right = np.empty(stations)
            right[1:-1] = (straight[2:] - 2 * straight[1:-1] + straight[:-2]) / h ** 2
            right[[0, -1]] = straight[[0, -1]]
            from scipy.linalg import solve_banded
            moment = solve_banded((1, 1), band, right)
            axial = -force / sec_.area - NU * transverse * sec_.plate / sec_.area
            for distance, plate in ((-sec_.top, False), (sec_.z - .5 * panel.plate_thickness, False),
                                    (sec_.z - .5 * panel.plate_thickness, True), (sec_.bottom, True)):
                stress = axial + moment * distance / sec_.inertia
                if plate:
                    stress = stress + NU * transverse
                    stress = np.sqrt(stress ** 2 - stress * transverse + transverse ** 2 + 3 * (load * panel.shear_stress) ** 2)
                worst = max(worst, float(np.abs(stress).max()) / panel.yield_stress_plate)
    return worst


def test_s4_sniped_stiffeners_in_tension_against_a_dense_beam_column_solution():
    import random
    r = random.Random(3)
    between = 0
    for _ in range(80):
        length = r.uniform(2000, 6000)
        panel = s3(length, 600, r.uniform(12, 20), ('T-bar', r.uniform(150, 300), 11, r.uniform(80, 200), 16),
                   sx=r.uniform(-250, -40), sy=r.uniform(-120, 0), sy2=r.uniform(-60, 120), tau=r.choice([0, 1]) * r.uniform(0, 60),
                   p=r.uniform(0.02, 0.16), end='Sniped')
        panel = replace(panel, pressure_side='both')
        result = solve(panel, sniped_stress_convention='mechanical')
        if not result.valid:
            continue
        ratio = beam_column_scan(panel, 1 / result.ultimate_usage_factor)
        assert ratio <= 1 + 2e-4, panel
        if result.diagnostics['collapse_state'] == 'sniped-plate':
            continue  # the buckled plate governs, not the beam-column
        yield_ = result.diagnostics['final_yield_utilization']['sniped_stiffener']
        governing = max(('plate_induced', 'stiffener_induced'), key=lambda name: yield_[name])
        if yield_[governing] > 0.9999 and 0.02 < abs(yield_.get(governing + '_position', 0.5) - 0.5) < 0.48:
            assert ratio == pytest.approx(1, abs=2e-4)
            between += 1
    assert between >= 3


def optimiser_panel(sx, p, side='stiffener side', gamma=1.15, acceptance='ultimate'):
    from anybuckling import FlatStru
    panel = FlatStru('Flat plate, stiffened')
    panel.set_material(mat_yield=355, emodule=210000, material_factor=gamma, poisson=0.3)
    panel.set_plate_geometry(spacing=600, thickness=14, span=3000)
    panel.set_stresses(pressure=p, sigma_x1=sx, sigma_x2=sx, sigma_y1=0, sigma_y2=0, tau_xy=0)
    panel.set_stiffener(hw=250, tw=10, bf=100, tf=15, stf_type='T', spacing=600)
    panel.set_fixation_parameters()
    panel.set_buckling_parameters(calculation_method='SemiAnalytical S3/U3', buckling_acceptance=acceptance,
                                  stiffener_support='Sniped', pressure_side=side)
    return panel


@pytest.mark.parametrize('method', ['ultimate', 'buckling'])
def test_s5_acceptance_with_pressure_is_the_design_check(method):
    '''Review: tensile secant calculation 316.910 MPa against 355 / 1.15 = 308.696 MPa, UF 1.033847, FlatStru 1.0338.'''
    panel = optimiser_panel(-190, 0.16, acceptance=method)
    structure, press = [panel._FlatStructure, None], 160.0
    vectors = [S.predict_anystructure_uf_with_acceptance(structure, press, selected_method=method),
               S.predict_anystructure_uf_batch([(structure, None, press)], selected_method=method)[0]]
    for vector in vectors:
        assert vector[2] == 1 and vector[3] == pytest.approx(1 / 1.15)
        assert vector[1] * 1.15 == pytest.approx(1.033847, rel=1e-3)
        assert vector[0] > vector[3] and vector[1] > vector[3]  # rejected
        assert vector[1] * 1.15 == pytest.approx(panel.get_buckling_results()['ultimate UF'], rel=1e-9)
    assert S.predict_anystructure_uf(structure, press, selected_method=method)[1] == vectors[0][1]


def test_s5_the_panel_is_solved_twice_only_when_it_would_be_accepted(monkeypatch):
    yields = []
    original = S.solve_s3_panel
    monkeypatch.setattr(S, 'solve_s3_panel', lambda panel, config=None: (yields.append(panel.yield_stress_plate),
                                                                         original(panel, config))[1])
    for sx, p, expected in ((-190, 0.16, [355, 355 / 1.15]), (-190, 0.0, [355]), (-230, 0.16, [355])):
        yields.clear()
        S.predict_anystructure_uf_with_acceptance([optimiser_panel(sx, p)._FlatStructure, None], 1000 * p)
        assert yields == pytest.approx(expected)
    yields.clear()
    S.predict_anystructure_uf_with_acceptance([optimiser_panel(-190, 0.16, gamma=1.0)._FlatStructure, None], 160.0)
    assert yields == [355]


def test_s5_a_refused_second_solve_is_not_valid(monkeypatch):
    original = S.solve_s3_panel
    monkeypatch.setattr(S, 'solve_s3_panel', lambda panel, config=None: original(panel, config)
                        if panel.yield_stress_plate > 354 else S._invalid_result('pressure'))
    vector = S.predict_anystructure_uf_with_acceptance([optimiser_panel(-190, 0.16)._FlatStructure, None], 160.0)
    assert list(vector[:3]) == [math.inf, math.inf, 0.0]


def test_s6_tiny_shear_gives_the_result_without_shear():
    '''Review: 1.019842 without shear, 0.981332 with 0.00001 MPa.'''
    factors = [solve(u3(2400, 800, 800 / 70, sx=-334, p=.6 * 355 / 70 ** 2, tau=tau)).ultimate_usage_factor
               for tau in (0, 1e-9, 1e-5, -1e-5)]
    assert max(factors) <= min(factors) * (1 + 1e-6)


def test_s6_usage_factor_is_continuous_where_a_stress_vanishes():
    '''One-sided limits at zero shear, sigma_x and sigma_y.'''
    compared = 0
    for panel in panels_of_all_kinds(200, 11, 70):
        axial = [name for name in vars(panel) if name.startswith('axial_stress')]
        for names in (['shear_stress'], axial, ['transverse_stress_1', 'transverse_stress_2']):
            zero = replace(panel, **{name: 0.0 for name in names})
            if not S._has_variable_load(zero) or zero == panel and names != ['shear_stress']:
                continue
            base = solve(zero)
            for change in (1e-6, -1e-6):
                near = solve(replace(panel, **{name: change for name in names}))
                assert near.valid == base.valid, panel
                if base.valid:
                    compared += 1
                    assert near.ultimate_usage_factor == pytest.approx(base.ultimate_usage_factor, rel=2e-5), (panel, names)
    assert compared > 500


@pytest.mark.parametrize('stf', [('T-bar', 250, 10, 100, 15), ('Angle', 300, 11, 100, 16), ('Flatbar', 180, 14, 0, 0),
                                 ('L-bulb', 240, 10, 40, 22)])
@pytest.mark.parametrize('end', ['Cont', 'Sniped'])
def test_s7_torsional_stress_is_the_warping_stress_of_the_rotating_stiffener(stf, end):
    '''The stiffener turns about its root by phi0 sin(k x); under load phi0 r / (1 - r) more.  Bending the free edge of the
    flange sideways, E (distance from the stiffener centroid) times the second difference of its lateral position.'''
    for scale in (1, 0.001, 10):
        panel = scale_size(s3(3000, 600, 14, stf, sx=140, end=end), scale)
        torsion = S._stiffener_torsional_deformation_stress(
            panel, S.build_section_properties(panel), 40.0, S.S3SolverConfig())
        length = panel.length / torsion['half_waves']  # sin(m pi x / L) between the frames
        web, flange = panel.stiffener_height, 0 if stf[0] == 'Flatbar' else panel.flange_thickness
        ratio = 40.0 / torsion['reference_stress']
        assert ratio < 1
        x = np.linspace(0.499, 0.501, 3) * length
        lateral = (web + flange / 2) * 1e-4 * length / web * ratio / (1 - ratio) * np.sin(math.pi * x / length)
        curvature = (2 * lateral[1] - lateral[0] - lateral[2]) / (x[1] - x[0]) ** 2
        edge = {'T-bar': panel.flange_width / 2, 'Flatbar': panel.web_thickness / 2}.get(stf[0]) or (
            panel.flange_width - (web * panel.web_thickness ** 2 + flange * panel.flange_width ** 2)
            / 2 / (web * panel.web_thickness + flange * panel.flange_width))
        assert torsion['stress'] == pytest.approx(E * edge * curvature, rel=1e-4)


def test_s8_opposite_end_stresses_without_mean_are_solved():
    '''The path range came from the mean stress, which is zero here.  UF is proportional to the load.'''
    factors = [solve(u3(2400, 800, 16, sx=load, sx2=-load)).ultimate_usage_factor / load for load in (1, 10, 100)]
    near = solve(u3(2400, 800, 16, sx=1, sx2=-1.00001)).ultimate_usage_factor
    assert max(factors + [near]) <= min(factors + [near]) * (1 + 1e-4)
    panel = s3(2400, 800, 16, ('T-bar', 250, 12, 120, 16), sy=1, sy2=-1)
    assert solve(panel).ultimate_usage_factor == pytest.approx(solve(scale_loads(panel, 80)).ultimate_usage_factor / 80, rel=1e-6)


@pytest.mark.parametrize('panel', [
    s3(3000, 600, 14, ('T-bar', 250, 10, 100, 15), sx=-190, p=.16, end='Sniped'),
    s3(2400, 700, 12, ('T-bar', 300, 12, 150, 20), sx=120, sy=40, p=.05), u3(2400, 800, 12, sx=120, tau=40)])
@pytest.mark.parametrize('step', [0.005, 0.5])
def test_s8_diagnostics_describe_the_state_at_the_capacity(panel, step):
    result = solve(panel, initial_load_step=step)
    assert result.diagnostics['collapse_state'] in ('major-yield', 'first-yield')
    assert result.diagnostics['final_yield_utilization']['max'] == pytest.approx(1, abs=1e-6)


# Review round 3 (specs/sa-r4.md) -------------------------------------------------------------------------------------------
@pytest.mark.parametrize('ratio, width, load, reference', [
    (1128 / 800, 45, dict(sx=270, tau=75), 1.032763), (1128 / 800, 45.00001, dict(sx=270, tau=75), 1.032156),
    (2.42545, 65, dict(sx=216, tau=36), 1.077567), (2.4199114, 110.00001, dict(sx=180, tau=10), 1.253578)])
def test_t1_a_mode_at_the_limit_of_the_critical_modes_counts(ratio, width, load, reference):
    '''Review: independent Fourier solution for the second mode, elastic factor about 1.01 x the lowest; was 0.92 to 0.96.
    At 45.00001 the mode counted before as well: that case is a guard only.'''
    assert solve(u3(ratio * 800, 800, 800 / width, **load)).ultimate_usage_factor == pytest.approx(reference, rel=5e-3)


def aspect_with_ratio(low, high, ratio):
    """a / b between m = low and high at which uniform compression has the factor of m = high at ``ratio`` x that of low."""
    from scipy.optimize import brentq
    k = lambda m, a: (m / a + a / m) ** 2
    return brentq(lambda a: k(high, a) / k(low, a) - ratio, low, math.sqrt(low * high))


def jump(panel, change=1e-6):
    factors = [solve(replace(panel, length=panel.length * f)) for f in (1 - change, 1 + change)]
    assert all(result.valid for result in factors)
    return factors[1].ultimate_usage_factor / factors[0].ultimate_usage_factor - 1


@pytest.mark.parametrize('ratio', [1 + S.CRITICAL_MODE_MARGIN, 1.05])
@pytest.mark.parametrize('low, slenderness, load, stf', [
    (1, 85, dict(sx=180), None), (2, 60, dict(sx=200, p=0.02), None), (1, 45, dict(sx=250), None),
    (3, 90, dict(sx=170), ('T-bar', 350, 14, 180, 20))])
def test_t1_no_jump_where_a_second_mode_comes_in(low, slenderness, load, stf, ratio):
    '''Closed form: factor of m half-waves proportional to (m b / a + a / (m b))^2.
    The ratio 1.01 failed before review round 3, 1.05 is a limit since then: a guard only.'''
    size = (800 * aspect_with_ratio(low, low + 1, ratio), 800, 800 / slenderness)
    assert abs(jump(u3(*size, **load) if stf is None else s3(*size, stf, **load))) < 1e-4


THREE_MODES = [
    # Two modes change place as the lowest one, two others have a ratio of about 1.04.  Mixtures with the lowest mode alone: 14.8 %.
    u3(7.2082112 * 800, 800, 12.6008634, sx=172.2945567, sy=12.2720907, tau=108.0497838, p=0.0352297),
    # One of two modes passes the ratio 1.01, a third one is at about 1.04.  Mixtures of two modes only: 38.6 %, 18.0 %.
    s3(6.69381925 * 800, 800, 7.3958048, ('Flatbar', 200, 20, 0, 0), sx=142.1222487, p=0.0121361),
    u3(8.13372502 * 800, 800, 7.7855207, sx=113.7665201, sy=-21.4982859)]


@pytest.mark.parametrize('panel', THREE_MODES)
def test_t1_no_jump_where_modes_change_place_and_a_third_one_is_mixed(panel):
    '''The first two jump with the simpler mixtures named above, not on the code before them: guards only.'''
    assert abs(jump(panel, 1e-5)) < 1e-3


def test_t1_usage_factor_is_continuous_along_the_aspect_ratio():
    '''Across the tie at sqrt(2) and both limits on each side: the steepest part gets flat when it is divided (0.84 to 1.00).'''
    factor = lambda a: solve(u3(800 * a, 800, 800 / 60, sx=220)).ultimate_usage_factor
    grid = np.linspace(1.3, 1.53, 24)
    while grid[1] - grid[0] > 1e-5:
        factors = [factor(a) for a in grid]
        changes = [abs(b / a - 1) for a, b in zip(factors, factors[1:])]
        steepest = int(np.argmax(changes))
        if changes[steepest] < 5e-3:
            break
        grid = np.linspace(grid[steepest], grid[steepest + 1], 9)
    assert changes[steepest] < 5e-3


@pytest.mark.parametrize('panel', THREE_MODES[:2] + [
    u3(1160, 800, 9, sx=180, tau=30, p=.01), s3(2900, 800, 10, ('T-bar', 300, 12, 150, 20), sx=170), u3(1160, 800, 9, sx=180)])
def test_t1_imperfections_are_near_critical_shapes_at_the_tolerance_amplitude(panel):
    '''Largest deflection b / 200; ratio of bending energy to work of the loads (independent energy) at most 1.05 x the lowest.
    The first two panels are guards only.  The others had one shape before review round 3.'''
    solved = 0
    for _, energy in paths(panel, auto_mode_count=False, longitudinal_modes=tuple(range(1, 11)), transverse_modes=(1, 2)):
        plate = ~energy.global_
        shape = energy.q0[plate].copy()
        if isinstance(panel, S.S3PanelInput) and panel.pressure:  # the deflection by pressure is added to (1,1)
            first = (energy.m[plate] == 1) & (energy.n[plate] == 1)
            rigidity = E * panel.plate_thickness ** 3 / 12 / (1 - 0.3 ** 2)
            shape[first] -= panel.pressure * 800 ** 4 / 384 / rigidity
        x, y = np.linspace(0, 1, 1201), np.linspace(0, 1, 161)
        deflection = np.sin(math.pi * np.outer(x, energy.m[plate])) @ (
            shape[:, None] * np.sin(math.pi * np.outer(energy.n[plate], y)))
        assert np.abs(deflection).max() == pytest.approx(800 / 200, rel=5e-3)
        linear, load = energy.linear[plate], energy.load[np.ix_(plate, plate)]
        lowest = 1 / np.linalg.eigvalsh(load / np.sqrt(np.outer(linear, linear))).max()
        assert lowest * (1 - 1e-9) <= shape @ (linear * shape) / (shape @ load @ shape) <= 1.05 * lowest
        solved += 1
    assert solved >= 2


def test_t1_mixed_imperfections_against_the_independent_follower():
    basis = dict(auto_mode_count=False, longitudinal_modes=(1, 2, 3, 4), transverse_modes=(1, 2))
    mixed = 0
    for low, slenderness, load in ((1, 110, dict(sx=130, p=.004)), (1, 130, dict(sx=110, tau=15)), (2, 100, dict(sx=150))):
        size = (800 * aspect_with_ratio(low, low + 1, 1.03), 800, 800 / slenderness)
        for panel in (u3(*size, **load), s3(*size, ('T-bar', 300, 12, 150, 20), **load)):
            mixed += sum(np.count_nonzero(np.abs(energy.q0[~energy.global_]) > 0.5) >= 2 for _, energy in paths(panel, **basis))
            check_against_follower(panel, **basis)
    assert mixed >= 10


@pytest.mark.parametrize('panel', [
    u3(4000, 800, 6.667, sx=115, tau=69), u3(1128, 800, 800 / 45, sx=270, tau=75), u3(1160, 800, 9, sx=180),
])
def test_t1_first_yield_with_mixed_imperfections_matches_an_independent_solution(panel):
    config, shared, count = S.S3SolverConfig(), {}, 0
    assert S._solve_u3_path(panel, config, shared, None, None).valid
    for imperfection in shared['candidates']:
        result = S._solve_u3_path(panel, config, shared, imperfection, None)
        assert result.diagnostics['collapse_state'] in ('first-yield', 'major-yield')
        energy = reference_path.panel_energy(S, panel, config, imperfection)
        capacity = result.diagnostics['yield_capacity_factor']
        assert capacity == pytest.approx(reference_path.plate_yield_load(energy, panel, capacity), rel=0.003)
        count += 1
    assert count >= 2


class TwoFolds(S._LoadPath):
    '''Review: residual (x^3 - 0.01 x + 0.04 - load, z - 1000 load, 0.001 w), turned by an orthogonal matrix.

    3 x^2 = 0.01 gives folds at the loads 0.0403849002 and 0.0396150998.'''

    def __init__(self, turn, step):
        self.turn, self.config, self.kink, self.reduced = turn, S.S3SolverConfig(initial_load_step=step), None, False
        self.size, self.offset = np.ones(3), np.zeros(3)
        self.runtime = SimpleNamespace(modes=[SimpleNamespace(family='plate', label=name) for name in 'xzw'])

    def equations(self, y, load, with_tangent=True):
        x, z, w = self.turn.T @ y
        residual = np.array([x ** 3 - 0.01 * x + 0.04 - load, z - 1000 * load, 0.001 * w])
        tangent = self.turn @ np.diag([3 * x * x - 0.01, 1, 0.001]) @ self.turn.T
        return self.turn @ residual, tangent, self.turn @ np.array([-1.0, -1000, 0]), max(abs(z), 0.04)

    def tangent_rate(self, state, change):
        return self.turn @ np.diag([6 * (self.turn.T @ state.y)[0] * (self.turn.T @ change[:-1])[0], 0, 0]) @ self.turn.T

    def eigenvalue_rate(self, state, rate):
        return float(state.vector @ self.tangent_rate(state, rate) @ state.vector)


@pytest.mark.parametrize('turned', [False, True])
@pytest.mark.parametrize('step', [0.5, 0.1, 0.05, 0.01])
def test_t2_a_large_regular_displacement_does_not_hide_two_folds(step, turned):
    turn = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0] if turned else np.eye(3)
    start = min(np.roots([1, 0, -0.01, 0.04]).real)
    result = S._follow_load_path(TwoFolds(turn, step), turn @ [start, 0, 0], 0.0, lambda state, load: load, 1.0,
                                 dict(load_range=2.0, elastic_factor=None, yield_factor=1000.0))
    assert result.kind == 'stability'
    assert result.load == pytest.approx(0.04 + 2 * (0.01 / 3) ** 1.5, rel=1e-7)


def test_t2_lowest_eigenvalue_does_not_depend_on_the_start_vector():
    matrix = np.diag([0.05, 0.2] + [1.0] * 59)
    for start in np.eye(61)[:3]:
        value, vector, negative = S._lowest_eigenpair(matrix, start)
        assert value == pytest.approx(0.05, rel=1e-5) and abs(vector[0]) > 0.999 and negative == 0


def test_t2_derivative_of_the_tangent_stiffness():
    '''Against central differences of the tangent stiffness, S3 with all families, below and above local buckling.
    Checks a function that is new in review round 3: older code has no value to compare and fails on the missing name.'''
    panel, config = FOLDS[0][0], S.S3SolverConfig(auto_mode_count=False)
    properties = S.build_section_properties(panel)
    runtime = S._build_ritz_runtime(panel, S.build_ritz_modes(panel, properties, config), config)
    slope = S._global_longitudinal_stiffness(panel, properties, config, runtime.modes)
    path = S._LoadPath(runtime, config, slope, 0.4)
    r = np.random.default_rng(1)
    for path.reduced, load in ((False, 0.3), (True, 0.7)):
        y, change, h = r.normal(size=len(slope)), np.append(r.normal(size=len(slope)), 0.6), 1e-5
        plus, minus = [path.equations(y + s * change[:-1], load + s * change[-1])[1] for s in (h, -h)]
        rate = path.tangent_rate(path.state(y, load, None, None), change)
        assert np.abs((plus - minus) / 2 / h - rate).max() <= 1e-6 * np.abs(rate).max()


def test_t2_a_load_limit_next_to_a_near_fold_is_passed():
    '''PULS row 2475, imperfection 11 of the 43 x 9 basis: the smallest eigenvalue is 1e-5 just below the load limit.
    A guard only.  It was non-convergence before dd191b9, but that depended on the last digits of the shape, which 898d350
    changed.  Code before 617bf5a does not have this shape: no value to compare, the test ends there with an IndexError.'''
    panel = s3(7600, 930, 5, ('T-bar', 450, 12, 200, 50), sx=160, sy=-300, sy2=-220, tau=190, p=.09)
    config, shared = S.S3SolverConfig(auto_mode_count=False, longitudinal_modes=tuple(range(1, 44)),
                                      transverse_modes=tuple(range(1, 10))), {}
    assert S._solve_s3_path(panel, config, shared, None, None).valid
    result = S._solve_s3_path(panel, config, shared, shared['candidates'][11], 0.1953271441692494)
    # None: the path goes on at the limit.  The fold itself (depth 1e-7) comes and goes with the last digits of the shape.
    assert result is None or result.ultimate_usage_factor == pytest.approx(5.1196, rel=1e-4)


def one_mode_usage_factor(slenderness, stress):
    '''Exact post-buckling of square buckles without imperfection: stress s, excess d = s - s_cr, first yield at
    s^2 + 3 s d + 3 d^2 = fy^2 (review).'''
    critical = 4 * math.pi ** 2 * E / 12 / (1 - 0.3 ** 2) / slenderness ** 2
    s = max(np.roots([7, -9 * critical, 3 * critical ** 2 - 355 ** 2]).real)
    return stress / s


@pytest.mark.parametrize('waves, slenderness', [(1, 80), (2, 80), (3, 80), (1, 120), (1, 60)])
def test_t3_a_perfect_plate_with_one_mode_follows_the_stable_branch(waves, slenderness):
    panel = u3(800 * waves, 800, 800 / slenderness, sx=160)
    result = solve(panel, auto_mode_count=False, longitudinal_modes=(waves,), transverse_modes=(1,),
                   plate_imperfection_breadth_fraction=0.0)
    assert result.ultimate_usage_factor == pytest.approx(one_mode_usage_factor(slenderness, 160), rel=1e-5)
    if (waves, slenderness) == (1, 80):
        assert result.ultimate_usage_factor == pytest.approx(0.763245, rel=1e-6)


OLD_CONTROLS = dict(min_load_step=1e-4, load_step_cutback=0.5, max_load_step_cutbacks=12, use_accelerated_s3_continuation=False,
                    continuation_refinement_tolerance=1e-5, continuation_refinement_max_iterations=10)


@pytest.mark.parametrize('name, value', [
    ('min_load_step', 0.01), ('load_step_cutback', 0.25), ('max_load_step_cutbacks', 5), ('use_accelerated_s3_continuation', True),
    ('continuation_refinement_tolerance', 1e-3), ('continuation_refinement_max_iterations', 3)])
def test_t4_former_controls_are_accepted_with_a_warning(name, value, recwarn):
    config = S.S3SolverConfig(**{name: OLD_CONTROLS[name]})
    assert config == S.S3SolverConfig() and not recwarn.list
    with pytest.warns(DeprecationWarning, match=name) as record:
        config = S.S3SolverConfig(**{name: value})
    assert len(record) == 1 and record[0].filename == __file__
    assert getattr(config, name) == value
    panel = u3(1600, 800, 12, sx=150)
    assert S.solve_u3_panel(panel, config).ultimate_usage_factor == solve(panel).ultimate_usage_factor


def test_t5_yield_in_the_first_step_on_the_branch_is_located(monkeypatch):
    '''Bifurcation just below yield: 0.999509 (closed form), was 1.000310 at a yield ratio of 0.998.'''
    slenderness = 46.29123307348308
    exact = one_mode_usage_factor(slenderness, 354.4)
    options = dict(auto_mode_count=False, longitudinal_modes=(1, 2), transverse_modes=(1,), plate_imperfection_breadth_fraction=0.0)
    panel = u3(800, 800, 800 / slenderness, sx=354.4)
    # The amplitude used for a perfect plate since review round 4 (1e-6 of the thickness) changes it by 1.2e-5.
    assert solve(panel, **options).ultimate_usage_factor == pytest.approx(exact, rel=2e-5)
    # Without it, exactly flat, the path takes the branch of the bifurcation.
    monkeypatch.setattr(S, 'PERFECT_PLATE_IMPERFECTION', 0.0, raising=False)
    result = solve(panel, **options)
    assert result.ultimate_usage_factor == pytest.approx(exact, rel=2e-6)
    assert result.ultimate_usage_factor == pytest.approx(0.999509, abs=1e-6)
    assert result.diagnostics['final_yield_utilization']['max'] == pytest.approx(1, abs=1e-6)


# Review round 4 (specs/sa-r5.md) -------------------------------------------------------------------------------------------
def extreme_shares(weights, slack=1e-9):
    '''Extreme points of {0 <= s <= weights, sum s = 1} by brute force: all shares but one are zero or at the limit.'''
    from itertools import product
    points = []
    for free in range(len(weights)):
        others = [i for i in range(len(weights)) if i != free]
        for limit in product((0, 1), repeat=len(others)):
            share = np.zeros(len(weights))
            share[others] = np.asarray(weights)[others] * limit
            share[free] = 1 - share.sum()
            if -slack <= share[free] <= weights[free] + slack:
                points.append(share)
    return np.array([p * signs for p in points for signs in product((1, -1), repeat=len(weights))])


def set_distance(first, second):
    '''Hausdorff distance of two sets of vectors, largest component.'''
    distance = np.abs(np.asarray(first)[:, None] - np.asarray(second)[None]).max(axis=2)
    return max(distance.min(axis=0).max(), distance.min(axis=1).max())


STEPS = [0.0] + [sign * step for step in (1e-15, 1e-13, 1e-12, 2e-12, 1e-11, 1e-10, 9e-10, 1e-9, 1.1e-9, 1e-8, 1e-6)
                 for sign in (1, -1)]


@pytest.mark.parametrize('boundary', ['rest = 0', 'rest = weight', 'weight = 1', 'weight = 0'])
def test_u1_no_extreme_mixture_is_lost_at_a_boundary(boundary):
    '''The set of mixtures moves with the limits of the shares: at most by the change of a limit (3 x for round-off).'''
    import random
    r = random.Random(boundary)
    for _ in range(40):
        weights = [1.0] + [r.uniform(0.05, 0.95) for _ in range(r.choice([2, 3, 4]))]
        if boundary == 'rest = 0':  # two or more limits add up to 1
            count = r.randint(2, len(weights) - 1)
            total = sum(weights[1:count + 1])
            weights[1:count + 1] = [value / total for value in weights[1:count + 1]]
        elif boundary == 'rest = weight':
            weights[2] = 1 - weights[1]
        else:
            weights[1] = 1.0 if boundary == 'weight = 1' else 0.0
        reference = extreme_shares(weights)
        for step in STEPS:
            changed = [weights[0], min(1.0, max(0.0, weights[1] + step))] + weights[2:]
            shares = []
            for terms in S._mode_mixtures(changed):
                share = np.zeros(len(weights))
                for index, value in terms:
                    share[index] = value
                assert np.abs(share).sum() == pytest.approx(1, abs=1e-12)
                assert np.all(np.abs(share) <= np.array(changed) + 2e-12)
                shares += [share, -share]
            assert set_distance(shares, reference) <= 3 * abs(step) + 1e-14, (weights, step)


ZERO_REST = u3(3400, 800, 800 / 39, sx=260, sy=103.29632370079725, p=.2)


@pytest.mark.parametrize('step', [0, 1e-9, -1e-9, 2.6e-7, -2.6e-7])
def test_u1_a_mixture_without_a_rest_is_solved(step):
    '''Modes 1 and 3 with largest shares that add up to 1 - 5e-10.  Review: independent equilibrium and membrane yield 1.032678.'''
    panel = replace(ZERO_REST, transverse_stress_1=ZERO_REST.transverse_stress_1 + step,
                    transverse_stress_2=ZERO_REST.transverse_stress_2 + step)
    # The half-waves of the review, 10 x 2.
    basis = dict(auto_mode_count=False, longitudinal_modes=tuple(range(1, 11)), transverse_modes=(1, 2))
    assert solve(panel, **basis).ultimate_usage_factor == pytest.approx(1.032678, rel=5e-4)
    # 1.037334 with 33 x 10 half-waves (reference_path.plate_yield_load).
    assert solve(panel).ultimate_usage_factor == pytest.approx(1.037334, rel=1e-3)


def test_u1_imperfections_of_a_panel_are_continuous_where_the_rest_vanishes():
    '''The same through the whole choice of the shapes: weighting, scaling, both signs and removal of equal ones.

    A share changes by about 1 / (0.04 sx) = 0.1 per MPa.'''
    def shapes(step):
        panel = replace(ZERO_REST, transverse_stress_1=ZERO_REST.transverse_stress_1 + step,
                        transverse_stress_2=ZERO_REST.transverse_stress_2 + step)
        config = S.S3SolverConfig(auto_mode_count=False, longitudinal_modes=tuple(range(1, 10)), transverse_modes=(1, 2))
        return S._plate_imperfection_shapes(panel, S.build_u3_ritz_modes(panel, config, ()), 'plate', 1.0)
    reference = shapes(1e-5)
    for step in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 0, -1e-10, -1e-9, -1e-8, -1e-7, -1e-6, -1e-5):
        assert set_distance(shapes(step), reference) <= 0.3 * abs(step - 1e-5) + 1e-9


H2 = dict(sx=192, sy=62.4, tau=134.4, p=.2)

FINE_PANELS = [
    # Panel and independent first yield (reference_path.plate_yield_load) with 10 to 15 half-waves across and 19 to 35 along,
    # 12 for the third one; products high in both directions are left out as in S.plate_mode_pairs.
    (u3(2784, 800, 800 / 45, **H2), 1.006612),  # 24 x 10; review: 1.006716 with all 26 x 11
    (u3(4160, 800, 800 / 40, fy=460, sx=283.77464788732397, sy=99.77464788732395, tau=68.67605633802818, p=.51175), 1.390544),
    (u3(1160, 800, 800 / 44, fy=460, sx=154.19718309859155, sy=98.47887323943662, tau=191.77464788732397,
        p=.4229338842975207), 1.040899),
    (u3(2080, 800, 800 / 64, fy=460, sx=283.77464788732397, sy=99.77464788732395, tau=68.67605633802818,
        p=.19990234375), 1.829331),
    (u3(1680, 800, 800 / 105, fy=460, sx=103.66197183098592, tau=147.71830985915494, p=.06926077097505669), 1.092517),
    (u3(1280, 800, 800 / 109, sx=83, tau=66, p=.04302668125578655), 0.702146),
    (u3(1680, 800, 800 / 135, sx=80, tau=114, p=.032334705075445815), 1.239421),
    (s3(2400, 800, 800 / 43, ('T-bar', 300, 12, 150, 20), fy=460, sx=150, sy=70, tau=150, p=.3), 0.707496),
]


@pytest.mark.parametrize('panel, reference', FINE_PANELS)
def test_u2_adaptive_basis_is_at_most_one_percent_below_a_fine_one(panel, reference):
    '''Loads for which the basis matters most.  Was up to 2.0 % below; the panels with b / t 64 and 109 and the stiffened one
    were within 1 % before and are guards.'''
    factor = solve(panel).ultimate_usage_factor
    assert reference * (1 - 1e-2) <= factor <= reference * (1 + 2e-3)


def test_u2_fine_reference_values():
    '''Two of the values above again, from the independent equilibrium and yield check.'''
    for (panel, reference), (m, n) in ((FINE_PANELS[0], (24, 10)), (FINE_PANELS[2], (12, 10))):
        basis = dict(auto_mode_count=False, longitudinal_modes=tuple(range(1, m + 1)), transverse_modes=tuple(range(1, n + 1)))
        factors = []
        for result, energy in paths(panel, **basis):
            load = 0.97 * result.diagnostics['yield_capacity_factor']
            factors.append(1 / reference_path.plate_yield_load(energy, panel, load))
        # All products here: up to 1e-4 higher than the values above.
        assert max(factors) == pytest.approx(reference, rel=1e-4)


@pytest.mark.parametrize('slenderness', [27, 42, 45, 52, 65, 70, 90, 110, 115])
def test_u2_change_of_basis_is_small_for_adverse_loads(slenderness):
    '''Where the basis changes, now or before, the usage factor jumps by less than 0.5 %.  Was 1.1 % at 45, and more than
    0.5 % at 65 and 110; the others are guards for the present limits.'''
    scale = (45 / slenderness) ** 2
    loads = [dict(H2, p=.2 * scale), dict(sx=80, tau=114, p=.29 * scale), dict(sx=219, sy=77, tau=53, p=.31 * scale)]
    for load, length in zip(loads, (2784, 1680, 2400)):
        below, above = [solve(u3(length, 800, 800 / (slenderness * factor), **load)).ultimate_usage_factor
                        for factor in (1 - 1e-6, 1 + 1e-6)]
        assert above == pytest.approx(below, rel=5e-3), load


def test_u2_products_of_the_adaptive_basis():
    '''A plate and the same one turned by 90 degrees have the same products; a given basis is used as it is.'''
    for ratio, slenderness in ((1.1, 50), (2.7, 60), (4, 100), (1.3, 130), (3, 30)):
        long, wide = u3(800 * ratio, 800, 800 / slenderness, sx=100), u3(800, 800 * ratio, 800 / slenderness, sy=100)
        config = S.S3SolverConfig()
        pairs = {(mode.m, mode.n) for mode in S.build_u3_ritz_modes(long, config, ())}
        assert pairs == {(mode.n, mode.m) for mode in S.build_u3_ritz_modes(wide, config, ())}
        assert {(m, n) for m in config.longitudinal_modes for n in config.transverse_modes} <= pairs
        fixed = S.S3SolverConfig(auto_mode_count=False, longitudinal_modes=tuple(range(1, 8)), transverse_modes=(1, 2, 3, 4, 5))
        assert len(S.build_u3_ritz_modes(long, fixed, ())) == 35


PERFECT = dict(plate_imperfection_breadth_fraction=0.0)
ONE_MODE = dict(auto_mode_count=False, longitudinal_modes=(1,), transverse_modes=(1,), **PERFECT)


@pytest.mark.parametrize('step', [0.5, 0.2, 0.075, 0.05, 0.025])
def test_u3_a_perfect_plate_with_one_mode_does_not_depend_on_round_off(step):
    '''Closed form.  At b / t 110 the eigenvalue is exactly zero at a step of 0.025 (was 1.0 instead of 0.360001), at 46.25
    the bifurcation is just below yield (was 1.025641 instead of 0.999912 at a step of 0.075).'''
    for slenderness, stress in ((110, 62.743829631845884), (46.25, 354.9219990277681), (90, 200.0), (60, 250.0)):
        exact = one_mode_usage_factor(slenderness, stress)
        for modes in ((1,), (1, 2)):
            result = solve(u3(800, 800, 800 / slenderness, sx=stress), **{**ONE_MODE, 'longitudinal_modes': modes},
                           initial_load_step=step)
            assert result.ultimate_usage_factor == pytest.approx(exact, rel=1e-4)
            assert result.diagnostics['final_yield_utilization']['max'] == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize('ratio', [2, 6, 12])
def test_u3_a_tie_of_a_perfect_plate_is_solved_at_every_size(ratio):
    '''Aspect ratio sqrt(m (m + 1)): two modes with the same factor.  Was refused or solved, 22 % apart, depending on the size.'''
    panel = u3(800 * ratio ** .5, 800, 10, sx=210)
    results = [solve(scale_size(panel, factor), **PERFECT) for factor in (1, 0.3, 0.69, 1.63, 0.001, 10)]
    assert all(result.valid for result in results)
    factors = [result.ultimate_usage_factor for result in results]
    assert max(factors) <= min(factors) * (1 + 1e-6)
    if ratio == 2:
        # An imperfection of 1 / 10000 of the thickness in either mode, solved as an ordinary one.
        small = solve(panel, plate_imperfection_breadth_fraction=1e-4 * 10 / 800)
        assert max(factors) == pytest.approx(small.ultimate_usage_factor, rel=1e-3)


def test_u3_a_stop_just_below_a_critical_point_is_no_failure():
    '''The path of the second shape is stopped at the load limit of the first one, 5e-8 below its own.  Was refused at some
    sizes during the work on this round, for want of a state between the two loads.'''
    panel = u3(3361.104373815505, 800, 5.831595230513393, sx=125.50736551749478, sy=-120.42635409200628)
    factors = [solve(scale_size(panel, factor), **PERFECT).ultimate_usage_factor for factor in (1, 0.3, 0.69)]
    assert None not in factors and max(factors) <= min(factors) * (1 + 1e-6)


def test_u3_perfect_plates_do_not_depend_on_the_size_of_the_smallest_imperfection(monkeypatch):
    '''Unstiffened plates and stiffened panels without interaction with the bow; two decades around the value used.'''
    def factor(panel, seed):
        monkeypatch.setattr(S, 'PERFECT_PLATE_IMPERFECTION', seed, raising=False)
        result = solve(panel, **PERFECT)
        assert result.valid
        return result.ultimate_usage_factor
    stiffener = ('T-bar', 350, 14, 180, 20)
    for panel in (u3(1700, 800, 9, sx=200), u3(800, 800, 8, sx=100, sy=100), u3(1600, 800, 10, sx=100, tau=100),
                  u3(800 * 6 ** .5, 800, 9, sx=200), u3(2000, 800, 10, sx=150, p=.02), u3(1600, 800, 12, sx=-200, tau=100),
                  s3(2400, 800, 9, stiffener, sx=180), s3(2000, 800, 10, stiffener, sx=100, tau=100, end='Sniped')):
        factors = [factor(panel, seed) for seed in (1e-7, 1e-6, 1e-5)]
        assert max(factors) <= min(factors) * (1 + 1e-3), panel


def test_u3_perfect_plates_against_the_independent_follower():
    basis = dict(auto_mode_count=False, longitudinal_modes=(1, 2, 3, 4), transverse_modes=(1, 2, 3), **PERFECT)
    # The disturbance is far below the imperfection of 1e-6 t.  A flat plate has more than one form to go over into; the independent
    # one takes another at some numbers of steps, which yields 5 % later.
    assert sum(check_against_follower(panel, disturbance=1e-8, steps=(200, 300), **basis) for panel in slender_panels(24, 11)) >= 1


@pytest.mark.parametrize('length, t, fy, sx, sy', [
    (1650.802969, 9.690188, 3000, 89.423915, -0.0),
    (1290.009714, 9.208943, 3000, 87.066615, 20.477167),
    (1600, 6.119851, 3000, 32.768337, -0.0)])
def test_u3_secondary_bifurcation_of_an_imperfect_plate(length, t, fy, sx, sy, monkeypatch):
    '''A yield stress so high that a second buckled shape joins the first one: unstable in the first two cases, where the path
    ends, stable in the third, where it goes on to a limit point.  The located load must not depend on the steps.
    Here the path does not go over into the next form, which the plate does at that load.'''
    panel = u3(length, 800, t, fy=fy, sx=sx, sy=sy)
    basis = dict(auto_mode_count=False, longitudinal_modes=(1, 2, 3, 4), transverse_modes=(1, 2, 3))
    complete = [result.diagnostics for result, _ in paths(panel, **basis)]
    monkeypatch.setattr(S, '_in_next_form', lambda *_: None)
    capacities = []
    for step in (0.5, 0.2, 0.075, 0.05, 0.025):
        for result, energy in paths(panel, initial_load_step=step, **basis):
            loss = result.diagnostics['continuation_stability_loss']
            assert abs(loss['lowest_scaled_eigenvalue']) <= 1.1e-5
            capacities.append(result.diagnostics['yield_capacity_factor'])
    assert max(capacities) <= min(capacities) * (1 + 1e-6)
    for found in complete:
        if length == 1650.802969:                               # the next form yields at once: this load is the capacity
            assert found['continuation_stability_loss']['next_form']['yield_utilization'] == pytest.approx(1.123, abs=1e-3)
            assert found['yield_capacity_factor'] == pytest.approx(capacities[0], rel=1e-6)
        else:                                                   # independent: yields at 10.7360 and 20.1196 after the change
            assert found['changes_of_buckled_form'][0] == pytest.approx(capacities[0], rel=1e-6)
            assert found['yield_capacity_factor'] == pytest.approx({1290.009714: 10.7360, 1600: 20.1196}[length], rel=1e-5)
    # A small disturbance lowers the load at an unstable bifurcation: here by less than 0.03 %.
    assert reference_path.first_singular_load(energy, 1.02 * capacities[0]) == pytest.approx(capacities[0], rel=3e-4)


class DeepSpring(S._LoadPath):
    '''One amplitude y = load.  With ''blind'' no equilibrium is found for loads between two states, as from a bad start value.'''

    def __init__(self, blind):
        self.config, self.kink, self.reduced, self.blind = S.S3SolverConfig(initial_load_step=0.4), None, False, blind
        self.size, self.offset = np.ones(1), np.zeros(1)
        self.runtime = SimpleNamespace(modes=[SimpleNamespace(family='plate', label='y')])

    def equations(self, y, load, with_tangent=True):
        return y - load, np.eye(1), -np.ones(1), max(abs(load), 1e-12)

    def tangent_rate(self, state, change):
        return np.zeros((1, 1))

    def solve(self, y, load, direction=None, with_tangent=True, polish=0):
        return None if polish and self.blind(load) else super().solve(y, load, direction, with_tangent, polish)


@pytest.mark.parametrize('blind, kind', [(lambda load: False, 'yield'), (lambda load: load > 0.95, 'non-convergence'),
                                         (lambda load: load < 0.99, 'yield')])
def test_u3_a_failed_equilibrium_is_not_yield(blind, kind):
    '''Yield at the load 1.  Without an equilibrium above 0.95 it was reported there, at a yield ratio of 0.95.  The first and
    the last case are guards.'''
    result = S._follow_load_path(DeepSpring(blind), [0.0], 0.0, lambda state, load: float(state[0]), 1.0,
                                 dict(load_range=5.0, elastic_factor=None, yield_factor=2.0))
    assert result.kind == kind
    if kind == 'yield':
        assert result.load == pytest.approx(1, rel=1e-9) and result.amplitudes[0] == pytest.approx(1, rel=1e-9)


def test_u4_lowest_eigenvalue_of_a_close_pair():
    '''The value is the lowest one within 1e-5 of itself; the vector is a soft direction and may be any mixture of the pair.'''
    matrix = np.diag([0.05, 0.05000025] + [1.0] * 59)
    for start in (np.eye(61)[0], np.eye(61)[1], np.ones(61) / 61 ** 0.5):
        value, vector, negative = S._lowest_eigenpair(matrix, start)
        assert 0.05 * (1 - 1e-12) <= value <= 0.05 * (1 + 1e-5) and negative == 0
        assert vector[:2] @ vector[:2] > 0.999999 and vector @ matrix @ vector == pytest.approx(value, rel=1e-9)


def test_u4_the_report_of_a_stability_loss_does_not_depend_on_the_start_vector():
    '''Two shapes, one global, singular together: half of the lost stiffness is global (was 0 or 1, by the start vector).'''
    modes = [SimpleNamespace(family='global' if i == 0 else 'plate', label=str(i)) for i in range(61)]
    path = SimpleNamespace(runtime=SimpleNamespace(modes=modes))
    for start in np.eye(61)[:2]:
        state = S._PathState(np.zeros(61), 1.0, np.diag([1e-6, 1e-6 * (1 + 1e-6)] + [1.0] * 59), np.zeros(61), start)
        assert S._stability_record(path, state, state, 'bifurcation')['global_share'] == pytest.approx(0.5, abs=1e-6)


# Review round 5 (specs/sa-r6.md) -------------------------------------------------------------------------------------------
def with_modulus(panel, modulus):
    return replace(panel, elastic_modulus=modulus)


STEEL_PANELS = [
    # Panel and independent first yield (reference_path.plate_yield_load) with the given half-waves, inside the ellipse of
    # S.plate_mode_pairs.  The first two are the cases of the review (its values: 1.005625 and 1.001952).
    (with_modulus(u3(1064, 800, 800 / 45, fy=460, sx=167, sy=96, tau=157, p=.454), 190000.0), 1.005565),  # 15 x 13
    (u3(1064, 800, 800 / 45, fy=460, sx=120, sy=120, tau=180, p=.4), 1.001914),  # 15 x 13
    # The first one with the same slenderness b / t (fy / E)^0.5 in a steel of 690 MPa.
    (u3(1064, 800, 800 / 38.6, fy=690, sx=250.5, sy=144, tau=235.5, p=.681), 0.940044),  # 15 x 13
    # Found by the search of the largest error (work/fix-sa6/search.py).
    (with_modulus(u3(1504, 800, 800 / 26.9, fy=364, sx=-269, sy=-111, tau=202, p=1.0), 203000.0), 1.221492),  # 18 x 12
    (with_modulus(u3(1328, 800, 800 / 37.1, fy=690, sx=383, sy=92, tau=238, p=1.0), 193000.0), 1.114804),  # 18 x 14
]


@pytest.mark.parametrize('panel, reference', STEEL_PANELS)
def test_v1_basis_follows_the_yield_strain(panel, reference):
    '''High yield stress or low E needs more half-waves at the same b / t.  Was 0.75 to 1.0 % below.'''
    factor = solve(panel).ultimate_usage_factor
    assert reference * (1 - 6e-3) <= factor <= reference * (1 + 2e-3)


@pytest.mark.parametrize('panel', [panel for panel, _ in STEEL_PANELS[:2]])
def test_v1_no_jump_at_the_former_limit(panel):
    '''The usage factor jumped by 0.68 and 0.52 % at b / t 45.'''
    below, above = [solve(replace(panel, plate_thickness=800 / (45 * f))).ultimate_usage_factor for f in (1 - 1e-6, 1 + 1e-6)]
    assert above == pytest.approx(below, rel=1e-4)


def test_v1_basis_depends_on_the_normalised_slenderness_only():
    '''From the reference yield strain upwards; below it b / t counts, see test_w1.'''
    config = S.S3SolverConfig()
    for slenderness in (15, 22, 30, 41, 48, 60, 80, 100, 130):
        reference = S.plate_mode_pairs(u3(2000, 800, 800 / slenderness, sx=100), config)
        for fy, modulus in ((355, 200000), (460, 190000), (690, 205000)):
            t = 800 / slenderness * math.sqrt(fy / 355 * 210000 / modulus)
            assert S.plate_mode_pairs(with_modulus(u3(2000, 800, t, fy=fy, sx=100), modulus), config) == reference


WORST_PANELS = [
    # Largest errors found by the search, at the ends of the rows: panel and independent first yield as above.
    (with_modulus(u3(1200, 800, 800 / 139, fy=690, sx=-187, sy=-255, tau=255, p=.008), 195000.0), 1.287916),  # 26 x 24
    (with_modulus(s3(800, 800, 800 / 69.8, ('T-bar', 300, 12, 150, 20), fy=690, sx=86, sy=-46, tau=489, p=.85), 194000.0),
     1.660632),  # 20 x 20
    (u3(1504, 800, 800 / 21.9, fy=235, sx=-121, sy=-149, tau=143, p=.95), 1.285541),  # 18 x 12, guard: just below the first row
]


@pytest.mark.parametrize('panel, reference', WORST_PANELS)
def test_v2_worst_panels_are_within_one_percent(panel, reference):
    '''The first two were 2.1 and 1.2 % below.'''
    factor = solve(panel).ultimate_usage_factor
    assert reference * (1 - 1e-2) <= factor <= reference * (1 + 2e-3)


@pytest.mark.parametrize('limit, length, load', [
    # Largest jumps found by the search, at fy = 235, 591 and 426.
    (18, 4800, dict(fy=235, sx=0, sy=-200, tau=23, p=1.0)), (42, 4448, dict(fy=591, sx=145, sy=100, tau=235, p=1.0)),
    (135, 1200, dict(fy=426, sx=41, sy=-185, tau=209, p=.061)), (165, 800, dict(fy=660, sx=-138, sy=-114, tau=359)),
])
def test_v2_jump_at_a_row_is_below_one_percent(limit, length, load):
    '''Guard for the rows, limit = b / t max(1, fy / 355)^0.5 at E = 210000.'''
    slenderness = limit / math.sqrt(max(1, load['fy'] / 355))
    panels = [u3(length, 800, 800 / (slenderness * f), **load) for f in (1 - 1e-6, 1 + 1e-6)]
    config = S.S3SolverConfig()
    assert len(S.plate_mode_pairs(panels[1], config)) > len(S.plate_mode_pairs(panels[0], config))
    below, above = [solve(panel).ultimate_usage_factor for panel in panels]
    assert above == pytest.approx(below, rel=1e-2)


def test_v3_stiffened_panels_wider_than_long_are_marked():
    '''Review: length / spacing 0.5, 0.979 instead of 1.0105 without a mark.'''
    stiffener = ('T-bar', 300, 12, 150, 20)
    panel = s3(700, 1400, 700 / 45, stiffener, fy=460, sy=180, tau=-165, p=.42)
    for length, marked in ((700, True), (1386, True), (1400, False), (2100, False)):
        result = solve(replace(panel, length=length))
        assert result.valid and any('wider-than-long' in reason for reason in result.confidence_reasons) == marked
        assert not marked or result.confidence == 'low'


@pytest.mark.parametrize('ratio, slenderness, load', [
    (1.4, 45, dict(sx=60, sy=180, tau=165, p=.42)), (2.0, 45, dict(sx=0, sy=180, tau=165, p=.42)),
    (2.5, 80, dict(sx=-60, sy=90, tau=80, p=.05)), (4.0, 45, dict(sx=20, sy=100, tau=60, p=.1)),
])
def test_v3_an_unstiffened_plate_can_be_turned(ratio, slenderness, load):
    '''Guard: a plate wider than long is the same problem as the turned one, so it needs no mark.'''
    turned = dict(load, sx=load['sy'], sy=load['sx'])
    wide = solve(u3(800, 800 * ratio, 800 / slenderness, fy=460, **load))
    long = solve(u3(800 * ratio, 800, 800 / slenderness, fy=460, **turned))
    assert wide.ultimate_usage_factor == pytest.approx(long.ultimate_usage_factor, rel=1e-6)
    assert wide.elastic_buckling_usage_factor == pytest.approx(long.elastic_buckling_usage_factor, rel=1e-6)
    assert not any('wider' in reason for reason in wide.confidence_reasons)


@pytest.mark.parametrize('fy', [235.0, 355.0, 460.0])
def test_v4_one_mode_with_buckling_at_yield(fy):
    '''Guard for the stated error of 1e-4: the critical stress is the yield stress, so the usage factor is 1 (review: 1.0000569).'''
    slenderness = math.sqrt(4 * math.pi ** 2 * E / (12 * (1 - NU ** 2) * fy))
    result = solve(u3(800, 800, 800 / slenderness, fy=fy, sx=fy), **ONE_MODE)
    assert result.ultimate_usage_factor == pytest.approx(1, rel=1e-4)


# Review round 6 ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('ratio, slenderness', [(.3, 50), (.5, 60), (.9, 33), (1.33, 33), (2, 75), (4, 110)])
def test_w1_a_low_yield_stress_does_not_reduce_the_basis(ratio, slenderness):
    '''Pressure and wide stiffened panels need the half-waves of b / t also when the yield stress is low.'''
    config, stiffener = S.S3SolverConfig(), ('T-bar', 300, 12, 150, 20)
    length, width = (800, 800 / ratio) if ratio < 1 else (800 * ratio, 800)
    for make in (lambda **k: s3(length, width, 800 / slenderness, stiffener, **k),
                 lambda **k: u3(length, width, 800 / slenderness, **k)):
        mild, reference, high = [S.plate_mode_pairs(make(fy=fy, sy=100), config) for fy in (235, 355, 690)]
        assert mild == reference
        assert len(high) > len(reference)


MILD = 90 * math.sqrt(355 / 235)


@pytest.mark.parametrize('panel, reference', [
    # Independent equilibrium and membrane yield of the review, 28 x 16 and refined half-waves.
    # Were 1.020133 and 1.008132 with the nominal sigma_x in the plate; reference_path.plate_yield_load gives the ratio for
    # equal axial strain: 1.005698 / 1.016437 and 1.012462 / 1.007795 (28 x 16).
    (replace(s3(1600, 800, 800 / MILD, ('Angle', 220, 10, 90, 14), fy=235, sx=32, sy=-45, tau=58, p=.97),
             yield_stress_stiffener=690), 1.009371),
    (s3(1064, 800, 800 / MILD, ('T-bar', 300, 12, 150, 20), fy=235, sx=7, sy=23, tau=-44, p=.85), 1.012801),
])
def test_w1_mild_steel_with_very_high_pressure(panel, reference):
    '''Was 2.1 and 1.8 % below, the first one a false pass.  The pressure is far above the measured range: marked.'''
    result = solve(panel)
    assert reference * (1 - 1e-2) <= result.ultimate_usage_factor <= reference * (1 + 2e-3)
    assert result.confidence == 'low' and any('pressure-above-measured' in reason for reason in result.confidence_reasons)


def test_w2_pressure_above_the_measured_range_is_marked():
    capacity = 4 * 235 / 80 ** 2
    for factor, marked in ((0, False), (1.5, False), (1.51, True)):
        result = solve(s3(2000, 800, 10, ('T-bar', 300, 12, 150, 20), fy=235, sx=40, p=factor * capacity))
        assert result.valid and any('pressure-above-measured' in reason for reason in result.confidence_reasons) == marked
        assert not marked or result.confidence == 'low'
    # An unstiffened plate with so much pressure is refused.
    assert solve(u3(2000, 800, 10, fy=235, sx=40, p=1.51 * capacity)).invalid_reason == 'pressure'


def test_w3_mark_and_basis_agree_on_wider_than_long():
    '''One rule at length = spacing: a panel within round-off of square is not wider than long.'''
    stiffener = ('T-bar', 300, 12, 150, 20)
    for length, marked in ((800 * (1 - 5e-10), False), (800 * (1 - 1e-6), True)):
        result = solve(s3(length, 800, 16, stiffener, fy=235, sy=100))
        assert any('wider-than-long' in reason for reason in result.confidence_reasons) == marked
        assert result.ultimate_usage_factor == pytest.approx(solve(s3(800, 800, 16, stiffener, fy=235, sy=100)).ultimate_usage_factor, rel=1e-5)


# Review round 7 ------------------------------------------------------------------------------------------------------------
def test_x1_long_plate_just_below_b_t_45():
    '''Independent 1.006495 (51 x 12 half-waves), 1.006589 (59 x 14).  Was 0.996290, a false pass.'''
    factor = solve(u3(4800, 800, 800 / 45, fy=355, sx=170, sy=30, tau=104, p=.35)).ultimate_usage_factor
    assert 1 < factor == pytest.approx(1.006589, rel=6e-3)


def test_x2_pressure_range_of_a_stiffened_panel_uses_the_spacing():
    '''The deflection from pressure is that of a strip between the stiffeners, also when the panel is shorter.'''
    stiffener, capacity = ('T-bar', 300, 12, 150, 20), 4 * 355 * (16 / 1600) ** 2
    for factor, marked in ((1.49, False), (1.51, True)):
        result = solve(s3(800, 1600, 16, stiffener, sx=40, p=factor * capacity))
        assert any('pressure-above-measured' in reason for reason in result.confidence_reasons) == marked

'''
Regression tests for slice c201 of the 2026-12-27 verification of DNV-RP-C201 (October 2010):
A5 (axial tension in the interaction formulas of sec. 7.7 / 8), F3 (lower limit of l_k in eq. (7.74))
and F6 (sec. 6.8 with sigma_y of mixed sign).

Expected values are hand formulas built from section properties computed here (stiffeners), or from
the package's section resistances combined by the elastic rule stated in the test (girders).
'''
import math
import random
import warnings

import pytest

from anybuckling import FlatStru
from anybuckling.prescriptive import plates

E, NU, FY, GAMMA_M = 210000.0, 0.3, 355.0, 1.15
STIFFENED = 'Flat plate, stiffened'
GIRDER = 'Flat plate, stiffened with girder'
UNSTIFFENED = 'Flat plate, unstiffened'
SIDES = ('Overpressure plate side', 'Overpressure stiffener side')


def _panel(domain=STIFFENED, s=800, t=12, l=5000, sx=0.0, sy=0.0, sy2=None, tau=0.0, p=0.0,
           stf=(400, 12, 90, 15, 'T'), gir=(700, 12, 200, 20, 'T'), lg=9000, fy=FY, e=E, gm=GAMMA_M,
           **buckling):
    panel = FlatStru(domain)
    panel.set_material(mat_yield=fy, emodule=e, material_factor=gm, poisson=NU)
    panel.set_plate_geometry(spacing=s, thickness=t, span=l)
    panel.set_stresses(pressure=p, sigma_x1=sx, sigma_x2=sx, sigma_y1=sy,
                       sigma_y2=sy if sy2 is None else sy2, tau_xy=tau)
    if domain != UNSTIFFENED:
        hw, tw, bf, tf, kind = stf
        panel.set_stiffener(hw=hw, tw=tw, bf=bf, tf=tf, stf_type=kind, spacing=s)
    if domain == GIRDER:
        hw, tw, bf, tf, kind = gir
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            panel.set_girder(hw=hw, tw=tw, bf=bf, tf=tf, stf_type=kind, spacing=l, span=lg)
    kwargs = dict(calculation_method='DNV-RP-C201 - prescriptive', buckling_acceptance='ultimate')
    kwargs.update(buckling)
    panel.set_buckling_parameters(**kwargs)
    return panel


def _stiffener_uf(**kw):
    result = _panel(**kw).get_buckling_results()['Stiffener']
    return [result[side] for side in SIDES]


def _section(s, t, hw, tw, b, tf, fy=FY, e=E):
    '''Effective section of sec. 7.3 / Fig. 7-3 for sigma_y = 0 (C_ys = 1, C_xs from eq. (7.14));
    distances from the plate mid-plane.'''
    alpha_p = 0.525 * s / t * math.sqrt(fy / e)
    c_xs = (alpha_p - 0.22) / alpha_p ** 2 if alpha_p > 0.673 else 1.0
    parts = [(c_xs * s * t, 0.0, t), (hw * tw, t / 2 + hw / 2, hw), (b * tf, t / 2 + hw + tf / 2, tf)]
    area = sum(a for a, _, _ in parts)
    zp = sum(a * z for a, z, _ in parts) / area
    inertia = sum(a * (z - zp) ** 2 + a * h ** 2 / 12 for a, z, h in parts)
    zt = t / 2 + hw + tf - zp
    return dict(area=area, zp=zp, w_plate=inertia / zp, w_flange=inertia / zt)


T400 = dict(s=800, t=12, l=5000, stf=(400, 12, 90, 15, 'T'))
T400_GROSS_AREA = 400 * 12 + 90 * 15 + 800 * 12


# A5 - continuous stiffener: with a tensile force the yield resistance replaces N_ks,Rd and N_kp,Rd
@pytest.mark.parametrize('sx', [-100.0, -200.0, -300.0])
@pytest.mark.parametrize('side', ['stiffener side', 'plate side'])
def test_tension_continuous_stiffener_is_not_below_the_elastic_bound(sx, side):
    # Whatever z*, the support and midspan moments add up to M1 + M2 = q l^2/8, so one of the two sections
    # carries at least q l^2/16 on top of the axial tension.
    p, s, l = 0.1405, 800, 5000
    sec = _section(s, 12, 400, 12, 90, 15)
    axial = abs(sx) * T400_GROSS_AREA / (sec['area'] * FY / GAMMA_M)
    bending = p * s * l ** 2 / 16 / (max(sec['w_plate'], sec['w_flange']) * FY / GAMMA_M)
    ufs = _stiffener_uf(sx=sx, p=p, pressure_side=side, **T400)
    assert ufs[0 if side == 'plate side' else 1] >= axial + bending - 1e-9
    assert min(ufs) >= axial - 1e-9


def test_tension_with_pressure_case_from_the_verification_fails():
    # Elastic beam stress alone gives a usage factor above 1 (reported 0.73 before the fix)
    assert max(_stiffener_uf(sx=-200, p=0.1405, pressure_side='stiffener side', **T400)) > 1.2


# A5 - sniped stiffener: N eccentric at z* = z_p, one section, elastic superposition on both fibres
@pytest.mark.parametrize('p, sx', [(0.10, -20.0),     # pressure moment larger than N*z_p
                                   (0.02, -150.0),    # N*z_p larger: the moment changes sign
                                   (0.0, -150.0)])
def test_tension_sniped_stiffener_matches_hand_formula(p, sx):
    s, l = 800, 5000
    sec = _section(s, 12, 400, 12, 90, 15)
    n = sx * T400_GROSS_AREA                                   # negative: tension
    n_rd = sec['area'] * FY / GAMMA_M
    m_flange = sec['w_flange'] * FY / GAMMA_M                  # f_r = f_y: lateral supports every 500 mm
    m_plate = sec['w_plate'] * FY / GAMMA_M
    axial = abs(n) / n_rd

    def uf(flange_tension_moment):
        m = abs(flange_tension_moment)
        if flange_tension_moment >= 0:
            return max(axial + m / m_flange, -axial + m / m_plate)
        return max(-axial + m / m_flange, axial + m / m_plate)

    q = p * s
    ufs = _stiffener_uf(sx=sx, p=p, pressure_side='plate side', stiffener_support='Sniped',
                        stf_dist_between_lateral_supp=500, **T400)
    assert ufs[0] == pytest.approx(uf(q * l ** 2 / 8 + n * sec['zp']), rel=1e-6)
    assert ufs[1] == pytest.approx(uf(n * sec['zp']), rel=1e-6)    # no load on the stiffener side


FLAT_BAR_EXTREME = dict(s=426, t=28.2, l=4694, p=0.373, e=200000, gm=1.3, stf=(121, 22.2, 0, 0, 'FB'),
                        pressure_side='stiffener side')


@pytest.mark.parametrize('case', [FLAT_BAR_EXTREME,
                                  dict(p=0.1405, pressure_side='stiffener side', **T400),
                                  dict(p=0.1, pressure_side='plate side', stiffener_support='Sniped', **T400),
                                  dict(p=0.05, tau=40, **T400)])
def test_usage_factor_is_continuous_at_zero_axial_force_and_never_negative(case):
    at_zero = _stiffener_uf(sx=0.0, **case)
    for compression_or_tension in (1e-4, -1e-4):
        assert _stiffener_uf(sx=compression_or_tension, **case) == pytest.approx(at_zero, rel=1e-3, abs=1e-3)
    for sx in (-1.0, -10.0, -50.0, -150.0, -350.0):
        assert min(_stiffener_uf(sx=sx, **case)) >= 0
    # 1 MPa moves N*z* only; no jump
    assert max(_stiffener_uf(sx=-1.0, **case)) == pytest.approx(max(at_zero), rel=0.06)


# A5 - girders, sec. 8.1
GIRDER_CASE = dict(domain=GIRDER, s=700, t=12, l=3000, p=0.08, stf=(200, 10, 90, 14, 'L'), lg=9000,
                   pressure_side='plate side')


def _girder_data(**kw):
    structure = _panel(**kw)._FlatStructure
    unstiffened = structure.unstiffened_plate_buckling()
    stiffened = structure.stiffened_panel(unstf_pl_data=unstiffened)
    return structure.girder(unstf_pl_data=unstiffened, stf_pl_data=stiffened)


@pytest.mark.parametrize('sy', [-50.0, -100.0])
def test_tension_continuous_girder_is_not_below_the_elastic_bound(sy):
    data = _girder_data(sy=sy, **GIRDER_CASE)
    axial = abs(data['NySd']) / data['NRd']
    bending = data['qSd plate side'] * data['LG'] ** 2 / 16 / max(data['MstRd'], data['MpRd'])
    assert data['UF Cont. plate side'] >= axial + bending - 1e-9
    assert data['UF Cont. girder side'] >= axial - 1e-9
    assert data['UF Cont. plate side'] > 1.0


@pytest.mark.parametrize('sy, p', [(-20.0, 0.08), (-150.0, 0.005)])
def test_tension_sniped_girder_matches_hand_formula(sy, p):
    case = dict(GIRDER_CASE, p=p)
    data = _girder_data(sy=sy, girder_support='Sniped', **case)
    axial = abs(data['NySd']) / data['NRd']

    def uf(flange_tension_moment):
        m = abs(flange_tension_moment)
        if flange_tension_moment >= 0:
            return max(axial + m / data['MstRd'], -axial + m / data['MpRd'])
        return max(-axial + m / data['Ms2Rd'], axial + m / data['MpRd'])

    n_z = data['NySd'] * data['zstar']
    assert data['UF Simplified plate side'] == pytest.approx(
        uf(data['qSd plate side'] * data['LG'] ** 2 / 8 + n_z))
    assert data['UF Simplified girder side'] == pytest.approx(
        uf(-data['qSd girder side'] * data['LG'] ** 2 / 8 + n_z))


def test_girder_usage_factor_is_continuous_at_zero_axial_force():
    for support in ('Continuous', 'Sniped'):
        results = [_panel(sy=sy, girder_support=support, **GIRDER_CASE).get_buckling_results()['Girder']
                   for sy in (-1e-4, 0.0, 1e-4)]
        for side in ('Overpressure plate side', 'Overpressure girder side'):
            assert results[0][side] == pytest.approx(results[1][side], rel=1e-3, abs=1e-3)
            assert results[2][side] == pytest.approx(results[1][side], rel=1e-3, abs=1e-3)


# F3 - eq. (7.74): l_k is not shorter than 0.5 l (both ends fixed)
@pytest.mark.parametrize('p', [0.2123, 0.35, 0.45])
def test_buckling_length_is_limited_to_half_the_span(p):
    case = dict(s=800, t=18, l=2400, sx=160, p=p, stf=(200, 15, 0, 0, 'FB'), pressure_side='plate side')
    sec = _section(800, 18, 200, 15, 0, 0)
    pf = 12 * min(sec['w_plate'], sec['w_flange']) * FY / (2400 ** 2 * 800 * GAMMA_M)      # eq. (7.75)
    assert p > pf                                              # beyond p_f, where (7.74) gives l_k < 0.5 l
    assert _stiffener_uf(**case) == pytest.approx(_stiffener_uf(buckling_length_factor_stf=0.5, **case))


# F6 - sec. 6.8: sigma_y,Sd is not less than 0.75 of the maximum (compressive) stress
@pytest.mark.parametrize('sy1, sy2', [(10.0, -90.0), (-90.0, 10.0)])
def test_mixed_sign_transverse_stress_keeps_three_quarters_of_the_compression(sy1, sy2):
    structure = _panel(UNSTIFFENED, s=800, t=10, l=1600, sy=sy1, sy2=sy2)._FlatStructure
    assert structure.unstiffened_plate_buckling()['sysd'] == pytest.approx(7.5)


# Item 4 - sec. 5: no resistance to lateral pressure left by the in-plane stresses is a failure, not UF 0
@pytest.mark.parametrize('stresses', [dict(sx=400.0),        # von Mises stress above f_y: psi_x = psi_y = 0
                                      dict(sy=420.0)])       # no real psi: sigma_y alone above 2 f_y / sqrt(3)
@pytest.mark.parametrize('domain', [UNSTIFFENED, STIFFENED])
def test_lateral_pressure_without_resistance_fails(domain, stresses):
    panel = _panel(domain, s=800, t=12, l=2400, p=0.05, **stresses)
    data = panel._FlatStructure.unstiffened_plate_buckling()
    assert data['UF Pnt. 5  Lateral loaded plates'] == math.inf
    assert panel.get_buckling_results()['Plate']['Plate buckling'] == math.inf


def test_no_lateral_pressure_and_no_resistance_keeps_zero_usage():
    data = _panel(UNSTIFFENED, s=800, t=12, l=2400, sx=400.0)._FlatStructure.unstiffened_plate_buckling()
    assert data['UF Pnt. 5  Lateral loaded plates'] == 0


# Review round 1, item 1 - yield at the panel edges with the signed membrane stresses. Sec. 6.8 gives the
# stress for the buckling check only; a tensile end may still yield.
def _von_mises_usage(sx, sy, tau=0.0):
    return math.sqrt(sx ** 2 + sy ** 2 - sx * sy + 3 * tau ** 2) * GAMMA_M / FY


@pytest.mark.parametrize('domain', [UNSTIFFENED, STIFFENED, GIRDER])
@pytest.mark.parametrize('sx, sy1, sy2, tau', [
    ((280, 280), 1, -310, 0),          # tensile y end with compressive x
    ((280, 280), -310, 1, 0),
    ((200, -300), -120, -120, 0),      # tensile x edge with compressive y
    ((-300, 200), -120, -120, 0),
    ((200, -300), -150, -150, 0),
    ((100, 100), 320, 100, 40),        # compression everywhere, the peak is above the sec. 6.8 stress
])
def test_plate_usage_covers_membrane_yield_at_every_edge(domain, sx, sy1, sy2, tau):
    panel = _panel(domain, s=300, t=25, l=600, p=0.05, stf=(150, 12, 90, 12, 'T'))
    panel.set_stresses(pressure=0.05, sigma_x1=sx[0], sigma_x2=sx[1], sigma_y1=sy1, sigma_y2=sy2, tau_xy=tau)
    expected = max(_von_mises_usage(x, y, tau) for x in sx for y in (sy1, sy2))
    assert panel.get_buckling_results()['Plate']['Plate buckling'] >= expected - 1e-9


# Review round 1, item 2 - z* from the neutral axis of the shear reduced section that gives the resistances
def _reduced_section(plate_width, t, hw, tw, b, tf):
    '''Plate, web and flange; distances from the plate mid-plane.'''
    parts = [(plate_width * t, 0.0, t), (hw * tw, t / 2 + hw / 2, hw), (b * tf, t / 2 + hw + tf / 2, tf)]
    area = sum(a for a, _, _ in parts)
    zp = sum(a * z for a, z, _ in parts) / area
    inertia = sum(a * (z - zp) ** 2 + a * h ** 2 / 12 for a, z, h in parts)
    return area, zp, inertia / zp, inertia / (t / 2 + hw + tf - zp)


def _sniped_tension_usage(n, q, span, section):
    '''Elastic usage of both fibres at mid-span: tension n at the plate mid-plane (z* = z_p), load on the
    plate side (flange in tension for a positive moment).'''
    area, zp, w_plate, w_flange = section
    axial = abs(n) / area
    moment = q * span ** 2 / 8 - abs(n) * zp
    if moment >= 0:
        stress = max(axial + moment / w_flange, -axial + moment / w_plate)
    else:
        stress = max(-axial - moment / w_flange, axial - moment / w_plate)
    return stress * GAMMA_M / FY


def test_shear_reduced_sniped_stiffener_in_tension():
    s, t, l, hw, tw, b, tf, sx, p = 750, 36, 2000, 350, 16, 90, 12, -134.0, 0.7754991864
    shear_ratio = p * s * l / 2 / ((hw + tf) * tw * FY / (GAMMA_M * math.sqrt(3)))      # eq. (7.76)
    assert 0.5 < shear_ratio < 1
    assert 0.525 * s / t * math.sqrt(FY / E) < 0.673                                    # C_xs = 1
    n = sx * (s * t + hw * tw + b * tf)
    expected = _sniped_tension_usage(n, p * s, l, _reduced_section(s, t, hw, tw * (1 - shear_ratio), b, tf))
    assert expected == pytest.approx(1.228680, rel=1e-5)
    uf = _stiffener_uf(s=s, t=t, l=l, sx=sx, p=p, stf=(hw, tw, b, tf, 'T'), pressure_side='plate side',
                       stiffener_support='Sniped', stf_dist_between_lateral_supp=300)[0]
    assert uf == pytest.approx(expected, rel=1e-6)


def test_shear_reduced_sniped_girder_in_tension():
    s, t, l, lg, hw, tw, b, tf, sy, p = 350, 30, 4000, 3000, 750, 25, 200, 24, -73.0, 0.4748154074
    shear_ratio = p * l * lg / 2 / ((hw + tf) * tw * FY / (GAMMA_M * math.sqrt(3)))
    assert 0.5 < shear_ratio < 1
    n = sy * (l * t + hw * tw + b * tf)                                                 # eq. (8.1)
    _, _, w_plate, w_flange = _reduced_section(0.4 * lg, t, hw, tw * (1 - shear_ratio), b, tf)   # W only, 8.4.2
    area, zp, _, _ = _reduced_section(l, t, hw, tw * (1 - shear_ratio), b, tf)      # le = l: C_xG = C_yG = 1, (8.21)
    expected = _sniped_tension_usage(n, p * l, lg, (area, zp, w_plate, w_flange))
    uf = _panel(GIRDER, s=s, t=t, l=l, sy=sy, p=p, stf=(150, 12, 90, 12, 'T'), gir=(hw, tw, b, tf, 'T'), lg=lg,
                pressure_side='plate side', girder_support='Sniped',
                girder_dist_between_lateral_supp=500).get_buckling_results()['Girder']['Overpressure plate side']
    assert uf == pytest.approx(expected, rel=1e-6)


# Review round 1, item 5 - girder shorter than 2 l: no jump where the girder force changes sign
@pytest.mark.parametrize('support', ['Continuous', 'Sniped'])
def test_short_girder_is_continuous_at_zero_axial_force(support):
    case = dict(domain=GIRDER, s=450, t=25, l=4000, lg=2500, sx=300.0, p=0.04, pressure_side='plate side',
                girder_support=support)
    results = [_panel(sy=sy, **case).get_buckling_results()['Girder'] for sy in (-1e-4, 0.0)]
    for side in ('Overpressure plate side', 'Overpressure girder side'):
        assert results[0][side] == pytest.approx(results[1][side], rel=1e-5, abs=1e-6)


# Review round 2, item 1 - end stresses of opposite sign: the member checks must see the tensile end too.
# sec. 6.8 applied to the tensile end: the stress at l1 = min(l/4, s/2) from it, not below 0.75 of it.
TENSION_END = dict(domain=GIRDER, s=700, t=13, l=1600, lg=900, p=0.08, stf=(250, 16, 125, 20, 'T'),
                   gir=(600, 30, 190, 30, 'T'), pressure_side='plate side', girder_dist_between_lateral_supp=250)
GIRDER_SIDES = ('Overpressure plate side', 'Overpressure girder side')


def _girder_ufs(sy1, sy2, **case):
    result = _panel(sy=sy1, sy2=sy2, **case).get_buckling_results()['Girder']
    return [result[side] for side in GIRDER_SIDES]


@pytest.mark.parametrize('support', ['Continuous', 'Sniped'])
@pytest.mark.parametrize('small', [-1e-5, 1e-5])
def test_girder_keeps_the_tensile_end_when_the_other_end_changes_sign(support, small):
    case = dict(TENSION_END, girder_support=support)
    reference = _girder_ufs(-290, 0.0, **case)
    assert _girder_ufs(-290, small, **case) == pytest.approx(reference, rel=1e-5)
    assert _girder_ufs(small, -290, **case) == pytest.approx(reference, rel=1e-5)


def test_sniped_girder_with_reversing_transverse_stress_matches_hand_formula():
    s, t, l, lg, p = 700, 13, 1600, 900, 0.08
    l1 = min(l / 4, s / 2)
    sigma = min(0.75 * -290.0, -290.0 + (1e-5 + 290.0) * l1 / l)
    n = sigma * (600 * 30 + 190 * 30 + l * t)                                           # eq. (8.1)
    _, _, w_plate, w_flange = _reduced_section(0.4 * lg, t, 600, 30, 190, 30)           # W only, 8.4.2
    area, zp, _, _ = _reduced_section(l, t, 600, 30, 190, 30)                  # le = l in tension, (8.21)
    expected = _sniped_tension_usage(n, p * l, lg, (area, zp, w_plate, w_flange))
    assert expected > 1.2
    uf = _girder_ufs(-290, 1e-5, girder_support='Sniped', **TENSION_END)[0]
    assert uf == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize('support', ['Continuous', 'Sniped'])
@pytest.mark.parametrize('small', [-1e-5, 1e-5])
@pytest.mark.parametrize('side', ['plate side', 'stiffener side'])
def test_stiffener_keeps_the_tensile_edge_when_the_other_edge_changes_sign(support, small, side):
    def ufs(sx1, sx2):
        panel = _panel(p=0.02, pressure_side=side, stiffener_support=support, **T400)
        panel.set_stresses(pressure=0.02, sigma_x1=sx1, sigma_x2=sx2, sigma_y1=0, sigma_y2=0, tau_xy=0)
        result = panel.get_buckling_results()['Stiffener']
        return [result[key] for key in SIDES]

    reference = ufs(-300, 0.0)
    assert max(reference) > 1                       # |N| alone exceeds N_Rd of the effective section
    assert ufs(-300, small) == pytest.approx(reference, rel=1e-5)
    assert ufs(small, -300) == pytest.approx(reference, rel=1e-5)


def test_mixed_sign_usage_is_not_below_the_tensile_end_alone():
    mixed = _panel(sy=120, sy2=-290, **TENSION_END).get_buckling_results()
    # sec. 6.8 at the tensile end: -290 + 410 * 350/1600 = -200.3, so 0.75 * 290 = 217.5 governs
    one = _panel(sy=0.75 * -290, **TENSION_END).get_buckling_results()
    for member, keys in (('Stiffener', SIDES), ('Girder', GIRDER_SIDES)):
        for key in keys:
            assert mixed[member][key] >= one[member][key] * (1 - 1e-9)


# Review round 2, item 2 - sec. 7.8: the section is reduced only if V_Sd > 0.5 V_Rd
def _pressure_at_half_shear(load_area, web_area, shear_of):
    '''Pressure giving V_Sd / V_Rd = 0.5 exactly in floating point, searched in the last digits.'''
    p = 0.5 * web_area * FY / (GAMMA_M * math.sqrt(3)) / load_area
    candidates = [p]
    low = high = p
    for _ in range(40):
        low, high = math.nextafter(low, 0), math.nextafter(high, math.inf)
        candidates += [low, high]
    return next(q for q in candidates if shear_of(q) == 0.5)


def test_stiffener_at_half_shear_resistance_is_not_reduced():
    s, t, l, hw, tw, b, tf = 512, 36, 2048, 350, 16, 90, 12

    def data(p):
        structure = _panel(s=s, t=t, l=l, sx=-134, p=p, stf=(hw, tw, b, tf, 'T'), pressure_side='plate side',
                           stiffener_support='Sniped', stf_dist_between_lateral_supp=300)._FlatStructure
        return structure.stiffened_panel(unstf_pl_data=structure.unstiffened_plate_buckling())

    p = _pressure_at_half_shear(s * l / 2, (hw + tf) * tw, lambda q: data(q)['UF Shear force'])
    assert data(p)['UF simply supported plate side'] == pytest.approx(
        data(p * (1 - 1e-9))['UF simply supported plate side'], rel=1e-6)


def test_girder_at_half_shear_resistance_is_not_reduced():
    l, lg, hw, tw, tf = 4000, 3000, 750, 25, 24

    def data(p):
        return _girder_data(domain=GIRDER, s=350, t=30, l=l, sy=-73, p=p, stf=(150, 12, 90, 12, 'T'), gir=(hw, tw, 200, tf, 'T'),
                            lg=lg, pressure_side='plate side', girder_support='Sniped',
                            girder_dist_between_lateral_supp=500)

    p = _pressure_at_half_shear(l * lg / 2, (hw + tf) * tw, lambda q: data(q)['UF shear force'])
    assert data(p)['UF Simplified plate side'] == pytest.approx(
        data(p * (1 - 1e-9))['UF Simplified plate side'], rel=1e-6)


# Review round 3, item 1 - (7.10): p0 = 0 only if sigma_y is in tension along the whole panel, and (8.3): the
# girder p0 comes from the compression in the x-direction, also in the evaluation of the tensile side.
def test_tensile_side_keeps_the_equivalent_pressure_of_the_transverse_compression():
    s, t, l, hw, tw, b, tf, sx, p = 500, 24, 4000, 400, 12, 90, 15, -165.0, 0.2175
    l1 = min(l / 4, s / 2)
    sysd = min(0.75 * -80.0, -80.0 + 160.0 * l1 / l)                              # sec. 6.8, tensile end
    c_ys = min(1.0, 0.5 * (math.sqrt(4 - 3 * (sysd / FY) ** 2) + sysd / FY))      # eq. (7.15)
    area, zp, w_plate, w_flange = _reduced_section(s * c_ys, t, hw, tw, b, tf)    # C_xs = 1
    _, zp_full, w_full, _ = _reduced_section(s, t, hw, tw, b, tf)
    inertia_full = w_full * zp_full
    k_c = 2 * (1 + math.sqrt(1 + 10.9 * inertia_full / (t ** 3 * s)))
    c_0 = w_flange * FY * 8.9 / (k_c * E * t ** 2 * s)                            # eq. (7.11), sniped
    p0 = (0.6 + 0.4 * -1.0) * c_0 * 80.0                                          # eq. (7.9), psi = -1
    assert p0 == pytest.approx(0.018158, rel=1e-3) and p > p0
    n_rd = area * FY / GAMMA_M
    axial = sx * (s * t + hw * tw + b * tf) / n_rd                                # negative: tension
    moment = (p + p0) * s * l ** 2 / 8 - axial * n_rd * zp
    expected = max(axial + moment / (w_flange * FY / GAMMA_M), -axial + moment / (w_plate * FY / GAMMA_M))
    assert expected == pytest.approx(1.007572, rel=1e-5)
    panel = _panel(s=s, t=t, l=l, sx=sx, sy=80, sy2=-80, p=p, stf=(hw, tw, b, tf, 'T'),
                   pressure_side='stiffener side', stiffener_support='Sniped', stf_dist_between_lateral_supp=300)
    result = panel.get_buckling_results()['Stiffener']['Overpressure stiffener side']
    assert result == pytest.approx(expected, rel=1e-6)


def test_tensile_x_side_of_the_girder_keeps_the_equivalent_pressure_of_the_compression():
    s, t, l, lg = 700, 12, 3000, 9000
    structure = _panel(GIRDER, s=s, t=t, l=l, lg=lg, p=0.08, stf=(200, 10, 90, 14, 'L'))._FlatStructure
    structure.Plate.sigma_x1, structure.Plate.sigma_x2 = 100, -150
    data = structure.unstiffened_plate_buckling()
    stiffened = structure.stiffened_panel(unstf_pl_data=data)
    tensile_side = dict(data, **data['member sigma_x'][1])
    result = structure.girder(unstf_pl_data=tensile_side, stf_pl_data=stiffened)
    per_length = t + (200 * 10 + 90 * 14) / s
    p0 = max(0.02 * per_length / l * 100,
             0.4 * per_length / (700 * (1 - s / lg)) * FY / E * (lg / l) ** 2 * 100)          # eq. (8.3)
    assert result['p0'] == pytest.approx(p0)


# Review round 3, item 2 - the optimiser's early returns report under the same keys as the ordinary result
@pytest.mark.parametrize('member, key, kwargs', [
    ('Stiffener', 'Shear capacity', dict(s=512, t=36, l=2048, sx=-134, p=2.0, stf=(350, 16, 90, 12, 'T'),
                                         stiffener_support='Sniped')),
    ('Stiffener', 'Resistance between stiffeners', dict(s=800, t=12, l=3000, sy=200.0)),
    ('Girder', 'Shear capacity', dict(domain=GIRDER, s=700, t=30, l=4000, lg=9000, p=0.5, gir=(300, 8, 90, 12, 'T'),
                                      stf=(400, 20, 150, 20, 'T'))),
])
def test_early_return_of_the_optimiser_uses_the_result_keys(member, key, kwargs):
    structure = _panel(**kwargs)._FlatStructure
    ordinary = structure.plate_buckling()
    optimising = structure.plate_buckling(optimizing=True)
    assert ordinary[member][key] > 1
    assert optimising[member][key] == pytest.approx(ordinary[member][key])
    for name in ('Stiffener', 'Girder'):
        assert set(optimising[name]) == set(ordinary[name])


# Owner decision 2026-12-27 (a): continuous member in tension, z* = 0 (7.7.1: 'always allowed')
def _continuous_tension_usage(axial_ratio, m1, m2, flange_support, flange_midspan, flange_tension, plate):
    '''Elastic usage of the support and mid-span sections, load on the plate side, z* = 0: the support
    moment m1 compresses the flange, the mid-span moment m2 puts it in tension.'''
    axial = abs(axial_ratio)
    support = max(-axial + m1 / flange_support, axial + m1 / plate)
    midspan = max(axial + m2 / flange_tension, -axial + m2 / plate)
    return max(support, midspan)


@pytest.mark.parametrize('sx, p', [(-100.0, 0.1405), (-20.0, 0.1405), (-200.0, 0.02)])
def test_tension_continuous_stiffener_uses_z_star_zero(sx, p):
    s, l = 800, 5000
    sec = _section(s, 12, 400, 12, 90, 15)
    w_flange, w_plate = sec['w_flange'] * FY / GAMMA_M, sec['w_plate'] * FY / GAMMA_M
    expected = _continuous_tension_usage(sx * T400_GROSS_AREA / (sec['area'] * FY / GAMMA_M), p * s * l ** 2 / 12,
                                         p * s * l ** 2 / 24, w_flange, w_flange, w_flange, w_plate)
    uf = _stiffener_uf(sx=sx, p=p, pressure_side='plate side', stf_dist_between_lateral_supp=500, **T400)[0]
    assert uf == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize('sy', [-20.0, -100.0])
def test_tension_continuous_girder_uses_z_star_zero(sy):
    data = _girder_data(sy=sy, **GIRDER_CASE)
    q, span = data['qSd plate side'], data['LG']
    expected = _continuous_tension_usage(data['NySd'] / data['NRd'], q * span ** 2 / 12, q * span ** 2 / 24,
                                         data['Ms1Rd'], data['Ms2Rd'], data['MstRd'], data['MpRd'])
    assert data['UF Cont. plate side'] == pytest.approx(expected, rel=1e-9)


# Owner decision 2026-12-27 (b): in compression z* is the exact minimum of the maximum of the linear equations
def test_least_maximum_of_linear_functions_is_not_above_a_dense_grid():
    rng = random.Random(1)
    for _ in range(200):
        lines = [(rng.uniform(-1, 1), rng.uniform(-0.02, 0.02)) for _ in range(rng.randint(1, 4))]
        lo, hi = -rng.uniform(1, 400), rng.uniform(1, 80)

        def values(x):
            return [a + b * x for a, b in lines]

        grid = min(max(values(lo + (hi - lo) * i / 4000)) for i in range(4001))
        exact = plates._least_maximum(values, lo, hi)
        assert grid - 0.02 * (hi - lo) / 4000 <= exact <= grid + 1e-12


def _codex_optimiser_case(sy2):
    panel = _panel(s=941, t=27, l=1818, fy=315, gm=1.0, p=0.0648, stf=(208.3, 12.1, 98.6, 11.5, 'L'),
                   pressure_side='both sides', min_lat_press_adj_span=0.0189,
                   fabrication_method_stiffener='cold formed')
    panel.set_stresses(pressure=0.0648, sigma_x1=127, sigma_x2=-110.7, sigma_y1=-129.2, sigma_y2=sy2, tau_xy=-82.8)
    return panel


def test_z_star_search_has_no_jump_between_nearly_identical_inputs():
    # sigma_y2 just below zero: sigma_y in tension along the whole panel, compression side of sigma_x alone
    structure = _codex_optimiser_case(-1e-5)._FlatStructure
    data = structure.stiffened_panel(unstf_pl_data=structure.unstiffened_plate_buckling())
    assert data['UF Stiffener side'] == pytest.approx(0.756137, rel=1e-5)     # also by a dense grid over z*
    # the panel check adds the tensile side of sigma_x (z* = 0), and is continuous at sigma_y2 = 0
    reported = [_codex_optimiser_case(sy2).get_buckling_results()['Stiffener']['Overpressure stiffener side']
                for sy2 in (-1e-5, 1e-5)]
    assert reported[0] == pytest.approx(reported[1], rel=1e-5)


def test_z_star_search_is_stable_for_a_continuous_stiffener_with_reversing_stresses():
    def uf(sy2):
        panel = _panel(s=795, t=18.3, l=2284, fy=460, e=200000, p=0.0865, stf=(333.7, 8.9, 40.3, 24.6, 'L-bulb'),
                       pressure_side='both sides', stf_dist_between_lateral_supp=1804,
                       fabrication_method_stiffener='cold formed')
        panel.set_stresses(pressure=0.0865, sigma_x1=251.8, sigma_x2=-239.4, sigma_y1=-89.6, sigma_y2=sy2,
                           tau_xy=-75.2)
        return panel.get_buckling_results()['Stiffener']['Overpressure plate side']

    values = [uf(sy2) for sy2 in (-1e-2, -1e-3, -1e-6, 0.0, 1e-6, 1e-3)]
    assert values == pytest.approx([values[0]] * len(values), rel=1e-4)


# Owner decision 2026-12-27: the plate alone where a sniped stiffener ends, reported outside the usage factors
SNIPED_END = dict(s=300, t=20, l=1200, stf=(150, 40, 0, 0, 'FB'), stiffener_support='Sniped')


@pytest.mark.parametrize('domain', [STIFFENED, GIRDER])
@pytest.mark.parametrize('sx', [-175.0, 175.0])
def test_plate_at_a_sniped_stiffener_end_carries_the_whole_axial_force(domain, sx):
    results = _panel(domain, sx=sx, **SNIPED_END).get_buckling_results()
    sigma_plate = sx * (150 * 40 + 300 * 20) / (300 * 20)                       # N_Sd / (s t)
    assert results['Local buckling']['Sniped end plate yield'] == pytest.approx(
        _von_mises_usage(sigma_plate, 0.0))
    assert results['Local buckling']['Sniped end plate yield'] == pytest.approx(1.133803, rel=1e-6)
    if sx < 0:
        assert max(results['Stiffener'].values()) == pytest.approx(0.937847, rel=1e-5)
    assert set(results) == {'Plate', 'Stiffener', 'Girder', 'Local buckling'}
    for member in ('Plate', 'Stiffener', 'Girder'):                             # not part of any usage factor
        assert all(uf < 1.0 for uf in results[member].values()) or sx > 0


@pytest.mark.parametrize('sx1, sx2', [(100.0, -175.0), (-175.0, 100.0)])
def test_sniped_end_plate_yield_covers_both_edges_and_both_ends(sx1, sx2):
    panel = _panel(**SNIPED_END)
    panel.set_stresses(pressure=0, sigma_x1=sx1, sigma_x2=sx2, sigma_y1=60, sigma_y2=-80, tau_xy=30)
    expected = max(_von_mises_usage(sx * 2, sy, 30) for sx in (sx1, sx2) for sy in (60, -80))
    assert panel.get_buckling_results()['Local buckling']['Sniped end plate yield'] == pytest.approx(expected)


def test_continuous_stiffener_has_no_sniped_end_check():
    case = dict(SNIPED_END, stiffener_support='Continuous')
    assert 'Sniped end plate yield' not in _panel(sx=-175, **case).get_buckling_results()['Local buckling']


# Review round 4 - clause 5 with varying stresses, lateral support distance zero, crossing found without underflow
def _clause5_usage(s, t, l, sx, sy, tau, p, fy, gamma_m):
    '''DNV-RP-C201 (5.1)-(5.4) for one point of the plate.'''
    sj2 = (sx ** 2 + sy ** 2 - sx * sy + 3 * tau ** 2) / fy ** 2
    root_y, root_x = (1 - 0.75 * (v / fy) ** 2 - 3 * (tau / fy) ** 2 for v in (sx, sy))
    if sj2 >= 1 or min(root_x, root_y) <= 0:
        return math.inf
    psi_y, psi_x = (1 - sj2) / math.sqrt(root_y), (1 - sj2) / math.sqrt(root_x)
    return p / (4 * fy / gamma_m * (t / s) ** 2 * (psi_y + (s / l) ** 2 * psi_x))


@pytest.mark.parametrize('sx, sy, tau, p, gamma_m, reference', [
    ((-130, -130), (80, -80), 0, 0.416, 1.15, 1.028201),        # reference values of the independent review
    ((-355, -355), (-100, 0), 0, 0.03, 1.0, math.inf),
    ((60, -90), (40, 40), 30, 0.2, 1.15, None),
    ((-90, 60), (40, 10), 30, 0.2, 1.15, None),
    ((50, 50), (30, 30), 20, 0.2, 1.15, None)])
def test_plate_pressure_check_covers_every_corner(sx, sy, tau, p, gamma_m, reference):
    panel = _panel(UNSTIFFENED, s=600, t=12, l=2400, p=p)
    panel.set_material(mat_yield=FY, emodule=E, material_factor=gamma_m, poisson=0.3)
    panel.set_stresses(pressure=p, sigma_x1=sx[0], sigma_x2=sx[1], sigma_y1=sy[0], sigma_y2=sy[1], tau_xy=tau)
    expected = max(_clause5_usage(600, 12, 2400, x, y, tau, p, FY, gamma_m) for x in sx for y in sy)
    if reference is not None:
        assert expected == pytest.approx(reference, abs=1e-6)
    uf = panel._FlatStructure.unstiffened_plate_buckling()['UF Pnt. 5  Lateral loaded plates']
    assert uf == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('name', ['stf_dist_between_lateral_supp', 'girder_dist_between_lateral_supp'])
def test_lateral_support_distance_zero_is_refused(name):
    with pytest.raises(ValueError, match=name):
        _panel(GIRDER, s=700, t=20, l=3000, lg=6000, p=.025, sy=-20, **{name: 0})


def test_least_maximum_finds_a_crossing_of_tiny_slopes():
    from anybuckling.prescriptive.plates import _least_maximum
    assert _least_maximum(lambda z: [1e-170 * z, -1e-170 * z], -1, 1) == 0

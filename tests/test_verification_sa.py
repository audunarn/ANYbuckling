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

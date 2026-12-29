'''
Tripping of the stiffener in a stiffened panel (S3), verification of 2026-12-28.

The plate holds the stiffener against rotation, less and less as it approaches its own buckling load; the web bends in
series with it; the frames give sin(m pi x / L), m = 1, 2, 3 ...; the section properties are those of the real section.

Expected values come from closed forms, a finite strip solution (strip_reference.py) and solid finite elements, never from the
solver under test.  MPa, mm, compression positive.
'''
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from strip_reference import CoupledStrips, strip_model, tripping_factor
from test_verification_sa import E, NU, s3, scale_size, section, solve

G = E / 2 / (1 + NU)


def reference(panel, **config):
    return S._stiffener_torsional_reference(panel, S.S3SolverConfig(**config))


def rigidity(thickness):
    return E * thickness ** 3 / 12 / (1 - NU ** 2)


def plate_stress(thickness, width):
    return math.pi ** 2 * E / 12 / (1 - NU ** 2) * (thickness / width) ** 2


def stiffener_stress(panel):
    plate = panel.stiffener_spacing * panel.plate_thickness
    return panel.axial_stress - NU * panel.mean_transverse_stress * plate / section(panel).area


# --- restraint from the plate --------------------------------------------------------------------------------------

def plate_moment(d, s, k, nx, ny, alike):
    '''Moment per unit rotation of a hinged line between two bays, from the four boundary conditions of each bay.'''
    roots = np.roots([d, 0, ny - 2 * d * k * k, 0, d * k ** 4 - nx * k * k]).astype(complex) * (1 + np.arange(4) * 1e-8)
    ends = np.array([np.ones(4), np.exp(roots * s), roots, roots * np.exp(roots * s)])
    shape = np.linalg.solve(ends, np.array([0, 0, 1, 1 if alike else -1], complex))
    return (-2 * d * (roots ** 2 @ shape)).real


@pytest.mark.parametrize('alike', [False, True])
@pytest.mark.parametrize('nx, ny', [(0, 0), (0.5, 0), (0, 0.5), (0.3, 0.6), (0.9, -0.5), (-1, 0.7)])
def test_restraint_from_the_plate_is_the_exact_strip_solution(nx, ny, alike):
    '''nx and ny as shares of the buckling load of the simply supported plate in this half-wave.'''
    d, s = rigidity(14), 700.0
    for length in (3000.0, 1100.0, 400.0):
        k = math.pi / length
        full = d * (k * k + (math.pi / s) ** 2) ** 2
        loads = nx * full / k ** 2, ny * full / (math.pi / s) ** 2
        got = S._plate_rotational_restraint(d, s, np.array([k]), *loads, alike)
        assert got[0] == pytest.approx(plate_moment(d, s, k, *loads, alike), rel=1e-6)


def test_restraint_from_the_plate_closed_forms():
    d, s = rigidity(14), 700.0
    long = np.array([1e-7])
    assert S._plate_rotational_restraint(d, s, long, 0, 0)[0] == pytest.approx(4 * d / s, rel=1e-5)
    assert S._plate_rotational_restraint(d, s, long, 0, 0, True)[0] == pytest.approx(12 * d / s, rel=1e-5)


def test_restraint_is_gone_when_the_plate_buckles():
    '''Zero at the load of the simply supported plate, which is the local mode the solver has (flat bar: no factor 1.10), and it
    does not come back at higher loads.'''
    panel = s3(2800, 700, 14, ('Flatbar', 150, 12, 0, 0), sx=60, sy=40)
    d, config = rigidity(14), S.S3SolverConfig()
    modes = [q for q in S.build_ritz_modes(panel, S.build_section_properties(panel), config) if q.family == 'local' and q.n == 1]
    assert len(modes) > 2
    for mode in modes:
        load = mode.linear_stiffness / mode.geometric_stiffness
        at = lambda share: S._plate_rotational_restraint(d, 700.0, np.array([mode.kx]), share * load * 60 * 14, share * load * 40 * 14)[0]
        assert at(0.0) > at(0.5) > at(0.999) > 0
        assert at(1 - 1e-6) < 1e-4 * at(0.0)
        assert [at(share) for share in (1.0, 1.001, 2, 5, 20, 300)] == [pytest.approx(0, abs=1e-6 * at(0.0))] * 6


# --- limits of the critical stress ---------------------------------------------------------------------------------

@pytest.mark.parametrize('length', [1500, 3000])
def test_without_plate_stiffness_the_stiffener_trips_freely(length):
    '''Stocky web, plate buckled long before: (G It + E Iw k^2) / Ip about the root, one half-wave over the whole span.'''
    h, tw, b, tf = 120, 12, 90, 9
    panel = s3(length, 700, 2, ('T-bar', h, tw, b, tf), sx=100, sy=100)
    z = 1 + h + tf / 2
    torsion = (h * tw ** 3 + b * tf ** 3 * (1 - 0.63 * tf / b)) / 3
    warping = tf * b ** 3 / 12 * z ** 2 + h ** 3 * tw ** 3 / 36
    polar = tw * ((1 + h) ** 3 - 1) / 3 + b * tf * z ** 2 + tf * b ** 3 / 12
    got = reference(panel)
    assert got['half_waves'] == 1
    assert got['critical_stress'] == pytest.approx((G * torsion + E * warping * (math.pi / length) ** 2) / polar, rel=0.01)


@pytest.mark.parametrize('plate, coefficient', [(0.5, 0.425), (200, 1.28)])
def test_buckling_of_the_web_alone(plate, coefficient):
    '''Long flat bar, outer edge free, inner edge hinged (plate buckled) or clamped (very thick plate): Timoshenko and Gere.'''
    h, tw = 200, 8
    panel = s3(4000, 700, plate, ('Flatbar', h, tw, 0, 0), sx=10, sy=10 if plate < 1 else 0)
    expected = coefficient * plate_stress(tw, h)
    # the hinged bar has one half-wave: + (h / L)^2
    expected += (h / 4000) ** 2 * plate_stress(tw, h) if plate < 1 else 0
    assert reference(panel)['critical_stress'] == pytest.approx(expected, rel=0.03)


def test_rigid_plate_clamps_the_web():
    '''T-bar on a very thick plate: web cantilever 3 Dw / h with the flange as a beam; half-waves from the lowest energy.'''
    h, tw, b, tf, length = 400, 8, 160, 20, 6000
    got = reference(s3(length, 700, 250, ('T-bar', h, tw, b, tf), sx=100))
    y = np.linspace(0, 1, 2001)
    shape = 1.5 * y ** 2 - 0.5 * y ** 3  # cantilever with an end load
    area = lambda f: float(((f[1:] + f[:-1]) / 2).sum() * (y[1] - y[0]))
    # bounds: flange twist free (its lever tf / 2 and stiffness left out) and web twist left out
    candidates = [(E * tf * b ** 3 / 12 * k ** 4 + 3 * rigidity(tw) / h ** 3) / (k ** 2 * (b * tf + h * tw * area(shape ** 2)))
                  for k in math.pi / length * np.arange(1, 9)]
    assert 1.0 < got['critical_stress'] / min(candidates) < 1.25
    assert abs(got['half_waves'] - 1 - int(np.argmin(candidates))) <= 1


# --- independent solutions -----------------------------------------------------------------------------------------

def test_strip_reference_knows_the_closed_forms():
    '''Rigid movements cost nothing; the simply supported plate and the free flat bar come out.'''
    (stiffness, *_), _, _ = strip_model(700, 14, ('Angle', 300, 11, 90, 16), 1e-9)
    size = stiffness.shape[0]
    for start in range(3):
        move = np.zeros(size)
        move[start::4] = 1
        assert move @ stiffness @ move < 1e-6 * np.abs(np.diag(stiffness)).max()
    got, waves = tripping_factor(4000, 700, 200, ('Flatbar', 200, 8, 0, 0), 1e-6, 1, waves=range(9, 16))
    assert got == pytest.approx(1.28 * plate_stress(8, 200), rel=0.01)


PANELS = [  # length, spacing, plate, stiffener, sigma_x, sigma_y
    (3000, 760, 26, ('T-bar', 355, 12, 120, 15), 130, 0),
    (3000, 760, 26, ('T-bar', 355, 12, 120, 15), 130, -130),
    (4100, 810, 45, ('T-bar', 330, 12, 100, 15), 220, 0),
    (4100, 810, 45, ('T-bar', 330, 12, 100, 15), 150, 100),
    (4500, 770, 31, ('T-bar', 810, 12, 200, 30), 170, 0),
    (4500, 770, 31, ('T-bar', 810, 12, 200, 30), 170, 150),
    (3800, 930, 20, ('T-bar', 595, 14, 160, 45), 210, 0),
    (6000, 700, 28, ('T-bar', 250, 10, 100, 12), 150, 0),
    (4200, 780, 17, ('Angle', 500, 12.5, 120, 25), 100, 0),
    (4900, 860, 27, ('Angle', 350, 11.5, 120, 18), 140, 0),
    (4900, 860, 27, ('Angle', 350, 11.5, 120, 18), 140, -160),
    (3500, 660, 43, ('Angle', 375, 11.5, 120, 20), 150, 0),
    (2500, 700, 25, ('Flatbar', 220, 12, 0, 0), 150, 0),
    (2500, 700, 25, ('Flatbar', 220, 12, 0, 0), 150, -50),
]


@pytest.mark.parametrize('length, spacing, plate, stiffener, sx, sy', PANELS)
def test_tripping_factor_against_finite_strips(length, spacing, plate, stiffener, sx, sy):
    panel = s3(length, spacing, plate, stiffener, sx=sx, sy=sy)
    stress = stiffener_stress(panel)
    waves = range(1, 9) if stiffener[0] != 'Flatbar' else range(1, 13)
    expected, _ = tripping_factor(length, spacing, plate, stiffener, sx, stress, sy, waves)
    got = S._stiffener_torsional_buckling(panel)['factor']
    assert 0.92 * expected <= got <= 1.06 * expected


def test_plate_near_its_own_buckling_load_does_not_hold_the_stiffener():
    '''The unsafe side: transverse compression, tripping load of the finite strips; the plate as if unloaded would hold much more.'''
    lost = 0
    strips = CoupledStrips(2600, 700, 20, ('T-bar', 250, 10, 110, 14), range(1, 9))
    for transverse in (0, 20, 30, 40):
        panel = s3(2600, 700, 20, ('T-bar', 250, 10, 110, 14), sx=60, sy=transverse)
        expected, waves = tripping_factor(2600, 700, 20, ('T-bar', 250, 10, 110, 14), 60, stiffener_stress(panel), transverse)
        assert math.isfinite(expected) and waves >= 1  # a mode was found
        got = S._stiffener_torsional_buckling(panel)['factor']
        assert got <= 1.05 * expected
        # not below the lowest mode of any kind, here buckling of the plate itself
        assert got >= 0.97 * strips.factor(1.5 * expected, 60, transverse)
        unloaded = replace(panel, transverse_stress_1=0.0, transverse_stress_2=0.0)
        lost += got * stiffener_stress(panel) < 0.8 * reference(unloaded)['critical_stress']
    assert lost


# 20-node solid elements (CalculiX), elastic buckling, two spans, table of work/fe-tripping of 2026-12-28: 38 panels chosen and calculated
# before they were compared with the solver (32 tripping, 6 mixed with plate or web buckling) and 9 older ones.  Lowest mode in which the web
# top moves sideways.  The last mesh refinement changed them by up to 1.9 %, always downwards, hence 5 %.
# length, spacing, plate, stiffener, sigma_x, sigma_y, tau, load factor
SOLIDS = [
    (2400, 800, 34, ('T-bar', 350, 11, 100, 14), 100, 0, 0, 6.628),
    (6000, 850, 25, ('T-bar', 700, 13, 180, 25), 100, 0, 0, 3.19),
    (4800, 700, 26, ('Angle', 450, 11, 90, 14), 100, 0, 0, 5.049),
    (3600, 650, 28, ('L-bulb', 260, 10, 40, 22), 100, 0, 0, 6.509),
    (3000, 700, 30, ('Flatbar', 250, 14, 0, 0), 100, 0, 0, 7.003),
    (4800, 800, 28, ('Flatbar', 300, 16, 0, 0), 100, 0, 0, 6.112),
    (3500, 750, 18, ('T-bar', 450, 12, 150, 20), 100, -60, 0, 4.954),
    (4500, 800, 24, ('L-bulb', 400, 12, 55, 30), 100, -100, 0, 3.824),
    (2700, 900, 22, ('Angle', 350, 10, 90, 13), 80, -120, 0, 6.574),
    (2500, 600, 15, ('Flatbar', 220, 12, 0, 0), 100, -50, 0, 5.025),
    (4200, 800, 20, ('T-bar', 500, 12, 120, 20), 100, 0, 60, 4.153),
    (3300, 750, 20, ('Angle', 400, 11, 100, 14), 100, -40, 60, 6.448),
    (2700, 600, 17, ('L-bulb', 300, 10, 50, 22), 100, 0, -60, 4.933),
    (3000, 850, 18, ('T-bar', 420, 11, 120, 16), 100, 0, 0, 4.231),
    (4000, 900, 20, ('Angle', 550, 12, 120, 18), 100, 0, 0, 4.177),
    (5200, 850, 19, ('L-bulb', 430, 13, 60, 32), 100, 0, 0, 3.71),
    (3500, 850, 18, ('Flatbar', 280, 15, 0, 0), 100, 0, 0, 3.279),
    (5000, 700, 14, ('T-bar', 400, 11, 100, 15), 100, 0, 0, 3.585),
    (3600, 800, 20, ('T-bar', 450, 11, 150, 18), 100, 25, 0, 3.733),
    (3000, 750, 20, ('Angle', 430, 11, 90, 16), 100, 20, 0, 4.284),
    (4200, 700, 22, ('L-bulb', 370, 12, 48, 27), 100, 30, 0, 4.082),
    (2800, 700, 18, ('Flatbar', 260, 13, 0, 0), 100, 20, 0, 3.685),
    (2200, 900, 32, ('T-bar', 650, 11, 150, 20), 100, 40, 0, 5.114),
    (4500, 800, 22, ('Angle', 450, 11, 120, 16), 100, 20, 40, 4.937),
    (5400, 750, 18, ('T-bar', 300, 11, 100, 14), 100, -30, 50, 6.93),
    (4800, 650, 20, ('Flatbar', 220, 13, 0, 0), 100, 0, 50, 5.943),
    (3400, 800, 20, ('T-bar', 430, 11, 110, 16), 100, 15, 0, 4.064),
    (4400, 750, 20, ('Angle', 480, 12, 110, 16), 100, 0, 30, 5.865),
    (3000, 700, 20, ('L-bulb', 340, 11, 50, 26), 100, 20, 0, 4.221),
    (3800, 700, 20, ('Flatbar', 270, 14, 0, 0), 100, 0, -30, 4.916),
    (4200, 800, 22, ('T-bar', 480, 11, 130, 16), 100, 0, 0, 4.496),
    (3600, 750, 22, ('T-bar', 500, 11, 140, 18), 100, 25, 0, 3.797),
    (4000, 800, 24, ('Angle', 520, 11, 120, 16), 100, 20, 0, 4.596),
    (4400, 750, 23, ('L-bulb', 430, 12, 55, 30), 100, 20, 0, 3.764),
    (3200, 700, 22, ('Flatbar', 300, 14, 0, 0), 100, 0, 0, 4.541),
    (5200, 900, 26, ('T-bar', 600, 12, 140, 18), 100, 15, 0, 3.659),
    (3600, 800, 24, ('Flatbar', 300, 13, 0, 0), 100, 10, 0, 4.24),
    (3400, 700, 20, ('Angle', 470, 10.5, 100, 14), 100, 30, 0, 3.907),
    (3000, 700, 36, ('L-bulb', 280, 12, 52, 29.703), 240, 0, 0, 3.572),
    (4200, 780, 17, ('Angle', 500, 12.5, 120, 25), 100, 0, 0, 4.632),
    (3000, 760, 26, ('T-bar', 355, 12, 120, 15), 130, 0, 0, 6.328),
    (3800, 930, 20, ('T-bar', 595, 14, 160, 45), 210, 0, 0, 1.908),
    (4500, 770, 31, ('T-bar', 810, 12, 200, 30), 170, 0, 0, 1.848),
    (2400, 750, 44, ('L-bulb', 160, 9, 31, 15.464), 150, 0, 0, 7.805),
    (4100, 810, 45, ('T-bar', 330, 12, 100, 15), 220, 0, 0, 3.64),
    (2500, 780, 42, ('L-bulb', 260, 14, 62, 29.183), 210, 0, 0, 5.71),
    (4900, 860, 27, ('Angle', 350, 11.5, 120, 18), 140, 0, 0, 6.038),
]


@pytest.mark.parametrize('length, spacing, plate, stiffener, sx, sy, tau, expected', SOLIDS)
def test_tripping_factor_against_solid_elements(length, spacing, plate, stiffener, sx, sy, tau, expected):
    panel = s3(length, spacing, plate, stiffener, sx=sx, sy=sy, tau=tau)
    assert S._stiffener_torsional_buckling(panel)['factor'] == pytest.approx(expected, rel=0.05)


# --- behaviour -----------------------------------------------------------------------------------------------------

def random_panel(r, **loads):
    kind = r.choice(['Flatbar', 'T-bar', 'Angle', 'L-bulb'])
    height, web = r.uniform(120, 600), r.uniform(8, 15)
    stiffener = (kind, min(height, 18 * web), web, 0, 0) if kind == 'Flatbar' else (kind, height, web, r.uniform(80, 180), r.uniform(12, 25))
    return s3(r.uniform(1500, 6000), r.uniform(500, 900), r.uniform(10, 40), stiffener, **loads)


def test_thicker_plate_never_lowers_and_more_compression_never_raises():
    '''A thicker plate holds better.  The hinge at its mid-plane moves away from the web, though: where the plate holds nothing the
    polar inertia grows, by the third power of the lever at most.'''
    r = random.Random(3)
    for _ in range(60):
        panel = random_panel(r, sx=100, sy=r.choice([0, r.uniform(-60, 60)]), tau=r.choice([0, r.uniform(0, 60)]))
        alone = replace(panel, transverse_stress_1=0.0, transverse_stress_2=0.0, shear_stress=0.0)
        thicknesses = np.linspace(5, 50, 10)
        factors = [reference(replace(alone, plate_thickness=t))['critical_stress'] for t in thicknesses]
        levers = (panel.stiffener_height + thicknesses / 2) ** 3
        slack = 1e-9 if panel.stiffener_type in ('Flatbar', 'T-bar') else 0.02  # one-sided flange: moves the plate vertically too
        assert all(b >= a * (1 - slack) for a, b in zip(factors * levers, (factors * levers)[1:])), panel
        k = math.pi / panel.length * np.arange(1, 9)
        held = [S._plate_rotational_restraint(rigidity(t), panel.stiffener_spacing, k, 100 * t, 0) for t in thicknesses]
        assert np.all(np.diff(held, axis=0) >= 0)
        for name in ('transverse', 'shear'):
            values = []
            for stress in (0, 20, 40, 80, 160, 320):
                change = dict(shear_stress=stress) if name == 'shear' else dict(transverse_stress_1=stress, transverse_stress_2=stress)
                values.append(reference(replace(panel, **change))['critical_stress'])
            assert all(b <= a * (1 + 1e-9) for a, b in zip(values, values[1:])), (panel, name)
        assert reference(replace(panel, shear_stress=-panel.shear_stress)) == reference(panel)


def test_one_sided_flange_is_not_the_flange_of_a_tee():
    '''Same dimensions: bent about the web line the one-sided flange is stiffer (up to 4 times), and it moves vertically as well.'''
    for length in (2000, 3000, 4500):
        tee, angle = (reference(s3(length, 700, 20, (kind, 300, 11, 120, 16), sx=100)) for kind in ('T-bar', 'Angle'))
        assert 1.05 < angle['critical_stress'] / tee['critical_stress'] < 2.5


def test_tripping_is_independent_of_units_and_of_the_load_level():
    panel = s3(3300, 720, 18, ('Angle', 320, 11, 110, 16), sx=90, sy=50, sy2=20, tau=30)
    base = reference(panel)
    for scale in (0.001, 25.4):
        scaled = reference(scale_size(panel, scale))
        assert scaled['critical_stress'] == pytest.approx(base['critical_stress'], rel=1e-7)
        assert scaled['half_waves'] == base['half_waves']
    tenfold = replace(panel, axial_stress=900.0, transverse_stress_1=500.0, transverse_stress_2=200.0, shear_stress=300.0)
    assert reference(tenfold)['critical_stress'] == pytest.approx(base['critical_stress'], rel=1e-7)


def test_ends_of_unequal_transverse_stress_can_be_exchanged():
    panel = s3(5200, 700, 20, ('T-bar', 250, 10, 100, 12), sx=120, sy=60, sy2=-40)
    turned = replace(panel, transverse_stress_1=-40.0, transverse_stress_2=60.0)
    assert reference(turned) == reference(panel)


# --- the same mode in the yield check ------------------------------------------------------------------------------

def warping_stress(panel, m, stress, critical):
    '''E times the curvature of the flange times the distance of its edge; rotation 1e-4 L / (m h) before the load.'''
    zf, k = panel.stiffener_height + panel.flange_thickness / 2, m * math.pi / panel.length
    edge = panel.flange_width / 2
    return E * edge * zf * 1e-4 * panel.length / m / panel.stiffener_height * k ** 2 * stress / (critical - stress)


def test_tripping_stress_has_the_half_waves_of_the_mode():
    '''The mode that buckles first has the stress of the rule; other half-wave numbers count where theirs is larger (round 1, item 3).'''
    waves = set()
    for length in (2000, 3000, 4500, 6000, 9000):
        panel = s3(length, 810, 45, ('T-bar', 330, 12, 100, 15), sx=220)
        torsion = S._stiffener_torsional_deformation_stress(panel, S.build_section_properties(panel), 220.0, S.S3SolverConfig())
        mode = reference(panel)
        waves.add(mode['half_waves'])
        expected = warping_stress(panel, mode['half_waves'], 220.0, mode['critical_stress'])
        assert torsion['wave_stresses'][mode['half_waves'] - 1] == pytest.approx(expected, rel=1e-9)
        assert expected <= torsion['stress'] < 1.6 * expected
    assert len(waves) >= 3


def test_shape_of_the_tripping_stress():
    '''sin(m pi x / L) up to the first crest, then the envelope; symmetric; nothing at the frames.'''
    x = np.linspace(0, 1, 121)
    for m in (1, 2, 3, 5):
        shape = S._tripping_stress_shape(m, x)
        assert shape == pytest.approx(shape[::-1])
        assert shape[0] == 0 and shape[60] == 1
        assert np.all(shape >= np.abs(np.sin(m * math.pi * x)) - 1e-12)
        outer = x <= 0.5 / m
        assert shape[outer] == pytest.approx(np.sin(m * math.pi * x[outer]))


def test_no_tripping_stress_at_the_frame(monkeypatch):
    '''The frame holds the section: with a large support moment the flange at the frame has the axial and the bending stress only.
    Elastic moments: near yield the flange passes moment on to midspan (test_verification_hinge.py).'''
    monkeypatch.setattr(S, 'ELASTIC_MOMENTS_UP_TO', math.inf)
    panel = s3(3000, 760, 26, ('T-bar', 355, 12, 120, 15), sx=100, p=0.5)
    sec_ = S.build_section_properties(panel)
    config = S.S3SolverConfig()
    modes = S.build_ritz_modes(panel, sec_, config)
    state = S.yield_utilization(panel, sec_, sec_, modes, [0.0] * len(modes), 1.0, config)
    stress = state['stiffener_induced_stress']
    assert state['torsional_deformation_stress'] > 0.1
    assert stress['position'] == 0
    u = math.pi / 2 * math.sqrt(100 * sec_.area * 3000 ** 2 / (math.pi ** 2 * E * sec_.inertia_x))
    moment = 0.5 * 760 * 3000 ** 2 / 12 * 3 * (1 - u / math.tan(u)) / u ** 2
    assert stress['stress'] == pytest.approx(100 + moment * sec_.top_distance / sec_.inertia_x, rel=1e-6)


def test_shed_stress_without_axial_compression_uses_the_weakest_plate():
    '''sigma_x = 0: the buckled plate sheds compression into the stiffener and no longer holds it.  The limit of small axial stress.'''
    panel = s3(3000, 700, 10, ('T-bar', 300, 11, 100, 14), sy=100)
    tiny = replace(panel, axial_stress=30.0 + 1e-3)  # the strain of the plate takes 30 x A_p / A from the stiffener
    assert stiffener_stress(panel) < 0 < stiffener_stress(tiny)
    assert reference(panel)['critical_stress'] == pytest.approx(reference(tiny)['critical_stress'], rel=1e-3)


def test_restraint_factor_scales_the_reference_and_is_one():
    panel = s3(3000, 700, 14, ('T-bar', 300, 11, 100, 14), sx=100)
    assert S.S3SolverConfig().torsional_restraint_factor == 1
    assert reference(panel, torsional_restraint_factor=0.5)['critical_stress'] == pytest.approx(0.5 * reference(panel)['critical_stress'])


# --- options, off by default ---------------------------------------------------------------------------------------

def test_options_are_off_by_default():
    config = S.S3SolverConfig()
    assert (config.continuous_pressure_side, config.continuous_bow_amplification) == ('both', 'global')
    for name in ('continuous_pressure_side', 'continuous_bow_amplification'):
        with pytest.raises(ValueError):
            S.S3SolverConfig(**{name: 'other'})


@pytest.mark.parametrize('sx', [60, -60])
def test_option_pressure_side_of_a_continuous_panel(sx):
    '''No bow, no tripping stress.  p s L^2 / 12 at the frame, half of it with the other sign at midspan (axial force left out by
    the small length).  Pressure on the plate side compresses the flange at the frame.'''
    base = s3(1200, 600, 14, ('T-bar', 250, 12, 120, 14), sx=sx, p=0.6)
    sec_ = section(base)
    moment = 0.6 * 600 * 1200 ** 2 / 12
    ratios = {}
    for side in ('plate', 'stiffener', 'both'):
        panel = replace(base, pressure_side=side)
        config = S.S3SolverConfig(continuous_pressure_side='panel', torsional_imperfection_scale=0.0)
        properties = S.build_section_properties(panel)
        modes = S.build_ritz_modes(panel, properties, config)
        state = S.yield_utilization(panel, properties, properties, modes, [0.0] * len(modes), 1.0, config)
        ratios[side] = state['stiffener_induced'], state['plate_induced']
        signs = {'plate': (1,), 'stiffener': (-1,), 'both': (1, -1)}[side]
        flange = max(abs(sx + sign * m * sec_.top / sec_.inertia) for sign in signs for m in (moment, -moment / 2)) / 355
        plate = max(abs(sx - sign * m * sec_.bottom / sec_.inertia) for sign in signs for m in (moment, -moment / 2)) / 355
        assert ratios[side] == pytest.approx((flange, plate), rel=0.01)
    assert ratios['both'][0] == pytest.approx(max(ratios['plate'][0], ratios['stiffener'][0]))
    assert abs(ratios['plate'][0] - ratios['stiffener'][0]) > 0.05


def test_option_bow_amplified_by_the_axial_force():
    '''N L / 1000 / (1 - N / F_E), as a sniped stiffener has it; the transverse stress has no part in it.'''
    panel = s3(3000, 700, 14, ('T-bar', 250, 12, 120, 14), sx=80, sy=60)
    sec_ = section(panel)
    force, euler = 80 * sec_.area, math.pi ** 2 * E * sec_.inertia / 3000 ** 2
    properties = S.build_section_properties(panel)
    moment = lambda q: S._stiffener_lateral_deformation_moment(q, properties, 1.0, 1.5, 'stiffener')['moment']
    assert moment(panel) == pytest.approx(force * 3 / (1 - force / euler), rel=1e-9)
    assert moment(replace(panel, axial_stress=-80.0)) == 0
    assert solve(panel, continuous_bow_amplification='stiffener').ultimate_usage_factor < solve(panel).ultimate_usage_factor

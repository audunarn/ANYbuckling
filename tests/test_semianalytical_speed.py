'''
The fast parts of the semi-analytical solver against direct ones (2026-12-30).

The references are dense sums and exact matrices, written out here.  Stresses in
MPa, lengths in mm, compression positive.
'''
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from anybuckling.semianalytical import solver as S

T = dict(stiffener_type='T-bar', stiffener_height=450.0, web_thickness=12.0, flange_width=200.0, flange_thickness=20.0)
FLAT = dict(stiffener_type='Flatbar', stiffener_height=150.0, web_thickness=12.0, flange_width=0.0, flange_thickness=0.0)


def s3(length, spacing, t, fy=355.0, sx=0.0, sy=0.0, sy2=None, tau=0.0, p=0.0, end='Cont', stiffener=T):
    return S.S3PanelInput(length=length, stiffener_spacing=spacing, plate_thickness=t, stiffener_boundary=end,
                          yield_stress_plate=fy, yield_stress_stiffener=fy, axial_stress=sx, transverse_stress_1=sy,
                          transverse_stress_2=sy if sy2 is None else sy2, shear_stress=tau, pressure=p,
                          in_plane_support='Integrated', **stiffener)


PANELS = {
    'slender': s3(2400, 700, 8, sx=100, sy=20, tau=15, p=0.02),
    'uneven': s3(2400, 700, 8, sx=100, sy=30, sy2=-10, tau=40, p=0.02, fy=315.0),
    'no shear': s3(3000, 750, 7, sx=80, sy=25, fy=235.0),
    'sniped': s3(2400, 700, 9, sx=90, sy=20, tau=20, end='Sniped', stiffener=FLAT),
}


def runtime(panel, imperfect=True):
    config = S.S3SolverConfig()
    section = S.build_section_properties(panel)
    bare = S._build_ritz_runtime(panel, S.build_ritz_modes(panel, section, config, plate_imperfection=()), config)
    shape = S._plate_imperfection_shapes(panel, bare.modes, 'local', config.plate_imperfection_breadth_fraction * panel.width)[0]
    return S._runtime_with_plate_imperfection(bare, shape * imperfect), config


def fields():
    '''A field with coupled harmonics, and the one of a sniped panel with the bar in its edges.'''
    run, _ = runtime(PANELS['slender'])
    yield run.membrane
    local = [mode for mode in run.modes if mode.family == 'local']
    panel = PANELS['slender']
    field = S.build_membrane_field(local, panel.length, panel.width, panel.plate_thickness, 210000.0,
                                   [mode.imperfection for mode in local], (0.0, 0.5, 1.0))
    yield S._with_imperfection_offset(S._with_edge_bar(field, local, panel.length, 5600.0, 9000.0),
                                      [mode.imperfection for mode in local])


# --- membrane energy ----------------------------------------------------------------------------------------------

def deflections(field):
    '''One with every class of modes, and one with each class alone.'''
    r, count = np.random.default_rng(3), field.coupling_shape[1]
    yield r.normal(size=count)
    for kind in range(4):
        shape = r.normal(size=count) * (field.mode_classes == kind)
        if shape.any():
            yield shape


def test_force_and_stiffness_match_the_dense_sums():
    for field in fields():
        c, energy = field.coupling, field.energy_matrix
        for w in deflections(field):
            gradient = np.einsum('hij,j->hi', c, w)
            a = gradient @ w - field.imperfection_offset
            force = 2 * (energy @ a) @ gradient
            tangent = 4 * gradient.T @ energy @ gradient + 2 * np.einsum('h,hij->ij', energy @ a, c)
            found = S._membrane_state_python(field, w)
            for value, expected in zip(found, (a, force, tangent)):
                assert np.abs(value - expected).max() <= 1e-11 * np.abs(expected).max()


def test_derivative_of_the_stiffness_matches_the_dense_sum():
    run, config = runtime(PANELS['uneven'])
    path = S._LoadPath(run, config)
    r = np.random.default_rng(4)
    y, change = r.normal(size=len(path.size)), r.normal(size=len(path.size) + 1)
    residual = path.equations(y, 0.7)
    field, total, step = run.membrane, (y + path.offset) * path.size, change[:-1] * path.size
    c, energy = field.coupling, field.energy_matrix
    g, dg = np.einsum('hij,j->hi', c, total), np.einsum('hij,j->hi', c, step)
    product = 4 * dg.T @ energy @ g
    expected = product + product.T + 2 * np.einsum('h,hij->ij', energy @ (2 * g @ step), c)
    expected = expected * path.size[:, None] * path.size - change[-1] * path.geometric
    for state in (path.state(y, 0.7, *residual[1:3]), path.state(y, 0.7, np.asarray(residual[1]), residual[2])):
        found = np.asarray(path.tangent_rate(state, change))
        assert np.abs(found - expected).max() <= 1e-11 * np.abs(expected).max()


def test_factor_of_the_membrane_energy():
    '''Also where the energy matrix is singular but for round-off; one that is really indefinite is refused.'''
    singular = 0
    for name in PANELS:
        field = runtime(PANELS[name])[0].membrane
        harmonics = np.arange(len(field.p_counts))
        factor = S._energy_factor(field, harmonics).toarray()
        size = np.sqrt(field.energy_matrix.diagonal())
        matrix = field.energy_matrix / size / size[:, None]
        assert np.abs((factor / size).T @ (factor / size) - matrix).max() <= 1e-12
        singular += np.linalg.eigvalsh(matrix)[0] < 1e-14
    assert singular
    pair = np.argwhere(np.triu(field.energy_matrix, 1))[0]
    broken = field.energy_matrix.copy()
    broken[pair[0], pair[1]] = broken[pair[1], pair[0]] = 1.01 * size[pair[0]] * size[pair[1]]
    with pytest.raises(np.linalg.LinAlgError):
        S._energy_factor(replace(field, energy_matrix=broken), harmonics)


def test_symmetry_is_widened_for_a_deflection_without_it():
    '''As beyond a bifurcation: a start with one class of modes, then a state with all of them.'''
    run, config = runtime(PANELS['no shear'])
    path = S._LoadPath(run, config)
    r = np.random.default_rng(5)
    inside, everywhere = r.normal(size=len(path.size)), r.normal(size=len(path.size))
    inside[path.view.outside] = 0.0
    narrow = path.equations(inside, 0.4)
    assert len(narrow[1].blocks) > 1 and path.view.outside.any()
    fresh = S._LoadPath(run, config)
    fresh._hold(everywhere)
    for y in (everywhere, inside):
        for a, b in zip(path.equations(y, 0.4)[:3], fresh.equations(y, 0.4)[:3]):
            assert np.abs(np.asarray(a) - np.asarray(b)).max() <= 1e-11 * np.abs(np.asarray(b)).max()
        assert not path.view.outside.any()
    assert np.abs(np.asarray(narrow[1]) - np.asarray(path.equations(inside, 0.4)[1])).max() <= 1e-11 * np.abs(np.asarray(narrow[1])).max()


# --- stress check -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', PANELS)
def test_section_ratio_matches_the_sums_at_every_station(name):
    panel = PANELS[name]
    run, config = runtime(panel)
    r = np.random.default_rng(6)
    x, y = run.membrane.grid_x_fractions * panel.length, run.membrane.grid_y_fractions * panel.width
    t, fy = panel.plate_thickness, panel.yield_stress_plate
    for size in (0.02, 0.3, 1.5):
        q = r.normal(size=len(run.modes)) * size * t / np.asarray([mode.m**2 + mode.n**2 for mode in run.modes])
        field = run.membrane
        second = S._membrane_stress_components(field, S._membrane_amplitudes(field, q + run.imperfection))
        first = S.applied_plate_stress_field(panel, field.grid_x_fractions, field.grid_y_fractions)
        share = S._plate_transverse_strain_share(panel)
        load = 0.8
        nx = load * (first[0] + share * first[1]) + second[0]
        ny = load * first[1] + second[1]
        nxy = load * panel.shear_stress + second[2]
        stiffness = 210000.0 * t**3 / 12 / (1 - 0.3**2)
        bx, by, bxy = (np.zeros(len(x)) for _ in range(3))
        for a, mode in zip(q, run.modes):
            bx += stiffness * a * mode.kx**2 * np.sin(mode.kx * x) * np.sin(mode.ky * y)
            by += stiffness * a * mode.ky**2 * np.sin(mode.kx * x) * np.sin(mode.ky * y)
            bxy -= stiffness * a * mode.kx * mode.ky * np.cos(mode.kx * x) * np.cos(mode.ky * y)
        bx, by, bxy = (4 * value / t**2 for value in (bx, by, bxy))

        def ratio(n):
            mx, my, mxy = bx + n * by, by + n * bx, (1 - n) * bxy
            both = nx * mx + ny * my - 0.5 * (nx * my + ny * mx) + 3 * nxy * mxy
            return math.sqrt((nx**2 - nx * ny + ny**2 + 3 * nxy**2 + mx**2 - mx * my + my**2 + 3 * mxy**2
                              + abs(both) / math.sqrt(3)).max()) / fy

        found = S._plate_section_ratio(panel, run.modes, q, load, config, run)
        membrane = math.sqrt((nx**2 - nx * ny + ny**2 + 3 * nxy**2).max()) / fy
        lowest = min(ratio(0.0), ratio(1.0), minimize_scalar(ratio, bounds=(0, 1), method='bounded', options=dict(xatol=1e-9)).fun)
        assert found == pytest.approx(max(membrane, lowest), rel=1e-4)
        assert found >= max(membrane, lowest) * (1 - 1e-9)


# --- checks of a step ---------------------------------------------------------------------------------------------

def exact(bound, state, matrix):
    return S._is_positive_definite(np.asarray(state.tangent) + matrix)


@pytest.mark.parametrize('name', PANELS)
def test_a_bound_never_accepts_what_the_exact_matrix_does_not(monkeypatch, name):
    '''Every yes on the path of a panel, and for rates and corrections made larger until the answer is no.'''
    seen = {True: 0, False: 0}
    stays, small = S._StepBound.stays_stable, S._StepBound.correction_is_small

    def watched_rate(self, state, rate, distance):
        for factor in (1.0, 3.0, 10.0, 100.0):
            answer = stays(self, state, factor * rate, distance)
            seen[answer] += 1
            if answer:
                change = distance * np.asarray(self.path.tangent_rate(state, factor * rate))
                assert np.linalg.eigvalsh(np.asarray(state.tangent) + change)[0] > 0
        return stays(self, state, rate, distance)

    def watched_correction(self, state, correction):
        for factor in (1.0, 10.0, 100.0, 1000.0):
            answer = small(self, state, factor * correction)
            seen[answer] += 1
            if answer:
                step, tangent = factor * correction, np.asarray(state.tangent)
                after = self.path.equations(state.y + step[:-1], state.load + step[-1])[1]
                inverse_root = np.linalg.inv(np.linalg.cholesky(tangent))
                part = np.linalg.eigvalsh(inverse_root @ (np.asarray(after) - tangent) @ inverse_root.T)
                assert np.abs(part).max() <= S.PATH_STIFFNESS_CHANGE
        return small(self, state, correction)

    monkeypatch.setattr(S._StepBound, 'stays_stable', watched_rate)
    monkeypatch.setattr(S._StepBound, 'correction_is_small', watched_correction)
    S._MEMBRANE_FIELD_CACHE.clear()
    assert S.solve_s3_panel(PANELS[name]).valid
    assert seen[True] > 20 and seen[False] > 20


def test_the_bound_of_the_bilinear_form_holds_and_is_not_loose_everywhere():
    '''2 B(u, v) = T(u + v) - T(u) - T(v) + T(0) for the membrane part T of the stiffness, with one mode, two and all.'''
    run, config = runtime(PANELS['uneven'])
    path = S._LoadPath(run, config)
    r, count, closest = np.random.default_rng(7), len(path.size), 0.0
    path._hold(np.ones(count))
    bound = S._StepBound.__new__(S._StepBound)
    bound.norms = path.norms()
    stiffness = lambda w: np.asarray(path.equations(w - path.offset, 0.0)[1])
    singles = list(np.eye(count))
    pairs = [(u, u) for u in singles] + [(singles[k], singles[k + 1]) for k in range(15)]
    pairs += [(r.normal(size=count), r.normal(size=count)) for _ in range(4)] + [(singles[0], r.normal(size=count))]
    for u, v in pairs:
        form = stiffness(u + v) - stiffness(u) - stiffness(v) + stiffness(0.0 * u)
        largest = np.abs(np.linalg.eigvalsh(form)).max()
        limit, = bound._products(bound._sizes(u), bound._sizes(v))
        assert largest <= limit * (1 + 1e-9)
        closest = max(closest, largest / limit)
    # 0.298 for the first mode.
    assert closest > 0.25


def test_a_bound_that_is_not_a_number_is_a_no():
    blocks = lambda: [np.eye(3), np.eye(2)]
    hold = lambda *bounds: S._StepBound._holds(None, blocks(), bounds)
    assert hold(0.5, 0.5) and not hold(0.5, 1.5) and not hold(math.nan, 0.5) and not hold(0.5, math.inf)


def test_bounds_do_not_change_the_result(monkeypatch):
    '''Without them the exact matrices decide every step.'''
    for panel in (PANELS['uneven'], PANELS['sniped']):
        S._MEMBRANE_FIELD_CACHE.clear()
        fast = S.solve_s3_panel(panel).to_dict()
        with monkeypatch.context() as patch:
            patch.setattr(S._StepBound, 'of', staticmethod(lambda *args: None))
            S._MEMBRANE_FIELD_CACHE.clear()
            assert repr(S.solve_s3_panel(panel).to_dict()) == repr(fast)


# --- steps that were taken before ---------------------------------------------------------------------------------

def count_solves(monkeypatch):
    calls, solve = [], S._LoadPath.solve
    monkeypatch.setattr(S._LoadPath, 'solve', lambda *args, **kw: calls.append(1) or solve(*args, **kw))
    return calls


@pytest.mark.parametrize('name', ['slender', 'no shear', 'sniped'])
def test_known_steps_give_the_same_result_to_the_last_digit(monkeypatch, name):
    '''With fy and fy / 1.15, as a panel with pressure is solved, in both orders and with other panels in between.'''
    panel = PANELS[name]
    low = replace(panel, yield_stress_plate=panel.yield_stress_plate / 1.15,
                  yield_stress_stiffener=panel.yield_stress_stiffener / 1.15)
    other = replace(panel, pressure=panel.pressure * (1 + 1e-15) + 1e-17, axial_stress=np.nextafter(panel.axial_stress, 0))
    calls, alone, solves = count_solves(monkeypatch), {}, {}
    for key, item in (('panel', panel), ('low', low), ('other', other)):
        S._MEMBRANE_FIELD_CACHE.clear()
        calls.clear()
        alone[key] = repr(S.solve_s3_panel(item).to_dict())
        solves[key] = len(calls)
    for order in (('panel', 'low', 'other', 'panel'), ('low', 'panel', 'other', 'low')):
        S._MEMBRANE_FIELD_CACHE.clear()
        calls.clear()
        for key in order:
            assert repr(S.solve_s3_panel(dict(panel=panel, low=low, other=other)[key]).to_dict()) == alone[key]
        assert len(calls) < 0.8 * sum(solves[key] for key in order)


def test_known_steps_belong_to_one_problem():
    '''Any other number in the equations or the settings is another problem.'''
    run, config = runtime(PANELS['slender'])
    path = S._LoadPath(run, config)
    path.known_steps['mark'] = 1
    assert S._LoadPath(run, config).known_steps == {'mark': 1}
    nudged = lambda values: values * (1 + np.finfo(float).eps * 2)
    slope = np.ones(len(path.size))
    for other in (
        S._LoadPath(replace(run, pressure=nudged(run.pressure)), config),
        S._LoadPath(replace(run, geometric=nudged(run.geometric)), config),
        S._LoadPath(replace(run, linear=nudged(run.linear)), config),
        S._LoadPath(replace(run, imperfection=nudged(run.imperfection)), config),
        S._LoadPath(run, replace(config, newton_tolerance=2e-7)),
        S._LoadPath(run, replace(config, newton_max_iterations=config.newton_max_iterations + 1)),
        S._LoadPath(run, config, slope, 0.4),
        S._LoadPath(run, config, slope, 0.5),
    ):
        assert not other.known_steps


def test_known_steps_do_not_pile_up():
    run, config = runtime(PANELS['slender'])
    for k in range(S.KNOWN_PATHS + 10):
        S._LoadPath(replace(run, pressure=run.pressure * (1 + k)), config).known_steps
    assert len(run.membrane.views['steps']) == S.KNOWN_PATHS


def test_a_known_state_has_the_stiffness_of_the_solved_one():
    run, config = runtime(PANELS['uneven'])
    path = S._LoadPath(run, config)
    y, load, tangent, gradient = path.solve(np.zeros(len(path.size)), 0.5)
    known = S._KnownState(path, y, load, gradient, None)
    path.reduced = True
    path._hold(np.ones(len(y)))
    view = path.view
    assert np.array_equal(np.asarray(known.tangent), np.asarray(tangent))
    assert path.reduced and path.view is view


# --- numbers before this change (95d7f7e) -------------------------------------------------------------------------
BEFORE = [
    # usage factors (ultimate, elastic), collapse state, confidence
    (dict(length=3748, stiffener_spacing=697, plate_thickness=23.6, stiffener_type='L-bulb',
          stiffener_boundary='Cont', stiffener_height=282, web_thickness=11.8, flange_width=31,
          flange_thickness=19.0, yield_stress_plate=235, yield_stress_stiffener=235, axial_stress=-188,
          pressure=0.094, pressure_side='plate'),
     0.9240807224542268, None, 'major-yield', 'medium'),
    # usage factors (ultimate, elastic), collapse state, confidence
    (dict(length=1000.0, stiffener_spacing=700.0000000000002, plate_thickness=10.0, stiffener_type='T-bar',
          stiffener_boundary='Cont', stiffener_height=200.0, web_thickness=8.0, flange_width=100.0,
          flange_thickness=10.0, yield_stress_plate=308.69565217391306, yield_stress_stiffener=308.69565217391306,
          axial_stress=126.45738577422394, transverse_stress_1=10.770370729269557,
          transverse_stress_2=8.050154753920998, shear_stress=6.133465252595306, pressure=0.018099450000000003,
          plate_corrosion_addition=2.0, web_corrosion_addition=2.0, flange_corrosion_addition=2.0,
          pressure_side='plate'),
     0.5563126452499073, 0.7622164733573955, 'major-yield', 'medium'),
    # usage factors (ultimate, elastic), collapse state, confidence
    (dict(length=625.0, stiffener_spacing=625.0, plate_thickness=6.0, stiffener_type='T-bar',
          stiffener_boundary='Cont', stiffener_height=120.0, web_thickness=7.0, flange_width=25.0,
          flange_thickness=7.0, yield_stress_plate=235.0, yield_stress_stiffener=235.0,
          axial_stress=-11.16413449986487, transverse_stress_1=-1.4511795486626138,
          transverse_stress_2=-0.017091953123260114, shear_stress=2.7225124572808426, plate_corrosion_addition=2.0,
          web_corrosion_addition=2.0, flange_corrosion_addition=2.0, pressure_side='stiffener'),
     0.05320882658297643, 0.022679246123371053, 'major-yield', 'medium'),
    # usage factors (ultimate, elastic), collapse state, confidence
    (dict(length=625.0, stiffener_spacing=625.0, plate_thickness=6.0, stiffener_type='T-bar',
          stiffener_boundary='Sniped', stiffener_height=120.0, web_thickness=7.0, flange_width=25.0,
          flange_thickness=7.0, yield_stress_plate=235.0, yield_stress_stiffener=235.0,
          axial_stress=0.07721036080866621, transverse_stress_1=-0.2387521164656046,
          transverse_stress_2=1.9811233177559813, shear_stress=0.46781412725365734, pressure=0.014077350000000006,
          plate_corrosion_addition=2.0, web_corrosion_addition=2.0, flange_corrosion_addition=2.0,
          pressure_side='plate'),
     0.015084098526990629, 0.020634341047119645, 'major-yield', 'medium'),
    # usage factors (ultimate, elastic), collapse state, confidence
    (dict(length=2777.777999999998, stiffener_spacing=625.0, plate_thickness=6.0, stiffener_type='T-bar',
          stiffener_boundary='Cont', stiffener_height=120.0, web_thickness=7.0, flange_width=25.0,
          flange_thickness=7.0, yield_stress_plate=235.0, yield_stress_stiffener=235.0,
          axial_stress=-13.0145253441953, transverse_stress_1=-0.7471168316717226,
          transverse_stress_2=1.9788307254202666e-09, shear_stress=2.677536166531261, pressure=0.014077349999999966,
          plate_corrosion_addition=2.0, web_corrosion_addition=2.0, flange_corrosion_addition=2.0,
          pressure_side='plate'),
     0.06136988663087996, 0.03724496584816609, 'major-yield', 'medium'),
    # usage factors (ultimate, elastic), collapse state, confidence
    (dict(length=3000.0, stiffener_spacing=700.0000000000001, plate_thickness=10.0, stiffener_type='T-bar',
          stiffener_boundary='Sniped', stiffener_height=200.0, web_thickness=8.0, flange_width=100.0,
          flange_thickness=10.0, yield_stress_plate=355.0, yield_stress_stiffener=355.0,
          axial_stress=163.1817138988111, transverse_stress_1=15.951422671103346,
          transverse_stress_2=18.168329155243207, shear_stress=8.770556266099033, pressure=0.01809945000000002,
          plate_corrosion_addition=2.0, web_corrosion_addition=2.0, flange_corrosion_addition=2.0,
          pressure_side='plate'),
     1.120656282495002, 1.0742247773829547, 'sniped-plate', 'medium'),
]


@pytest.mark.parametrize('values, ultimate, elastic, state, confidence', BEFORE)
def test_results_are_those_of_before(values, ultimate, elastic, state, confidence):
    '''Panels of two barges and a finite element series: the usage factors of the solver before it was made faster.'''
    none = dict(transverse_stress_1=0.0, transverse_stress_2=0.0, shear_stress=0.0, pressure=0.0,
                in_plane_support='Integrated')
    result = S.solve_s3_panel(S.S3PanelInput(**{**none, **values}))
    assert result.ultimate_usage_factor == pytest.approx(ultimate, rel=1e-9)
    assert result.elastic_buckling_usage_factor == (None if elastic is None else pytest.approx(elastic, rel=1e-9))
    assert (result.diagnostics['collapse_state'], result.confidence) == (state, confidence)

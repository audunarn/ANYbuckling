'''
The semi-analytical S3/U3 method for a panel of a larger structure: which panels and stresses are solved, for anybuckling.panels.

The method takes one stress along the stiffener, a linear variation across it, one shear and one pressure on a known side. Every end of
what varies over the panel is solved, and the highest usage factor counts. See the top of panels.py for the rules.
'''
import math
from dataclasses import replace

from .panels import (_LEAST, PLATE_YIELD, SEMI_ANALYTICAL, SEMI_ANALYTICAL_EDITION, PanelCheck, Refusal, _models, _pressures,
                     _refused as _refused_by)
from .semianalytical import (S3PanelInput, S3SolverConfig, U3PanelInput, solve_s3_panel, solve_u3_panel, validate_s3_input,
                             validate_u3_input)
from .semianalytical.solver import _design_tripping_usage

#: The names of the ways that a panel fails, from the solver's collapse_state.
STATES = {
    'major-yield': 'Stiffened panel: yield while it buckles',
    'first-yield': 'Plate: yield while it buckles',
    'global-stability-loss': 'Stiffened panel: buckling as a whole',
    'global-column-elastic-cap': 'Stiffened panel: buckling as a whole',
    'local-stability-loss': 'Panel: local buckling',
    'plate-under-pressure': 'Plate between stiffeners: pressure and stresses',
    'sniped-plate': 'Plate where the stiffener ends',
}
PRESSURE_ALONE = 'Panel: pressure alone'
TRIPPING = 'Stiffener: tripping under pressure'

_KINDS = {'T': 'T-bar', 'L': 'Angle', 'L-bulb': 'L-bulb', 'FB': 'Flatbar'}
_CONFIG = S3SolverConfig(include_solver_diagnostics=False)
_REASONS = {
    'aspect ratio': 'the length and the width of the panel differ too much, or a stiffener is too short',
    'slenderness': 'the plate, the web of the stiffener or the whole stiffener is too slender',
    'web-flange-ratio': 'the flange of the stiffener is too slender, or too narrow for its web',
    'non-convergence': 'the calculation did not converge',
    'no-collapse-within-load-range': 'the panel did not fail within the range of loads that is calculated',
    'undetermined-buckling-factor': 'the elastic buckling stress could not be found',
}
#: No answer, though the method covers the panel.
_FAILED = ('non-convergence', 'undetermined-buckling-factor', 'no-collapse-within-load-range', 'no valid number')
_DOUBTS = {
    'very-slender-plate': 'the plate is very slender',
    'pressure-above-measured-range': 'the pressure is higher than in the comparisons with shell models',
    'pressure-above-plastic-capacity-of-plate': 'the pressure is higher than the plate strip between the stiffeners carries by bending',
    'ultimate-capped-at-global-column-elastic-factor': 'the elastic buckling of the stiffener with its plate limits the result',
    'ultimate-close-to-global-column-elastic-factor': 'the result is close to the elastic buckling of the stiffener with its plate',
    'continuation-lost-stability': 'the panel becomes unstable before it yields',
}
#: What the solver itself calls far on the unsafe side: such a panel is not said to pass.
_UNSAFE = ('stiffened-panel-wider-than-long', 'pressure-above-plastic-capacity-of-plate')


#: A panel that passes with a higher usage factor is also solved between the ends of what varies: the result of the solver jumps, by up
#: to 12 % in what has been seen.
_CLOSE = 0.85
_JUMPS = ('the panel passes with little to spare: the result of the semi-analytical method jumps with the stresses (12 % has been seen), so '
          'that slightly other stresses, or a place inside the panel that was not calculated, can give a usage factor above 1')


#: Of the largest value: a smaller change of a stress or a pressure over the panel is round-off, and is not solved.
_ROUND_OFF = 1e-12
_NO_PRESSURE = 1e-6          # Pa


class _NoResult(Exception):
    pass


def _refused(code, text, about):
    return _refused_by(code, text, about, method=SEMI_ANALYTICAL, edition=SEMI_ANALYTICAL_EDITION)


def _in_words(reason, words):
    return words.get(reason.split(':')[0], reason.replace('-', ' '))


def _rounded(**values):
    # Poisson's ratio has no round-off of its own, and has a limit that it could be rounded to.
    return {name: float(f'{value:.12g}') if isinstance(value, float) and name != 'poisson_ratio' else value for name, value in values.items()}


def _solver_input(panel, item, along, support, spacing, x, y, shear, pressure, side):
    '''
    The solver's input, in mm and N/mm2. x: the stress along the stiffener, or at both long edges of a plate without one.

    Rounded to 12 digits, so that inputs that differ by round-off are the same one and are solved once.
    '''
    span = (panel.length if along else panel.width) * 1e3
    common = dict(length=span, plate_thickness=panel.thickness * 1e3, yield_stress_plate=panel.fy / 1e6, transverse_stress_1=y[0] / 1e6,
                  transverse_stress_2=y[1] / 1e6, shear_stress=shear / 1e6, pressure=pressure / 1e6, in_plane_support='Integrated',
                  elastic_modulus=panel.E / 1e6, poisson_ratio=panel.nu)
    if item is None:
        return U3PanelInput(**_rounded(width=spacing * 1e3, axial_stress_1=x[0] / 1e6, axial_stress_2=x[1] / 1e6, **common))
    section = item.section
    return S3PanelInput(**_rounded(
        stiffener_spacing=spacing * 1e3, stiffener_type=_KINDS[section.kind], stiffener_boundary='Cont' if support == 'Continuous' else 'Sniped',
        stiffener_height=section.hw * 1e3, web_thickness=section.tw * 1e3, flange_width=section.bf * 1e3, flange_thickness=section.tf * 1e3,
        yield_stress_stiffener=panel.fy / 1e6, axial_stress=x[0] / 1e6,
        # Continuous stiffeners are solved for both sides anyway.
        pressure_side='both' if support == 'Continuous' else 'plate' if side == 'plate side' else 'stiffener', **common))


def refusals(panel):
    '''What this method does not cover about the panel itself, whatever its loads are.'''
    found = [Refusal('free-edge', 'not covered by the semi-analytical method: a free edge')] if 'free' in panel.ends + panel.sides else []
    for _made, item, along, support, spacing, _use in _models(panel, 1.0, '1.0'):
        solver_input = _solver_input(panel, item, along, support, spacing, (1e6, 1e6), (0.0, 0.0), 0.0, 0.0, '')
        reason = (validate_u3_input if item is None else validate_s3_input)(solver_input, _CONFIG)
        if reason:
            found.append(_not_covered(reason))
    return tuple(dict.fromkeys(found))


def _not_covered(reason):
    return Refusal('outside-semi-analytical-method', f'not covered by the semi-analytical method: {_in_words(reason, _REASONS)}')


def _without_round_off(load):
    '''Loads from a finite element model have changes over the panel in about the 16th digit, which would double the solves.'''
    def cleaned(least, value, *changes):
        return (value, *(change if abs(change) > least else 0.0 for change in changes))

    least = _ROUND_OFF * max(map(abs, (*load.sigma_x, *load.sigma_y, *load.tau_xy)))
    most = abs(load.pressure[0]) + (abs(load.pressure[1]) + abs(load.pressure[2])) / 2 + load.pressure_spread
    *pressure, spread = cleaned(_ROUND_OFF * most, *load.pressure, load.pressure_spread) if most > _NO_PRESSURE else (0.0,) * 4
    return replace(load, sigma_x=cleaned(least, *load.sigma_x), sigma_y=cleaned(least, *load.sigma_y), tau_xy=cleaned(least, *load.tau_xy),
                   pressure=tuple(pressure), pressure_spread=spread)


def _shifts(half, between):
    return ((half, half / 2, 0.0, -half / 2, -half) if between else (half, -half)) if half else (0.0,)


def _ends(value, own, other, between):
    '''The stresses at two opposite edges, as pairs, at both ends of its change along those edges (and between them).'''
    one, two = (value[0] + sign * value[own] / 2 for sign in (-1, 1))
    return [(one + shift, two + shift) for shift in _shifts(abs(value[other]) / 2, between)]


def _loads(load, along, item, between=False):
    '''((x at both sides), (y at both ends), shear, highest or lowest pressure, side) for every load to solve.'''
    x, y = (load.sigma_x, load.sigma_y) if along else (load.sigma_y, load.sigma_x)
    own, other = (1, 2) if along else (2, 1)            # index of the change along x and along y
    most = abs(load.tau_xy[0]) + (abs(load.tau_xy[1]) + abs(load.tau_xy[2])) / 2
    if item is None:
        x_pairs = _ends(x, other, own, between)
    else:                                               # one stress along the stiffener: its highest and its lowest value
        x_pairs = [(x[0] + shift,) * 2 for shift in _shifts((abs(x[1]) + abs(x[2])) / 2, between)]
    pressures = [(pressure, side) for side, highest, lowest in _pressures(load, item is None or item.face == 'front')
                 for pressure in dict.fromkeys((highest, lowest))]
    y_pairs, made = _ends(y, own, other, between), []
    for x_pair in x_pairs:
        for y_pair in y_pairs:
            # Without a stress that could be increased, a very small compression lets the pressure still be checked.
            stressed = any(abs(value) >= _LEAST for value in (*x_pair, *y_pair, most))
            x, y = (x_pair, y_pair) if stressed else ((_LEAST * 1e3,) * 2, (0.0, 0.0))
            # Seen in a mirror, the shear has the other sign. The panel is then the same one, unless both stresses vary from edge to edge.
            shears = (most, -most) if most and x[0] != x[1] and y[0] != y[1] else (most,)
            made += [(x, y, shear, *acting) for shear in shears for acting in pressures]
    return made


def _solve(solver_input):
    '''(usage factor, name of the failure, doubts) of one solve. _NoResult without a valid one.'''
    solved = (solve_s3_panel if isinstance(solver_input, S3PanelInput) else solve_u3_panel)(solver_input, _CONFIG)
    if solved.valid:
        uf = solved.ultimate_usage_factor
        if isinstance(uf, (int, float)) and uf >= 0:            # not NaN
            state = str(solved.diagnostics.get('collapse_state'))
            doubts = tuple(solved.diagnostics.get('confidence_downgrades') or ())
            if solved.confidence == 'low' and not doubts:
                doubts = tuple(solved.confidence_reasons) or ('unknown',)
            return float(uf), STATES.get(state, f'Panel: {state}'), doubts
        raise _NoResult('no valid number')
    if solved.invalid_reason == 'pressure':
        return math.inf, PRESSURE_ALONE, ()
    raise _NoResult(solved.invalid_reason or 'no reason given')


def _usage_factors(solver_input, gamma_M, solved):
    '''
    As FlatStru: the usage factor times gamma_M; with pressure, which is held fixed, also that with the yield stress divided by gamma_M.
    A lower yield stress does not make a stiffener trip earlier: as for ANYstructure, its tripping is checked with gamma_M times the pressure.
    The solver compares that usage factor with 1 / gamma_M too.

    Returns (usage factor, name of the failure, doubts) of each. solved keeps every solve of the panel.
    '''
    cases = [(gamma_M, solver_input)]
    if solver_input.pressure > 0 and gamma_M != 1:
        lower = {name: getattr(solver_input, name) / gamma_M for name in ('yield_stress_plate', 'yield_stress_stiffener')
                 if hasattr(solver_input, name)}
        cases.append((1.0, replace(solver_input, **lower)))
    found = []
    for factor, case in cases:
        if case not in solved:
            solved[case] = _solve(case)
        uf, name, doubts = solved[case]
        found.append((uf * factor, name, doubts))
    if len(cases) > 1 and isinstance(solver_input, S3PanelInput):
        tripping = solver_input, gamma_M
        if tripping not in solved:
            solved[tripping] = float(_design_tripping_usage(solver_input, _CONFIG, 1 / gamma_M))
        if not solved[tripping] >= 0:                           # also NaN
            raise _NoResult('no valid number')
        found.append((solved[tripping] * gamma_M, TRIPPING, ()))
    return found


def _side(item, support, side):
    '''Where the pressure of the solve acts: the method takes the worse side of a continuous stiffener, whichever it is.'''
    return '' if item is None else 'both sides' if support == 'Continuous' else side


def _plate_pressure(made, x, y, shear, pressure):
    '''The plate between the stiffeners under pressure, DNV-RP-C201 clause 5, which the solver leaves out.'''
    made.set_stresses(pressure=pressure / 1e6, sigma_x1=x[0] / 1e6, sigma_x2=x[1] / 1e6, sigma_y1=y[0] / 1e6, sigma_y2=y[1] / 1e6,
                      tau_xy=shear / 1e6)
    return float(made._plate_lateral_pressure_uf())


def check(panel, load, gamma_M, about, solved):
    kept, governing, uf, inputs, doubts, ends = {}, '', -1.0, {}, {}, False
    load = _without_round_off(load)
    for between in (False, True):
        if between and not _CLOSE < uf <= 1.0:
            break
        for made, item, along, support, spacing, _use in _models(panel, gamma_M, '1.0'):
            ends = ends or support == 'Sniped'
            for x, y, shear, pressure, side in _loads(load, along, item, between):
                solver_input = _solver_input(panel, item, along, support, spacing, x, y, shear, pressure, side)
                try:
                    found = _usage_factors(solver_input, gamma_M, solved)
                    plate = _plate_pressure(made, x, y, shear, pressure)
                except _NoResult as error:
                    refusal = _not_covered(str(error))
                    return _refused('no-result' if str(error) in _FAILED else refusal.code, refusal.text, about)
                except (ArithmeticError, ValueError) as error:
                    return _refused('no-result', f'the semi-analytical method gives no result for this load: {error}', about)
                if pressure > 0:
                    found.append((plate, PLATE_YIELD, ()))
                for value, name, own in found:
                    doubts.update(dict.fromkeys(own))
                    if not value >= 0:                      # also NaN
                        return _refused('no-valid-number', f"the check '{name}' gave no valid number", about)
                    kept[name] = max(value, kept.get(name, 0.0))
                    if value > uf:
                        uf, governing = value, name
                        inputs = dict(sigma_x1=x[0], sigma_x2=x[1], sigma_y1=y[0], sigma_y2=y[1], tau_xy=shear, pressure=pressure,
                                      pressure_side=_side(item, support, side) if pressure else '', stiffener=item, stiffener_support=support,
                                      span=panel.length if along else panel.width, spacing=spacing)
    unsafe = [doubt for doubt in doubts if doubt.split(':')[0] in _UNSAFE]
    if uf <= 1.0 and unsafe:
        return _refused('semi-analytical-not-safe-here', 'the semi-analytical method can be far on the unsafe side here: '
                        + '; '.join(_in_words(doubt, _DOUBTS) for doubt in unsafe), about)
    readings = {'gamma_M': gamma_M, 'acceptance': 'ultimate capacity'}
    if ends:
        readings['stresses at a stiffener that ends'] = 'as applied'
    warnings = ('low confidence in the semi-analytical result: '
                + '; '.join(dict.fromkeys(_in_words(doubt, _DOUBTS) for doubt in doubts)),) if doubts else ()
    if _CLOSE < uf <= 1.0:
        warnings += (_JUMPS,)
    return PanelCheck('calculated', uf, governing, kept, inputs=inputs, readings=readings, warnings=warnings,
                      edition=SEMI_ANALYTICAL_EDITION, method=SEMI_ANALYTICAL, **about)

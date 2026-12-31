'''
A panel on a cylinder, checked as a flat one, for anybuckling.panels. See the top of panels.py for the rules.
'''
import itertools
import math
from dataclasses import replace

from .api import CylStru
from .panels import RP_C201, RP_C202_INFORMATION, SEMI_ANALYTICAL, EdgeStiffener, PanelInputError, Refusal

NOTE = ('a curved panel, checked as a flat one: the pressure is that towards the axis of the cylinder minus what the compression round the '
        'cylinder carries (stress x thickness / radius)')
SHELL = 'the shell as a whole, its ring girders and columns'
_ADVICE = {
    (True, RP_C201): 'DNV-RP-C201 was 29 to 87 % too strict for curved panels with stiffeners in comparisons with shell models: the '
                     'semi-analytical method is recommended',
    (False, SEMI_ANALYTICAL): 'DNV-RP-C201 is recommended for a curved plate without stiffeners',
}
_LARGEST_BULGE = 1.0        # of the thickness: the most in the comparisons with shell models
_MOST_STIFFENERS = 1e4      # round the cylinder: the calculation of DNV-RP-C202 goes through every one of them
_CLOSE = 1e-9
_ROUND_OFF = 1e-12


def _stiffeners(panel):
    return [item for item in panel.sides if isinstance(item, EdgeStiffener)]


def _have_room(panel):
    '''
    Whether the stiffeners that stand towards the axis have room there, where their webs come closer to each other.

    Two angles or bulbs are taken to point the same way, and the flange of one is taken to point towards a T or a flat bar.
    '''
    inwards = [item for item in _stiffeners(panel) if item.face == panel.cylinder.axis]
    if not inwards:
        return True

    def depth(section):
        return panel.thickness / 2 + section.hw + section.tf

    def reach(section):
        return section.tw / 2 if section.kind == 'FB' else section.bf / 2 if section.kind == 'T' else section.bf

    def left(width, deep):
        return width * (1 - deep / panel.cylinder.radius) * (1 + _CLOSE)

    sections = [item.section for item in inwards]
    needed = [reach(section) for section in sections]
    together = max(needed) if all(section.kind in ('L', 'L-bulb') for section in sections) else sum(needed)
    # Above the lower of the two there is only one.
    return (max(map(depth, sections)) < panel.cylinder.radius and together <= left(panel.width, min(map(depth, sections)))
            and all(reach(item.section) <= left(item.other_width, depth(item.section)) for item in inwards))


def refusals(panel):
    '''What is refused because the panel is curved.'''
    found = []
    widest = max(panel.width, *(item.other_width for item in _stiffeners(panel)), 0.0)
    # From the middle of the arc to its chord; beyond half a circle it only grows.
    bulge = 2 * panel.cylinder.radius * math.sin(min(widest / panel.cylinder.radius, 2 * math.pi) / 4) ** 2
    if bulge > _LARGEST_BULGE * panel.thickness * (1 + _CLOSE):
        found.append(Refusal('too-curved', f'a plate that bulges {bulge * 1e3:.4g} mm between its long sides, more than its thickness '
                             f'({panel.thickness * 1e3:.4g} mm), is too curved to be checked as flat'))
    if any(isinstance(item, EdgeStiffener) for item in panel.ends):
        found.append(Refusal('stiffener-round-the-cylinder', 'a stiffener round the cylinder'))
    if not _have_room(panel):
        found.append(Refusal('flange-wider-than-panel', 'a stiffener flange that does not fit in the panels beside it'))
    return found


def as_flat(panel, load):
    '''(the load with the pressure that the ring force does not carry, or None if it is out of range; the mean pressure that it carries,
    towards the front of the plate).'''
    towards_axis = 1 if panel.cylinder.axis == 'front' else -1
    share = towards_axis * panel.thickness / panel.cylinder.radius
    carried = [share * value for value in load.sigma_y]
    least = _ROUND_OFF * max(map(abs, (*load.pressure, *carried)))
    left = tuple(0.0 if abs(value - ring) <= least else value - ring for value, ring in zip(load.pressure, carried))
    try:
        return replace(load, pressure=left), carried[0]
    except PanelInputError:
        return None, carried[0]


def notes(panel, method):
    advice = _ADVICE.get((bool(_stiffeners(panel)), method))
    return [NOTE, advice] if advice else [NOTE]


def _values(value):
    '''The highest and the lowest compression in the panel, and three between them.'''
    half = (abs(value[1]) + abs(value[2])) / 2
    return dict.fromkeys(value[0] + half * part for part in (1, .5, 0, -.5, -1))


def rp_c202(panel, load, gamma_M):
    '''
    The usage factor of DNV-RP-C202, 3.3 for the plate and 3.6 with stiffeners, or None where it gives none, and where more
    than 10000 stiffeners would stand round the cylinder.

    The highest of what the two stresses can be, at their ends and at three values in between, in every combination and with the highest
    shear: tension in one direction adds to the equivalent stress of compression in the other, and the material factor varies.
    The stress round the cylinder is that of the load; the pressure is not given beside it, because the standard would add its ring
    stress to that.
    '''
    values = []
    shear = abs(load.tau_xy[0]) + (abs(load.tau_xy[1]) + abs(load.tau_xy[2])) / 2
    for item in dict.fromkeys(_stiffeners(panel)) or (None,):
        spacing = max(panel.width, item.other_width) if item else panel.width
        if item and 2 * math.pi * panel.cylinder.radius / spacing > _MOST_STIFFENERS:
            return None
        try:
            shell = CylStru('Longitudinal Stiffened panel' if item else 'Unstiffened panel')
            shell.set_material(mat_yield=panel.fy / 1e6, emodule=panel.E / 1e6, material_factor=gamma_M, poisson=panel.nu)
            shell.set_shell_geometry(radius=panel.cylinder.radius * 1e3, thickness=panel.thickness * 1e3,
                                     distance_between_rings=panel.length * 1e3, tot_length_of_shell=panel.length * 1e3)
            if item:
                section = item.section
                shell.set_longitudinal_stiffener(hw=section.hw * 1e3, tw=section.tw * 1e3, bf=section.bf * 1e3, tf=section.tf * 1e3,
                                                 stf_type=section.kind, spacing=spacing * 1e3)
            shell.set_panel_spacing(val=spacing * 1e3)
            shell.set_length_between_girder(val=panel.length * 1e3)
            shell.set_imperfection()
            shell.set_fabrication_method()
            shell.set_end_cap_pressure_included_in_stress()
            shell.set_uls_or_als('ULS')
            shell.set_shell_buckling_parmeters()
            for along, around in itertools.product(_values(load.sigma_x), _values(load.sigma_y)):
                shell.set_stresses(sasd=-along / 1e6, shsd=-around / 1e6, tTsd=shear / 1e6)
                results = shell.get_buckling_results()
                values += [float(results[name]) for name in ('Unstiffened shell', *(['Longitudinal stiffened shell'] if item else []))]
        except (ArithmeticError, AssertionError, TypeError, ValueError):
            return None         # for information only: the check itself stands
    return max(values) if all(value >= 0 for value in values) else None


def finished(panel, load, carried, gamma_M, result):
    '''A calculated result with what is told about a curved panel.'''
    if result.status != 'calculated':
        return result
    readings = {**result.readings, 'radius': panel.cylinder.radius, 'pressure carried round the cylinder': carried}
    return replace(result, readings=readings, information={RP_C202_INFORMATION: rp_c202(panel, load, gamma_M)})

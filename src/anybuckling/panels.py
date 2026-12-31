'''
How a rectangular plate panel of a larger structure is checked: with DNV-RP-C201 (prescriptive), or with the semi-analytical method.

The caller says what the panel is and what holds each edge; this module decides which checks apply, with which end
conditions, and what is refused. What is not covered is refused with a reason and without a usage factor.

Units are N, m and Pa in all input and output. COMPRESSION is positive, as in the standard::

    from anybuckling.panels import EdgeStiffener, Panel, PanelLoad, StiffenerSection, check_panel

    tee = StiffenerSection('T', hw=0.200, tw=0.008, bf=0.100, tf=0.010)
    stiffener = EdgeStiffener(tee, other_width=0.7, continues=(True, True))
    panel = Panel(length=3.0, width=0.7, thickness=0.012, ends=('girder', 'girder'), sides=(stiffener, stiffener),
                  E=210e9, nu=0.3, fy=355e6)
    result, = check_panel(panel, [PanelLoad(sigma_x=(80e6, 10e6, 0.0), sigma_y=5e6, pressure=0.018e6)])
    result.passed, result.uf, result.governing, result.clause

    check_panel(panel, loads, method=SEMI_ANALYTICAL)       # instead of RP_C201, the default

A panel that the chosen method does not cover is refused; the other method is never used instead. The two usage factors are not the
same number: that of DNV-RP-C201 is the value of its interaction formulas, that of the semi-analytical method is the stresses divided by
those the panel can carry, with the pressure as it is.

Rules for DNV-RP-C201 that are not in the standard. All are on the safe side, except that a free short edge is calculated as held:

* A stiffener that does not go on past both ends of the panel is calculated as continuous and as sniped.
* A free short edge is calculated as held. That is not safe where the structure really ends, so the result has a note.
  A free long edge is refused.
* The pressure on the next span, which shortens the buckling length (7.74), is taken as zero.
* The standard has terms for sigma_x that varies over the width and sigma_y that varies over the length of a stiffener's
  span. For the variation in the other direction the most compressive and the most tensile end are both calculated,
  and the places between them where the formulas jump. A close scan of 12000 random panels found none that passes although
  a place inside it fails; where that place has a usage factor from 0.5 to 2, the result was at most 0.5 % lower.
  A result that passes with less than 2 % to spare is calculated at more places in between. Of 1313 random panels loaded until
  they only just pass, two then had a place inside that fails, by at most 0.004 %.
* The wider of the plates on the two sides of a stiffener is its spacing.
* A pressure that varies counts with its highest and its lowest value and just below p0 of (7.8), because the opposite side
  is also checked where it is below p0. One that changes sign within the panel counts on each side with the highest value
  on that side, just below p0, and with no pressure.
* At a stiffener that ends, the plate that takes over its force is half of the panel on each side. All other checks use the
  wider of the two panels.
* A pressure up to 30 % above p0 of (7.8) has a warning with the usage factor just below p0, where the opposite side counts too.
  p0 follows from the stress across the stiffeners, so a small change of the stress can lead there.
* Tension up to 25 MPa across a plate without stiffeners, but with shear, has a warning if the usage factor with the least
  compression is higher: the shear resistance goes from (6.14) to (6.19) there at once.
* A stress of exactly zero at one end, with tension at the
  other, is calculated as the least tension and as the least compression.
* A plate thicker than one fifth of its shorter side is refused, and so is a flange that does not fit in
  the panels beside it.
* The highest usage factor of all these governs.

Rules for the semi-analytical method (S3/U3, ultimate capacity):

* The panel is refused for the same reasons, except that the solver's own limits for a slender stiffener are used and not those of 9.1.
* A panel with a free edge is refused, also a free short edge: the method has all edges held.
* Continuous or sniped, the spacing and the side of the pressure are as above. At a stiffener that ends, the panel
  is solved with the wider spacing and with half of the panel on each side.
* It takes one stress along the stiffener and a linear variation of the stress across it. Where a stress varies in another way, and
  where the pressure varies, the highest and the lowest value are both solved, in every combination. The shear counts with its highest
  value, and with both signs in a plate without stiffeners where both stresses vary from edge to edge.
* The result of the solver jumps with the stresses, so that a place inside the panel can have a usage factor a few per cent higher than
  the ends. A panel that passes with a usage factor above 0.85 is therefore also solved at the quarters between the ends of its stresses
  (not of its pressure). This does not find every jump: the result has a warning.
* The usage factor is that of FlatStru: the higher of the usage factor times gamma_M and, with pressure, that with fy / gamma_M.
  Added to that, as for ANYstructure: tripping of the stiffener with gamma_M times the pressure.
* The plate between the stiffeners under pressure is not in the method: clause 5 of DNV-RP-C201 is checked beside it, as FlatStru does.
* If the pressure alone is too much, the usage factor is infinite.
* Low confidence of the solver gives a warning. Where it says that the result can be far on the unsafe side, a panel that would pass is
  refused.

Rules for a panel on a cylinder (Panel.cylinder), which are not in DNV-RP-C201 either:

* The length is along the axis, the width is the arc. The panel is checked as a flat one with the chosen method.
* The pressure on it is that towards the axis minus the compression round the cylinder times thickness / radius, which is what the ring
  force carries. What is left can push outwards, and is checked on that side.
* A plate that bulges more than its thickness between its long sides, on either side of a stiffener, is refused. So is a stiffener round
  the cylinder.
* 75 collapse analyses with shell models (radius 6 and 20 m) were compared with it, all loads scaled together. With stiffeners the
  semi-analytical method was 20 to 65 % on the safe side and DNV-RP-C201 29 to 87 %. For a plate without stiffeners DNV-RP-C201 was from
  19 % on the safe side to 10 % on the unsafe side, against 13 % on the unsafe side for the same plate when it is flat.
* The usage factor of DNV-RP-C202 is given for information. It has no bending of the stiffeners from the pressure, and does not count.
'''
import math
import numbers
import sys
from dataclasses import dataclass, field, replace

from .api import FlatStru

__all__ = ['CLAUSES', 'Cylinder', 'EDITION', 'EdgeStiffener', 'METHODS', 'Panel', 'PanelCheck', 'PanelInputError', 'PanelLoad', 'RP_C201', 'RP_C202_INFORMATION',
           'Refusal', 'SEMI_ANALYTICAL', 'SEMI_ANALYTICAL_EDITION', 'StiffenerSection', 'check_panel', 'check_panels', 'panel_refusals']

EDITION = 'DNV-RP-C201, October 2010'
SEMI_ANALYTICAL_EDITION = 'ANYbuckling semi-analytical S3/U3, ultimate capacity'
#: The methods, named as in FlatStru.
RP_C201 = METHOD = 'DNV-RP-C201 - prescriptive'
SEMI_ANALYTICAL = 'SemiAnalytical S3/U3'
METHODS = (RP_C201, SEMI_ANALYTICAL)
#: What PanelCheck.information holds for a curved panel.
RP_C202_INFORMATION = 'DNV-RP-C202, 3.3 and 3.6'

PLATE = 'Plate: buckling'
PLATE_YIELD = 'Plate: lateral pressure and yield'
BETWEEN = 'Plate: resistance between stiffeners'
PLATE_SIDE = 'Stiffener: pressure on the plate side'
STIFFENER_SIDE = 'Stiffener: pressure on the stiffener side'
SHEAR = 'Stiffener: shear force'
SNIPED_END = 'Plate: yield where the stiffener ends'

#: Every check that a result can hold, with its clause in the standard.
CLAUSES = {
    PLATE: '5 (5.1)-(5.4), 6.2-6.6, 6.8, 6.9',
    PLATE_YIELD: '5 (5.1)-(5.4)',
    BETWEEN: '7.4 (7.18)-(7.19)',
    PLATE_SIDE: '7.7.1 (7.50)-(7.53) continuous, 7.7.2 (7.59)-(7.60) sniped',
    STIFFENER_SIDE: '7.7.1 (7.54)-(7.57) continuous, 7.7.2 (7.61)-(7.64) sniped',
    SHEAR: '7.8 (7.76)',
    SNIPED_END: 'not in DNV-RP-C201: von Mises in the plate alone with the whole axial force',
}

FREE_END = 'a free end of the panel: calculated as held there, which is not safe where the structure really ends'
BOTH_ENDS = 'a stiffener that ends at a support: calculated as continuous and as sniped, the higher counts'
GIRDER = 'the girder itself'

_CLOSE = 1e-9
_SQUARE = 1e-6              # a free edge of a panel that is a square within this has no short direction
_HELD = ('plate', 'girder')
_EDGES = (*_HELD, 'free')
_KINDS = ('T', 'L', 'L-bulb', 'FB')
_LARGEST = {'length': 1000.0, 'width': 1000.0, 'other_width': 1000.0, 'thickness': 0.5, 'hw': 5.0, 'tw': 0.5, 'bf': 5.0, 'tf': 0.5}     # m
_LARGEST_STRESS = 1e12
_ROUNDING = 8 * sys.float_info.epsilon
_CLOSE_TO_P0 = 0.30         # of p0. It varies with the stresses, and coarse elements have moved it by 20 %
_NEXT_TO_P0 = 1e-4          # of p0
_CLOSE_TO_ZERO = 25e6       # Pa, tension across the plate: what 99 % of coarse meshes of two barges missed of it at most
_LEAST = 1.0                # Pa, a compression or tension without any other effect
_THICKEST = 0.2             # of the shorter side of a plate
_JUST_PASSES = 0.98                 # above this a passing result is calculated at more places
_BETAS = ('1.0', 'eq. 7.35 (stocky plates)')


class PanelInputError(ValueError):
    '''Input that is missing, not a finite number, physically impossible or of the wrong kind.'''


def _number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise PanelInputError(f'{name} must be a finite number, not {value!r}')
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise PanelInputError(f'{name} is outside the range of numbers') from error
    if not math.isfinite(value):
        raise PanelInputError(f'{name} must be a finite number, not {value!r}')
    if low is not None and not value > low:
        raise PanelInputError(f'{name} must be above {low:g}, not {value:g}')
    if high is not None and value > high:
        raise PanelInputError(f'{name} must be at most {high:g} m, not {value:g}')
    return value


def _size(value, name):
    '''A length in m. The limits refuse values in mm.'''
    return _number(value, name, 0, _LARGEST[name])


def _stress(value, name):
    value = _number(value, name)
    if abs(value) > _LARGEST_STRESS:
        raise PanelInputError(f'{name} must be in Pa, at most {_LARGEST_STRESS:g}, not {value:g}')
    return value


def _choice(value, name, choices):
    if not isinstance(value, str) or value not in choices:
        raise PanelInputError(f'{name} must be one of {", ".join(map(repr, choices))}, not {value!r}')


def _several(values, name):
    try:
        if isinstance(values, (str, bytes, dict)):
            raise TypeError
        return tuple(values)
    except TypeError as error:
        raise PanelInputError(f'{name} must be a list, not {values!r}') from error


def _set(target, **values):
    for name, value in values.items():
        object.__setattr__(target, name, value)


@dataclass(frozen=True)
class StiffenerSection:
    '''
    kind is 'T', 'L', 'L-bulb' or 'FB' (flat bar). hw and tw: height, without the flange, and thickness of the web.
    bf and tf: whole width and thickness of the flange, 0 for a flat bar.
    '''
    kind: str
    hw: float
    tw: float
    bf: float = 0.0
    tf: float = 0.0

    def __post_init__(self):
        _choice(self.kind, 'kind of stiffener', _KINDS)
        _set(self, hw=_size(self.hw, 'hw'), tw=_size(self.tw, 'tw'))
        if self.kind == 'FB':
            if _number(self.bf, 'bf') or _number(self.tf, 'tf'):
                raise PanelInputError('a flat bar has no flange: bf and tf must be 0')
            _set(self, bf=0.0, tf=0.0)
            return
        _set(self, bf=_size(self.bf, 'bf'), tf=_size(self.tf, 'tf'))
        if self.bf < self.tw:
            raise PanelInputError('the flange (bf) must be at least as wide as the web is thick (tw)')

    def slenderness(self, fy):
        '''(part, size, largest size, equation) of web and flange in sec. 9.1.1, for a welded section.'''
        eps = math.sqrt(235e6 / fy)
        parts = [('web height', self.hw, 42 * self.tw * eps, '9.2')]
        if self.kind != 'FB':
            outstand = (self.bf - self.tw) / 2 if self.kind == 'T' else self.bf - self.tw / 2
            parts.append(('flange outstand', outstand, 14 * self.tf * eps, '9.1'))
        return parts


@dataclass(frozen=True)
class EdgeStiffener:
    '''
    A stiffener along an edge of the panel.

    other_width: width of the plate on its other side, measured across the stiffener.
    continues: for the start and the end of the edge, whether the same stiffener goes on past the panel.
    face: 'front' if it stands on the side of the plate that a positive pressure pushes towards, else 'back'.
    '''
    section: StiffenerSection
    other_width: float
    continues: tuple
    face: str = 'front'

    def __post_init__(self):
        if not isinstance(self.section, StiffenerSection):
            raise PanelInputError(f'section must be a StiffenerSection, not {self.section!r}')
        _set(self, other_width=_size(self.other_width, 'other_width'))
        if not isinstance(self.continues, (tuple, list)) or len(self.continues) != 2 or \
                not all(isinstance(item, bool) for item in self.continues):
            raise PanelInputError(f'continues must be two of True or False, not {self.continues!r}')
        _set(self, continues=tuple(self.continues))
        _choice(self.face, 'face', ('front', 'back'))


@dataclass(frozen=True)
class Cylinder:
    '''
    What a curved panel lies on. axis: 'front' if the axis of the cylinder is on the side that a positive pressure pushes the plate
    towards (outside pressure is positive then), else 'back'.
    '''
    radius: float
    axis: str

    def __post_init__(self):
        _set(self, radius=_number(self.radius, 'radius', 0))
        _choice(self.axis, 'axis', ('front', 'back'))


@dataclass(frozen=True)
class Panel:
    '''
    A rectangular panel of one thickness and one steel, which the stiffeners share.

    ends: what holds the two short edges, at the start and the end of the length. sides: the two long edges, at the start
    and the end of the width. Each is 'plate' (another plate at an angle), 'girder', 'free' or an EdgeStiffener.
    fy is the specified minimum yield stress for the thickest part.
    cylinder: None for a flat panel. On a cylinder the length is along its axis and the width is the arc.
    '''
    length: float
    width: float
    thickness: float
    ends: tuple
    sides: tuple
    E: float
    nu: float
    fy: float
    cylinder: Cylinder = None

    def __post_init__(self):
        _set(self, **{name: _size(getattr(self, name), name) for name in ('length', 'width', 'thickness')})
        _set(self, fy=_number(self.fy, 'fy [Pa]', 0), E=_number(self.E, 'E [Pa]', 0), nu=_number(self.nu, 'nu'))
        if not 0 <= self.nu < 0.5:
            raise PanelInputError(f'nu must be at least 0 and below 0.5, not {self.nu!r}')
        for name, value, low, high in (('E', self.E, 1e9, 1e13), ('fy', self.fy, 1e6, 1e10)):
            if not low <= value <= high:
                raise PanelInputError(f'{name} must be in Pa ({low:g} to {high:g}), not {value:g}')
        if self.width > self.length * (1 + _CLOSE):
            raise PanelInputError('the length must be the longer side of the panel (within 1e-9 of it)')
        for name in ('ends', 'sides'):
            edges = getattr(self, name)
            if not isinstance(edges, (tuple, list)) or len(edges) != 2:
                raise PanelInputError(f'{name} must be two edges, not {edges!r}')
            for edge in edges:
                if not isinstance(edge, EdgeStiffener) and (not isinstance(edge, str) or edge not in _EDGES):
                    raise PanelInputError(f'an edge must be {", ".join(map(repr, _EDGES))} or an EdgeStiffener, not {edge!r}')
            _set(self, **{name: tuple(edges)})
        if self.cylinder is not None:
            if not isinstance(self.cylinder, Cylinder):
                raise PanelInputError(f'cylinder must be a Cylinder or None, not {self.cylinder!r}')
            if self.width > 2 * math.pi * self.cylinder.radius * (1 + _CLOSE):
                raise PanelInputError('the width of the panel is more than once round its cylinder')


@dataclass(frozen=True)
class PanelLoad:
    '''
    One load case. sigma_x acts along the length, sigma_y along the width; compression is positive. A positive pressure
    pushes the plate towards its front.

    Each is the mean over the panel, or (mean, change over the length, change over the width) where it varies linearly.
    pressure_spread: the most that the pressure anywhere differs from that.

    The stress along a stiffener must not contain its own bending between its supports under the pressure: the formulas add
    that moment themselves (7.7), so it would count twice. Stresses from a finite element model with the stiffeners in it
    do contain it. Bending from supports that move is not in the formulas and belongs in the stress.
    '''
    sigma_x: object = 0.0
    sigma_y: object = 0.0
    tau_xy: object = 0.0
    pressure: object = 0.0
    pressure_spread: float = 0.0

    def __post_init__(self):
        for name in ('sigma_x', 'sigma_y', 'tau_xy', 'pressure'):
            value = getattr(self, name)
            values = tuple(value) if isinstance(value, (tuple, list)) else (value, 0.0, 0.0)
            if len(values) != 3:
                raise PanelInputError(f'{name} must be a mean, or (mean, change over the length, change over the width)')
            _set(self, **{name: tuple(_stress(item, name) for item in values)})
        _set(self, pressure_spread=_stress(self.pressure_spread, 'pressure_spread'))
        if self.pressure_spread < 0:
            raise PanelInputError('pressure_spread must be at least 0')


@dataclass(frozen=True)
class Refusal:
    '''Why a panel is not calculated: a stable code, the reason in words, and the clause if there is one.'''
    code: str
    text: str
    clause: str = ''

    def __str__(self):
        return self.text


@dataclass(frozen=True)
class PanelCheck:
    '''
    status is 'calculated' or 'refused'. A refused panel has no usage factor (uf is None) and has not passed.

    checks holds the usage factor of each check (limit 1.0; infinite where no resistance is left), named as in CLAUSES. With the
    semi-analytical method they are the ways in which the panel failed in the solves, and the plate under pressure.
    Where the shear force uses up the web, the interaction (7.7) has no resistance left: uf is infinite. The shear then
    governs, unless the plate alone has no resistance left either.
    What was not checked is in not_checked: passed does not speak for it.
    warnings: the result stands, but close to it the standard gives a higher usage factor, or the method can be too optimistic for
    such a panel.
    inputs: the stresses, geometry and end condition that govern, in SI units; its 'stiffener' is the EdgeStiffener. For a curved panel
    its pressure is what the ring force does not carry, without a sign as for a flat one, and readings holds the mean pressure that the
    ring force carries, positive towards the front.
    information: usage factors of other standards, by name. They do not count; None where there is none.
    '''
    status: str
    uf: float = None
    governing: str = ''
    checks: dict = field(default_factory=dict)
    refusals: tuple = ()
    notes: tuple = ()
    not_checked: tuple = ()
    inputs: dict = field(default_factory=dict)
    readings: dict = field(default_factory=dict)
    edition: str = EDITION
    warnings: tuple = ()
    method: str = RP_C201
    information: dict = field(default_factory=dict)

    @property
    def passed(self):
        return self.status == 'calculated' and self.uf <= 1.0

    @property
    def clause(self):
        return CLAUSES.get(self.governing, '')


def panel_refusals(panel, method=RP_C201):
    '''What is refused about the panel itself, whatever its loads are.'''
    _choice(method, 'method', METHODS)
    if not isinstance(panel, Panel):
        raise PanelInputError(f'panel must be a Panel, not {panel!r}')
    refusals = []
    if panel.cylinder is not None:
        refusals += _panels_curved().refusals(panel)
    if panel.thickness > _THICKEST * min(panel.length, panel.width):
        refusals.append(Refusal('too-thick-for-a-plate', 'a plate thicker than one fifth of its shorter side'))
    if 'free' in panel.sides or ('free' in panel.ends and panel.width >= panel.length * (1 - _SQUARE)):
        refusals.append(Refusal('free-long-edge', 'a free long side'))
    for edges, across, span, width in ((panel.sides, panel.ends, panel.length, panel.width),
                                       (panel.ends, panel.sides, panel.width, panel.length)):
        for item in edges:
            if not isinstance(item, EdgeStiffener):
                continue
            if across == ('free', 'free'):
                refusals.append(Refusal('stiffener-free-at-both-ends', 'a stiffener that is free at both ends'))
            elif any(isinstance(edge, EdgeStiffener) for edge in across):
                refusals.append(Refusal('stiffener-not-carried', 'a stiffener that no girder or plate carries at its ends'))
            if span < max(width, item.other_width) * (1 - _CLOSE):
                refusals.append(Refusal('span-shorter-than-spacing', 'a stiffener whose span is shorter than its spacing', '3.6'))
            # Two flanges meet halfway in this panel; on the other side there may be a plate, half a T flange away.
            reach = item.section.bf / 2 if item.section.kind == 'T' else item.section.bf
            if item.section.bf > width * (1 + _CLOSE) or reach > item.other_width * (1 + _CLOSE):
                refusals.append(Refusal('flange-wider-than-panel', 'a stiffener flange that does not fit in the panels beside it'))
            for part, size, largest, equation in item.section.slenderness(panel.fy) if method == RP_C201 else ():
                if size > largest * (1 + _CLOSE):
                    refusals.append(Refusal('stiffener-too-slender', 'a stiffener too slender for the formulas (RP-C201 9.1): '
                                            f'{part} {size * 1e3:.4g} mm, largest {largest * 1e3:.4g} mm', f'9.1.1 ({equation})'))
    if method == SEMI_ANALYTICAL and not refusals:
        from ._panels_semianalytical import refusals as not_covered
        refusals += not_covered(panel)
    return tuple(dict.fromkeys(refusals))


def _panels_curved():
    from . import _panels_curved as curved          # it needs this module
    return curved


def check_panel(panel, loads, *, method=RP_C201, gamma_M=1.15, torsional_buckling_beta='1.0'):
    '''
    A PanelCheck for each PanelLoad in loads.

    method: RP_C201 or SEMI_ANALYTICAL, which can take minutes for one load.
    torsional_buckling_beta: '1.0', or 'eq. 7.35 (stocky plates)', which sec. 7.5.2 allows for stocky plates only. For RP_C201.
    '''
    refusals = panel_refusals(panel, method)
    loads = _several(loads, 'loads')
    if not all(isinstance(load, PanelLoad) for load in loads):
        raise PanelInputError('loads must be PanelLoad objects')
    gamma_M = _number(gamma_M, 'gamma_M')
    if gamma_M < 1:
        raise PanelInputError(f'gamma_M must be at least 1, not {gamma_M:g}')
    _choice(torsional_buckling_beta, 'torsional_buckling_beta', _BETAS)
    if method != RP_C201 and torsional_buckling_beta != '1.0':
        raise PanelInputError('torsional_buckling_beta is a choice in DNV-RP-C201 only')
    named = {} if method == RP_C201 else dict(method=method, edition=SEMI_ANALYTICAL_EDITION)
    if refusals:
        return tuple(PanelCheck('refused', refusals=refusals, **named) for _load in loads)
    models = tuple(_models(panel, gamma_M, torsional_buckling_beta))
    notes = [BOTH_ENDS] if any(support == 'Sniped' for _made, _item, _along, support, _spacing, _use in models) else []
    if 'free' in panel.ends:
        notes.append(FREE_END)
    not_checked = [GIRDER] if 'girder' in panel.ends + panel.sides else []
    if panel.cylinder is None:
        return _checked(panel, loads, method, models, gamma_M, dict(notes=tuple(notes), not_checked=tuple(not_checked)))
    curved = _panels_curved()
    about = dict(notes=(*curved.notes(panel, method), *notes), not_checked=(*not_checked, curved.SHELL))
    flat = [curved.as_flat(panel, load) for load in loads]
    results = iter(_checked(panel, [load for load, _carried in flat if load is not None], method, models, gamma_M, about))
    return tuple(_refused('no-result', 'the pressure that the ring force does not carry is out of range', about, **named) if left is None else
                 curved.finished(panel, load, carried, gamma_M, next(results)) for load, (left, carried) in zip(loads, flat))


def _checked(panel, loads, method, models, gamma_M, about):
    if method == SEMI_ANALYTICAL:
        from ._panels_semianalytical import check
        solved = {}
        return tuple(check(panel, load, gamma_M, about, solved) for load in loads)
    results = []
    for load in loads:
        limits = []
        result = _check(panel, models, load, gamma_M, about, limits)
        if result.passed and result.uf > _JUST_PASSES:
            result = _check(panel, models, load, gamma_M, about, limits, close=True)
        results.append(_warned_of_shear(panel, models, load, gamma_M, about, _warned(result, limits)))
    return tuple(results)


def _warned(result, limits):
    '''
    The result with a warning where a lower pressure, below p0, has a higher usage factor, by more than about 0.1 %.

    p0 is taken with the stresses and the pressure of the load; which p0 are close is decided with that value.
    '''
    if result.status != 'calculated':
        return result
    higher = [(p0, below) for p0, below, above in limits if below > max(result.uf, above) * (1 + 10 * _NEXT_TO_P0)]
    if not higher:
        return result
    ends = list(dict.fromkeys(f'{p0 / 1e3:.4g}' for p0 in (min(higher)[0], max(higher)[0])))
    text = (f"the pressure is above p0, the limit of the standard (7.8), but close to it (about {' to '.join(ends)} kPa): below p0 the "
            f'opposite side of the plate counts too, and the usage factor is up to {_shown(max(below for _p0, below in higher))} and not {_shown(result.uf)}')
    return replace(result, warnings=(*result.warnings, text))


def _shown(uf):
    '''A usage factor in a text; one above 1 is not shown as 1.'''
    return 'just above 1' if 1 < uf < 1.0005 else f'{uf:.4g}'


def _warned_of_shear(panel, models, load, gamma_M, about, result):
    '''
    The result with a warning where the least compression across the plate has a higher usage factor, by more than about 0.1 %.

    With any compression in that direction the shear resistance is that of (6.19), otherwise the higher one of (6.14). Both are for a
    plate without stiffeners only.
    '''
    if result.status != 'calculated' or not any(load.tau_xy):
        return result
    worst, tension = result.uf, 0.0
    for name in dict.fromkeys('sigma_y' if along else 'sigma_x' for _made, item, along, *_rest in models if item is None):
        mean, *changes = getattr(load, name)
        highest = mean + sum(map(abs, changes)) / 2
        if not -_CLOSE_TO_ZERO <= highest <= 0:
            continue

        def buckling(stress):
            '''Of the plate with this highest stress: pressure has a check of its own.'''
            try:
                there = replace(load, pressure=0.0, **{name: (mean - highest + stress, *changes)})
            except PanelInputError:
                return 0.0
            return _check(panel, models, there, gamma_M, about, []).checks.get(PLATE, 0.0)

        least = buckling(_LEAST)
        if least > worst * (1 + 10 * _NEXT_TO_P0) and least > buckling(-_LEAST) * (1 + 10 * _NEXT_TO_P0):       # the jump, not the lost tension
            worst, tension = least, abs(highest)
    if worst == result.uf:
        return result
    text = (f"the stress across the plate is close to zero ({f'{tension / 1e6:.3g} MPa tension' if tension else 'no compression'}): with any "
            f'compression the standard gives a lower shear resistance (6.19), and the usage factor is up to {_shown(worst)} and not {_shown(result.uf)}')
    return replace(result, warnings=(*result.warnings, text))


def check_panels(panels, loads, **options):
    '''check_panel for many panels: loads[i] are the load cases of panels[i].'''
    panels, loads = _several(panels, 'panels'), _several(loads, 'loads')
    if len(panels) != len(loads):
        raise PanelInputError(f'{len(panels)} panels, but loads for {len(loads)}')
    return tuple(check_panel(panel, own, **options) for panel, own in zip(panels, loads))


def _models(panel, gamma_M, beta):
    '''
    (FlatStru, stiffener, whether x is the length, end condition, spacing, checks to use).

    One per stiffener and end condition, or the plate alone; and one for the plate at a sniped end between unequal panels.
    '''
    def model(domain, spacing, span):
        made = FlatStru(domain)
        made.set_material(mat_yield=panel.fy / 1e6, emodule=panel.E / 1e6, material_factor=gamma_M, poisson=panel.nu)
        made.set_plate_geometry(spacing=spacing * 1e3, thickness=panel.thickness * 1e3, span=span * 1e3)
        return made

    found = {}
    for along, edges, across in ((True, panel.sides, panel.ends), (False, panel.ends, panel.sides)):
        for item in edges:
            if isinstance(item, EdgeStiffener):
                goes_on = all(item.continues) and 'free' not in across
                found.setdefault((item.section, item.other_width, item.face, goes_on, along), item)
    if not found:
        yield model('Flat plate, unstiffened', panel.width, panel.length), None, True, '', panel.width, tuple(CLAUSES)
    for (section, other, _face, goes_on, along), item in found.items():
        span, width = (panel.length, panel.width) if along else (panel.width, panel.length)
        wide, shared = max(width, other), (width + other) / 2
        todo = [('Continuous', wide, tuple(CLAUSES))]
        if not goes_on:
            todo += [('Sniped', wide, tuple(name for name in CLAUSES if name != SNIPED_END)), ('Sniped', shared, (SNIPED_END,))] \
                if shared < wide else [('Sniped', wide, tuple(CLAUSES))]
        for support, spacing, use in todo:
            made = model('Flat plate, stiffened', spacing, span)
            made.set_stiffener(hw=section.hw * 1e3, tw=section.tw * 1e3, bf=section.bf * 1e3, tf=section.tf * 1e3, stf_type=section.kind)
            made.set_buckling_parameters(calculation_method=METHOD, stiffener_support=support, min_lat_press_adj_span=0.0,
                                         torsional_buckling_beta=beta)
            yield made, item, along, support, spacing, use


def _both(one, two, scale):
    '''
    The stresses at two opposite edges, as pairs to calculate: zero where only rounding is left of the sum.

    The resistance of a plate jumps where an end goes from tension to compression, and FlatStru has a third value for exactly
    zero. So a zero next to tension is calculated on both sides of the jump.
    '''
    one, two = (0.0 if abs(value) <= _ROUNDING * scale else value for value in (one, two))
    if max(one, two) == 0.0 > min(one, two):
        least = min(one, two) * _CLOSE
        return [(one or sign * least, two or sign * least) for sign in (1, -1)]
    return [(one, two)]


def _places(value, own, other, close):
    '''
    The stresses at two opposite edges, as pairs, for every place that can give the highest usage factor.

    The stress changes by value[own] from edge to edge and by value[other] along the edges, for which the standard has no
    term. The highest usage factor is at one of the ends or where the formulas jump: where the stress at an edge changes
    sign, and where the ratio of the two stresses passes -2 (6.6), just before or just after.
    In between it can be slightly higher (see the top); close: calculate places in between too.
    '''
    one, two = (value[0] + sign * value[own] / 2 for sign in (-1, 1))
    half, scale = abs(value[other]) / 2, sum(map(abs, value))
    shifts = [half, -half] if half else [0.0]
    shifts += [half * part / 4 for part in range(-3, 4)] if close and half else []
    jumps = (-one, -two, -(one + 2 * two) / 3, -(2 * one + two) / 3)
    beside = [jump + side * _CLOSE * scale for jump in jumps for side in (1, -1)]
    shifts += [shift for shift in beside if abs(shift) < half]      # also just inside an end where the formulas jump
    return [pair for shift in shifts for pair in _both(one + shift, two + shift, scale)]


def _stresses(load, along, close):
    '''The stresses to calculate, as FlatStru takes them: x at both sides, y at both ends, shear. x is along the stiffener.'''
    x, y = (load.sigma_x, load.sigma_y) if along else (load.sigma_y, load.sigma_x)
    own, other = (1, 2) if along else (2, 1)        # index of the change along x and along y
    shear = abs(load.tau_xy[0]) + (abs(load.tau_xy[1]) + abs(load.tau_xy[2])) / 2
    return [(*x_pair, *y_pair, shear) for x_pair in _places(x, other, own, close)
            for y_pair in _places(y, own, other, close)]


def _pressures(load, front):
    '''(side, highest, lowest pressure on it) for each side that pressure acts on. front: the stiffener is on the front.'''
    push, spread = load.pressure[0], (abs(load.pressure[1]) + abs(load.pressure[2])) / 2 + load.pressure_spread
    highest, lowest = abs(push) + spread, abs(push) - spread
    side, other = ('plate side', 'stiffener side') if (push >= 0) == front else ('stiffener side', 'plate side')
    if lowest < 0:
        return [(side, highest, 0.0), (other, -lowest, 0.0)]
    return [(side, highest, lowest)]


def _results(made, load, along, front, limits, close):
    '''(stresses, pressure, side, results of FlatStru) for every load to calculate. limits: gets what next_to_p0 gives.'''
    def calculated(stresses, pressure, side):
        x1, x2, y1, y2, shear = (value / 1e6 for value in stresses)
        made.set_stresses(pressure=pressure / 1e6, sigma_x1=x1, sigma_x2=x2, sigma_y1=y1, sigma_y2=y2, tau_xy=shear)
        made.set_buckling_parameters(calculation_method=METHOD, pressure_side=side)
        return stresses, pressure, side, made.get_buckling_results()

    def above():
        '''How far each p0 of the last results is above their pressure, N/mm2, as compared in FlatStru.'''
        return [p0 - made._FlatStructure._lat_press * made._FlatStructure._lat_load_factor for p0 in made._FlatStructure.pressures_p0]

    def next_to_p0(stresses, side, pressure):
        '''(p0, results just below it, results just above it) for each p0 close below the pressure. After calculated() at the pressure.'''
        limits = [pressure + left * 1e6 for left in above()]
        for number, p0 in [(limits.index(p0), p0) for p0 in dict.fromkeys(limits)]:
            if not 0 < p0 <= pressure <= p0 * (1 + _CLOSE_TO_P0):
                continue
            try:
                for _ in range(8):                      # p0 varies a little with the pressure
                    last, below = p0, calculated(stresses, p0 * (1 - _NEXT_TO_P0), side)[-1]
                    p0 = last * (1 - _NEXT_TO_P0) + above()[number] * 1e6
                    if abs(p0 - last) < _NEXT_TO_P0 * last / 2:
                        break
                yield p0, below, calculated(stresses, p0 * (1 + _NEXT_TO_P0), side)[-1]
            except (ArithmeticError, ValueError):       # at another pressure than the one to check, whose result stays
                continue

    def next_to(pressure, stresses, side, lowest, highest):
        '''The results at the numbers next to a pressure on p0. Rounding can put them on the other side of p0 or of another limit.'''
        near = [pressure]
        for _ in range(8):
            near = [math.nextafter(near[0], lowest), *near, math.nextafter(near[-1], highest)]
        for value in dict.fromkeys(near):
            yield calculated(stresses, value, side)

    def last_below_p0(stresses, side, lowest, highest, number, over, under):
        '''The last pressure below its own p0, to the last number that a computer has.

        p0 varies a little with the pressure, so it is searched for: along the line between two pressures on either side of it, and
        then by halves. More than one p0 between them needs stresses far above yield.
        '''
        for step in range(200):
            middle = lowest + (highest - lowest) * (over / (over - under) if step < 6 else .5)
            if step < 6:
                middle *= 1 + (-1) ** step * _ROUNDING          # to come close from both sides
            if not lowest < middle < highest:
                if step < 6:
                    continue
                break
            calculated(stresses, middle, side)
            left = above()[number]
            if left > 0:
                lowest, over = middle, left
            else:
                highest, under = middle, left
        return lowest

    pressures = _pressures(load, front)
    for stresses in _stresses(load, along, close):
        for side, highest, lowest in pressures:
            yield calculated(stresses, highest, side)
            under = above()
            if lowest == highest:
                limits += next_to_p0(stresses, side, lowest)
                continue
            # The moment from a tension in the stiffener acts against that of the pressure, so the lowest pressure counts too.
            yield calculated(stresses, lowest, side)
            # The side opposite to the pressure counts below p0 of (7.8) only, and most just below it: the web is weakest there.
            ends = list(zip(above(), under))
            limits += next_to_p0(stresses, side, lowest)
            for first, last in dict.fromkeys(ends):         # combinations of the end stresses can share a p0
                number = ends.index((first, last))
                close = _ROUNDING * highest / 1e6
                if last <= 0 < first:
                    at = [last_below_p0(stresses, side, lowest, highest, number, first, last)]
                else:
                    at = [end for end, left in ((lowest, first), (highest, last)) if end > 0 and abs(left) <= close]
                for pressure in at:
                    yield from next_to(pressure, stresses, side, lowest, highest)


def _check(panel, models, load, gamma_M, about, limits, close=False):
    kept, governing, uf, inputs, betas = {}, '', -1.0, {}, {}
    limits.clear()
    for made, item, along, support, spacing, use in models:
        near = []
        try:
            found_here = list(_results(made, load, along, item is None or item.face == 'front', near, close))
        except (ArithmeticError, ValueError) as error:
            return _refused('no-result', f'the formulas give no result for this load: {error}', about)
        for p0, *sides in near:
            # An invalid number below p0 counts as the worst there is: a warning is due.
            limits.append((p0, *(max(value if value >= 0 else invalid for name, value in _named(results, support).items() if name in use)
                                 for results, invalid in zip(sides, (math.inf, 0.0)))))
        for (x1, x2, y1, y2, shear), pressure, side, results in found_here:
            local = results['Local buckling']
            if item is not None:
                betas[local['Torsional buckling beta']] = None
            found = _named(results, support)
            for name, value in found.items():
                if name not in use:
                    continue
                if not value >= 0:              # also NaN
                    return _refused('no-valid-number', f"the check '{name}' gave no valid number", about)
                kept[name] = max(value, kept.get(name, 0.0))
                if value > uf or (value == math.inf and governing == SHEAR and name in (PLATE, PLATE_YIELD)):
                    uf, governing = value, name
                    if value == math.inf and name in (PLATE_SIDE, STIFFENER_SIDE) and found[SHEAR] >= 1:
                        governing = SHEAR
                    span = panel.length if along else panel.width
                    inputs = dict(sigma_x1=x1, sigma_x2=x2, sigma_y1=y1, sigma_y2=y2, tau_xy=shear, pressure=pressure,
                                  pressure_side=side if pressure else '', stiffener=item, stiffener_support=support, span=span,
                                  spacing=spacing)
    readings = {'gamma_M': gamma_M}
    if betas:
        readings.update({'torsional buckling beta (7.5.2)': '; '.join(betas), 'pressure on the next span (7.74)': 0.0,
                         'fabrication': 'welded'})
    return PanelCheck('calculated', uf, governing, kept, inputs=inputs, readings=readings, **about)


def _refused(code, text, about, **named):
    return PanelCheck('refused', refusals=(Refusal(code, text),), **about, **named)


def _named(results, support):
    '''The usage factors of one FlatStru result under the names of CLAUSES.'''
    plate, stiffener = float(results['Plate']['Plate buckling']), results['Stiffener']
    if not support:
        return {PLATE: plate}
    checks = {PLATE_YIELD: plate, PLATE_SIDE: stiffener['Overpressure plate side'], STIFFENER_SIDE: stiffener['Overpressure stiffener side'],
              BETWEEN: stiffener['Resistance between stiffeners'], SHEAR: stiffener['Shear capacity']}
    if 'Sniped end plate yield' in results['Local buckling']:
        checks[SNIPED_END] = results['Local buckling']['Sniped end plate yield']
    return {name: float(value) for name, value in checks.items()}

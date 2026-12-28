'''
Buckling check of uniform steel members to EN 1993-1-1:2005 (with the corrigenda of 2006 and 2009).

Clause, table and equation numbers refer to that text. The defaults are the values recommended in the standard;
national values are entered with NationalValues. Units are N, m and Pa.

What is checked: flexural, torsional and torsional-flexural buckling (6.3.1), lateral-torsional buckling (6.3.2), bending
with axial compression by Annex B (6.3.3), and the cross-section with axial force and bending (6.2.4, 6.2.5, 6.2.9).
What is not covered is refused with a reason and without a usage factor.

The member is uniform and held against lateral displacement and twist at both ends. Stiffeners and girders that are
attached to plating are not members in this sense; DNV-RP-C201 in this package is for those.
'''
import math
from dataclasses import dataclass, field

from . import critical
from ._input import MemberInputError, choice, flag, number
from .sections import HOT_FINISHED, MemberSection

EDITION = 'EN 1993-1-1:2005'
E = 210e9                       # 3.2.6
G = E / (2 * (1 + 0.3))
IMPERFECTION = {'a0': 0.13, 'a': 0.21, 'b': 0.34, 'c': 0.49, 'd': 0.76}     # Tables 6.1 and 6.3
GENERAL, ROLLED = 'general', 'rolled'
_CLOSE = 1e-12                  # rounding of a ratio only
_SMALLEST = 1e-30               # smaller loads count as zero
_LARGEST = 1e12                 # N, Nm or N/m: far above any member, and safe to square


@dataclass(frozen=True)
class NationalValues:
    '''Nationally determined parameters. The defaults are the recommended values (6.1 and 6.3.2.3).'''
    gamma_M0: float = 1.0
    gamma_M1: float = 1.0
    lambda_LT0: float = 0.4
    beta: float = 0.75

    def __post_init__(self):
        for name, low, high in (('gamma_M0', 1.0, 2.0), ('gamma_M1', 1.0, 2.0), ('lambda_LT0', 0.0, 0.4), ('beta', 0.75, 1.0)):
            object.__setattr__(self, name, number(getattr(self, name), name, low, high))


@dataclass(frozen=True)
class MemberResult:
    '''
    status is 'calculated' or 'refused'. A refused member has no usage factor (uf is None) and has not passed.
    checks holds the left-hand side of each criterion (limit 1.0), steps the intermediate values.
    '''
    status: str
    uf: float | None = None
    governing: str | None = None
    checks: dict = field(default_factory=dict)
    steps: dict = field(default_factory=dict)
    refusals: tuple = ()
    notes: tuple = ()
    edition: str = EDITION

    @property
    def passed(self):
        return self.status == 'calculated' and self.uf <= 1.0


# ---- 6.3.1 and 6.3.2: reduction factors

def reduction_factor(slenderness, curve):
    '''Equation (6.49), and (6.56) for lateral-torsional buckling by the general method.'''
    slenderness = number(slenderness, 'slenderness', 0.0)
    alpha = IMPERFECTION[choice(curve, 'curve', tuple(IMPERFECTION))]
    phi = 0.5 * (1 + alpha * (slenderness - 0.2) + slenderness ** 2)
    if slenderness <= 0.2:
        return 1.0
    return min(1.0, 1 / (phi + math.sqrt(phi ** 2 - slenderness ** 2)))


def buckling_curves(section, s460, thick_box_welds):
    '''Table 6.2: curves for buckling about y and about z.'''
    s, thin = section, section.tf <= 0.040
    if s.kind == 'rolled I':
        if s.h / s.b > 1.2 * (1 + _CLOSE):         # rounding goes to the more severe row
            if thin:
                return ('a0', 'a0') if s460 else ('a', 'b')
            return ('a', 'a') if s460 else ('b', 'c')       # above 100 mm is not in the table: check_ec3 refuses it
        if s.tf <= 0.100:
            return ('a', 'a') if s460 else ('b', 'c')
        return ('c', 'c') if s460 else ('d', 'd')
    if s.kind == 'welded I':
        return ('b', 'c') if thin else ('c', 'd')
    if s.kind == 'tube':
        curve = ('a0' if s460 else 'a') if s.forming == HOT_FINISHED else 'c'
        return curve, curve
    if s.kind == 'welded box':
        curve = 'c' if thick_box_welds and min(s.b / s.tf, s.h / s.tw) < 30 else 'b'
        return curve, curve
    return 'c', 'c'


def ltb_curve(section, method):
    '''Table 6.4 for the general method and Table 6.5 for rolled and equivalent welded sections.'''
    slender = section.h / section.b > 2
    if method == GENERAL:
        if not section.is_i:
            return 'd'
        return {'rolled I': 'ab', 'welded I': 'cd'}[section.kind][slender]
    return {'rolled I': 'bc', 'welded I': 'cd'}[section.kind][slender]


def _ltb_factor_rolled(slenderness, curve, correction, national):
    '''6.3.2.3: equations (6.57) and (6.58). correction is kc of Table 6.6.'''
    alpha, beta = IMPERFECTION[curve], national.beta
    phi = 0.5 * (1 + alpha * (slenderness - national.lambda_LT0) + beta * slenderness ** 2)
    if slenderness <= national.lambda_LT0:
        return 1.0
    limit = min(1.0, 1 / slenderness ** 2)
    chi = min(limit, 1 / (phi + math.sqrt(phi ** 2 - beta * slenderness ** 2)))
    f = min(1.0, 1 - 0.5 * (1 - correction) * (1 - 2 * (slenderness - 0.8) ** 2))
    return min(limit, chi / f)


# ---- Annex B

def equivalent_moment_factor(start, end, middle):
    '''Table B.3 for a linear diagram or a uniform load; middle is the moment at the middle of the member.'''
    large, small = (start, end) if abs(start) >= abs(end) else (end, start)
    if large == 0 and middle == 0:
        return 1.0
    psi = small / large if large else 1.0
    if abs(middle) <= abs(large):
        ratio = middle / large
        if ratio >= 0:
            return max(0.4, 0.2 + 0.8 * ratio)              # equals 0.6 + 0.4 psi for a linear diagram
        return max(0.4, 0.1 * (1 - min(psi, 0.0) if psi < 0 else 1.0) - 0.8 * ratio)
    ratio = large / middle
    return 0.95 + 0.05 * ratio * (1 + 2 * psi if ratio < 0 and psi < 0 else 1.0)


def _interaction_factors(section, plastic, susceptible, slenderness, n, cm):
    '''Tables B.1 and B.2. n holds N/(chi N_Rk/gamma_M1) about y and z, cm the factors for y, z and LT.'''
    (ly, lz), (ny, nz), (cy, cz, clt) = slenderness, n, cm
    if plastic:
        kyy = cy * (1 + min(ly - 0.2, 0.8) * ny)
        kzz = cz * (1 + (min(2 * lz - 0.6, 1.4) if section.is_i else min(lz - 0.2, 0.8)) * nz)
        kyz, kzy, coefficient = 0.6 * kzz, 0.6 * kyy, 0.1
    else:
        kyy = cy * (1 + 0.6 * min(ly, 1.0) * ny)
        kzz = cz * (1 + 0.6 * min(lz, 1.0) * nz)
        kyz, kzy, coefficient = kzz, 0.8 * kyy, 0.05
    if susceptible:
        twisting = 1 - coefficient * min(lz, 1.0) / (clt - 0.25) * nz
        if plastic and lz < 0.4:
            twisting = min(0.6 + lz, twisting)
        kzy = max(0.0, twisting) if section.is_i else max(kzy, twisting)
    return kyy, kyz, kzy, kzz


# ---- 5.5 and 6.2: the cross-section

def _outstand_class(ratio, eps):
    return 1 if ratio <= 9 * eps else 2 if ratio <= 10 * eps else 3 if ratio <= 14 * eps else 4


def _internal_class(ratio, eps, alpha, psi):
    '''Table 5.2 sheet 1: alpha is the compressed part at full plasticity, psi the elastic stress ratio.'''
    for number_, over, under in ((1, 396, 36), (2, 456, 41.5)):
        if ratio <= (over * eps / (13 * alpha - 1) if alpha > 0.5 else under * eps / alpha):
            return number_
    limit = 42 * eps / (0.67 + 0.33 * psi) if psi > -1 else 62 * eps * (1 - psi) * math.sqrt(-psi)
    return 3 if ratio <= limit else 4


def _section_class(section, fy, compression, My, Mz):
    '''
    Class for one set of axial compression and moments (5.5.2). For the web the load is increased in proportion
    until the section is fully plastic (class 1 and 2) or yields (class 3), so the class follows the ratio of N to My.
    Flanges are taken as uniformly compressed, and so are the webs of a box that is also bent about z.
    '''
    s, eps = section, math.sqrt(235e6 / fy)
    if compression == 0 and My == 0 and Mz == 0:
        return 1
    if s.kind == 'tube':
        ratio = s.h / s.tw / eps ** 2
        return 1 if ratio <= 50 else 2 if ratio <= 70 else 3 if ratio <= 90 else 4
    if s.kind == 'T':
        return max(_outstand_class((s.b - s.tw) / 2 / s.tf, eps), _outstand_class((s.h - s.tf) / s.tw, eps))
    c = s.h - 2 * s.tf - 2 * s.r
    if s.is_i:
        flange, webs = _outstand_class((s.b - s.tw - 2 * s.r) / 2 / s.tf, eps), 1
    else:
        flange, webs = _internal_class((s.b - 2 * s.tw) / s.tf, eps, 1.0, 1.0), 2
    if My == 0 or (Mz > 0 and not s.is_i):
        if compression == 0 and s.is_i:
            return flange                                   # bending about z leaves the web without stress
        return max(flange, _internal_class(c / s.tw, eps, 1.0, 1.0))
    # Plastic neutral axis at the distance e from the middle: N = 2 e t fy and My = (Wpl - t e^2) fy, with t for all webs
    t, arm = webs * s.tw, My / compression if compression else math.inf
    e = s.Wpl_y / t / (arm + math.sqrt(arm * arm + s.Wpl_y / t))
    alpha = min(1.0, 0.5 + e / c)
    axial, bending = compression / s.A, My / s.Iy * c / 2
    return max(flange, _internal_class(c / s.tw, eps, alpha, (axial - bending) / (axial + bending)))


def _cross_section_factor(section, plastic, f, N, My, Mz):
    '''
    Factor u for which the loads divided by u just satisfy 6.2.9.1 (class 1 and 2) or 6.2.9.2 (class 3). The largest
    My and Mz are combined, wherever in the member they occur. f is fy/gamma_M0, and N, My and Mz are not negative.
    '''
    s = section
    if s.kind == 'tube':
        My, Mz = math.hypot(My, Mz), 0.0
    if not plastic or s.Wpl_y is None:
        return N / (s.A * f) + My / (s.Wel_y * f) + Mz / (s.Wel_z * f)
    n, my, mz = N / (s.A * f), My / (s.Wpl_y * f), Mz / (s.Wpl_z * f)
    if my == 0 and mz == 0:
        return n
    aw = min(0.5, (s.A - 2 * s.b * s.tf) / s.A)
    af = min(0.5, (s.A - 2 * s.h * s.tw) / s.A)

    def satisfied(u):
        axial, y, z = n / u, my / u, mz / u
        if axial >= 1:
            return False
        if s.kind == 'tube':
            return y <= 1 - axial ** 1.7
        ry = y / min(1.0, (1 - axial) / (1 - 0.5 * aw))                                                 # (6.36), (6.39)
        if s.is_i:
            # 1 - q^2 with q = (n - a)/(1 - a), written so that it is never rounded to zero
            p = (1 - axial) / (1 - aw)
            rz = z / (1.0 if axial <= aw else p * (2 - p))                      # (6.37), (6.38)
            return ry <= 1 and ry ** 2 + rz ** max(1.0, 5 * axial) <= 1                                 # (6.41)
        return ry + z / min(1.0, (1 - axial) / (1 - 0.5 * af)) <= 1                                     # (6.40), (6.41)

    # A linear sum with the full reduction is on the safe side of every form above, so it is an upper bound
    low, high = max(n, my, mz), 2 * (n + my + mz)
    for _ in range(80):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if satisfied(middle) else (middle, high)
    return high


def _tube_moment(My, Mz, qz, length, largest):
    '''
    Equivalent moment of a round tube: Cm times the largest moment, in the direction in which it is largest. A tube has
    no axes of its own, so each direction is a case of bending in one plane. largest is the largest resultant moment.
    '''
    if qz == 0:
        # Table B.3 for one plane is the largest of 0.6 M1 + 0.4 M2, 0.4 M1 + 0.6 M2, 0.4 M1 and 0.4 M2 with either
        # sign. Over all directions each of them reaches the length of its vector
        return max(_numbers(*(math.hypot(a * My[0] + b * My[1], a * Mz[0] + b * Mz[1])
                              for a, b in ((0.6, 0.4), (0.4, 0.6), (0.4, 0), (0, 0.4)))))
    if Mz == (0, 0):
        return equivalent_moment_factor(*My, (My[0] + My[1]) / 2 + qz * length ** 2 / 8) * largest
    return largest              # Cm is never above 1.0


def _numbers(*values):
    '''values, if each is a number. max(), min() and comparisons can drop one that is not, and the member could pass.'''
    if any(value != value for value in values):
        raise MemberInputError('The input gives a usage factor outside the range of numbers')
    return values


def _largest(start, end, q, length):
    '''Smallest and largest absolute moment of a linear diagram with a uniform load.'''
    values, load = [start, end], q * length ** 2
    _numbers(start, end, load)
    if load != 0:
        x = 0.5 + (end - start) / load
        if 0 < x < 1:
            values.append(start * (1 - x) + end * x + load * x * (1 - x) / 2)
    low = 0.0 if min(values) <= 0 <= max(values) else min(map(abs, values))
    return low, max(map(abs, values))


def _shear_lag(half_width, start, end, q, length):
    '''
    Shear lag in the flanges: the lower value for sagging and hogging in EN 1993-1-5 Table 3.1, with (3.5).

    Returns (largest moment, factor on the flange width, whether the moment is minor) for each part of the member in
    which the moment keeps its sign, since each part has its own effective length. What follows beyond an end is
    unknown, and could only make the part longer. A moment is minor below 5 % of the largest one in the member.
    '''
    large, load = _largest(start, end, q, length)[1], q * length ** 2
    if large == 0:
        return [(0.0, 1.0, False)]
    # moment / large = a x^2 + b x + c, with x from 0 to 1
    a, c, last = -load / 2 / large, start / large, end / large
    b = last - c - a
    zeros, peaks = [], [(0.0, c), (1.0, last)]
    if a == 0:
        zeros = [-c / b] if b != 0 else []
    else:
        top, root = -b / (2 * a), b * b - 4 * a * c
        if 0 < top < 1:
            peaks.append((top, c - b * b / (4 * a)))
        rounding = 1e-12 * abs(a)
        if -rounding < root < 1e-6 * abs(a):                # the diagram just touches zero: make the parts beside it shorter
            half = math.sqrt(max(root, 0.0) + rounding) / 2 / abs(a)
            zeros = [top - half, top + half]
        elif root > 0:
            half = -(b + math.copysign(math.sqrt(root), b)) / 2
            zeros = [half / a] + ([c / half] if half != 0 else [])
    result = []
    for x, value in peaks:
        first, last_x = max([0.0] + [z for z in zeros if z < x]), min([1.0] + [z for z in zeros if z > x])
        part = last_x - first
        if any(abs(other) > abs(value) and first <= at <= last_x and other * value > 0 for at, other in peaks):
            continue                                        # the same part has a larger moment
        if abs(value) <= 1e-6 or part <= 0:                 # so small a moment counts as zero
            continue
        k, beta = half_width / (part * length), 1.0
        _numbers(k, value)
        if k > 0.7:
            beta = 1 / (8.6 * k)
        elif k > 0.02:
            beta = min(1 / (1 + 6 * (k - 1 / (2500 * k)) + 1.6 * k ** 2), 1 / (1 + 6.4 * k ** 2))
        result.append((abs(value) * large, beta ** min(k, 1.0), abs(value) < 0.05))
    return result


def _web_resistance(section, axis, plastic):
    '''Section modulus of the plates that act as webs, without any help from the flanges.'''
    s = section
    depth, thickness, height = (s.h - 2 * s.tf, s.tw * (1 if s.is_i else 2), s.h) if axis == 'y' else (s.b - 2 * s.tw, 2 * s.tf, s.b)
    return thickness * depth ** 2 / 4 if plastic else thickness * depth ** 3 / 6 / height


def _section_with_shear_lag(section, plastic, f, N, parts_y, parts_z):
    '''
    Cross-section factor for the worst combination of moments, each given as in _shear_lag.

    The whole section is reduced, also for the axial force. In a box, the area and both moduli fall at most by the lower
    of the factors. In an I-section, the modulus about z falls with the square of the flange width. A minor moment may
    instead be carried by the webs alone, with no bending stress in the flanges, when there is no other moment.
    '''
    def one(My, lag_y, minor_y, Mz, lag_z, minor_z):
        lag = min(_numbers(lag_y, lag_z))
        cases = [_cross_section_factor(section, plastic, f, N, My, Mz / (lag if section.is_i else 1.0)) / lag]
        for axis, moment, minor, other in (('y', My, minor_y, Mz), ('z', Mz, minor_z, My)):
            if minor and other == 0:
                cases.append(N / (section.A * f) + moment / (_web_resistance(section, axis, plastic) * f))
        return min(_numbers(*cases))
    return max(one(*y, *z) for y in parts_y for z in parts_z)


def _moment_with_shear_lag(section, axis, plastic, parts, modulus):
    '''Largest moment for the member checks, increased by the ratio of the gross to the reduced resistance to bending.'''
    web = modulus / _web_resistance(section, axis, plastic)
    _numbers(web, *(factor for _, factor, _ in parts))
    return max(_numbers(*(moment * (min(1 / factor, web) if minor else 1 / factor) for moment, factor, minor in parts)))


def _flange_in_compression(section, N, My, Mz, qz, length, lag_y, lag_z):
    '''Whether the bending stress exceeds the stress from the tension N at a corner of any section along the member.'''
    wy, wz = section.Wel_y * lag_y, section.Wel_z * lag_z
    _numbers(N, wy, wz)
    return any(_largest(My[0] / wy + sign * Mz[0] / wz, My[1] / wy + sign * Mz[1] / wz, qz / wy, length)[1] > N / section.A
               for sign in (1, -1))


def _shear_refusals(section, fy, f, Vy, Vz):
    '''6.2.6 and 6.2.8: only members where shear neither reduces the moment resistance nor buckles the plates.'''
    s, reasons, eps = section, [], math.sqrt(235e6 / fy)
    hw = s.h - 2 * s.tf
    if s.kind == 'tube':
        Vy, Vz, area_y = 0.0, math.hypot(Vy, Vz), 1.0
        area_z = 2 * s.A / math.pi
    elif s.kind == 'rolled I':
        area_z = max(s.A - 2 * s.b * s.tf + (s.tw + 2 * s.r) * s.tf, hw * s.tw)
        area_y = 2 * s.b * s.tf
    else:
        area_z = hw * s.tw * (1 if s.is_i else 2)
        area_y = s.A - area_z
    for name, force, area in (('z', Vz, area_z), ('y', Vy, area_y)):
        if force > 0.5 * area * f / math.sqrt(3):
            reasons.append(f'The shear force along {name} is above half the plastic shear resistance (6.2.8, 6.2.10)')
    if Vz > 0 and s.kind != 'tube' and hw / s.tw > 72 * eps:
        reasons.append('The web needs a check of shear buckling to EN 1993-1-5 (6.2.6(6))')
    if Vy > 0 and s.kind == 'welded box' and (s.b - 2 * s.tw) / s.tf > 72 * eps:
        reasons.append('The flanges need a check of shear buckling to EN 1993-1-5 (6.2.6(6))')
    return reasons


def _pair(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise MemberInputError(f'{name} must be the pair (moment at the start, moment at the end)')
    return tuple(number(v, f'{name} [Nm]', -_LARGEST, _LARGEST) for v in value)


def check_ec3(section, *, fy, length, buckling_length_y, buckling_length_z, buckling_length_t, N=0.0, My=(0.0, 0.0),
              Mz=(0.0, 0.0), qz=0.0, load_height=None, s460=False, thick_box_welds=True, torsionally_restrained=False,
              ltb_method=GENERAL, national=NationalValues()):
    '''
    Check one member. The design loads must include the second-order effects of a sway frame (6.3.3(3)).

    section                 a MemberSection
    fy                      yield strength for the thickness [Pa]
    length                  distance between the ends, which are held laterally and against twist [m]
    buckling_length_y, _z   for flexural buckling about y and z, _t for torsional buckling; 0.5 to 1.0 times length
    N                       axial force, positive in tension [N]
    My, Mz                  moments at the start and the end [Nm]. With both of the same sign the member bends one way
    qz                      uniform load along z [N/m], positive along +z. The My diagram is linear plus this load
    load_height             height of qz above the shear centre along +z [m]; required when it matters
    s460                    True uses the S460 column of Table 6.2
    thick_box_welds         False if the welds of a box have a throat of at most half the flange thickness (Table 6.2)
    torsionally_restrained  True if the member is held against twist and lateral displacement of the compression flange
                            along the whole length
    ltb_method              'general' (6.3.2.2) or 'rolled' (6.3.2.3, rolled and equivalent welded I-sections)
    '''
    if not isinstance(section, MemberSection):
        raise MemberInputError('section must be a MemberSection')
    if not isinstance(national, NationalValues):
        raise MemberInputError('national must be NationalValues')
    s, fy, L = section, number(fy, 'fy [Pa]', 100e6, 2000e6), number(length, 'length [m]', 0.01, 1000.0)
    lengths = {axis: number(value, f'buckling_length_{axis} [m]', 0.01, 1000.0)
               for axis, value in (('y', buckling_length_y), ('z', buckling_length_z), ('t', buckling_length_t))}
    N, qz, (My1, My2), (Mz1, Mz2) = number(N, 'N [N]', -_LARGEST, _LARGEST), number(qz, 'qz [N/m]', -_LARGEST, _LARGEST), _pair(My, 'My'), _pair(Mz, 'Mz')
    N, qz, My1, My2, Mz1, Mz2 = (0.0 if abs(v) < _SMALLEST else v for v in (N, qz, My1, My2, Mz1, Mz2))
    held = flag(torsionally_restrained, 'torsionally_restrained')
    flag(s460, 's460')
    flag(thick_box_welds, 'thick_box_welds')
    choice(ltb_method, 'ltb_method', (GENERAL, ROLLED))
    if s460 and not 400e6 <= fy <= 460e6:
        raise MemberInputError('s460 is only for steel S460, with a yield strength of 400 to 460 MPa')
    if load_height is not None:
        load_height = number(load_height, 'load_height [m]')
    # Only a box with four equal plates is known to have no weaker axis; nearly equal inertias count as the severe case
    square = s.kind == 'welded box' and s.h == s.b and s.tw == s.tf
    bends_sideways = not held and (s.is_i or (s.kind == 'welded box' and not square and s.Iy >= s.Iz * (1 - _CLOSE)))
    if qz != 0 and load_height is None and bends_sideways:
        raise MemberInputError('load_height is required with qz, because it changes the critical moment')

    # Largest moments and shear forces
    middle = (My1 + My2) / 2 + qz * L ** 2 / 8
    (My_min, My_max), Mz_max = _largest(My1, My2, qz, L), max(abs(Mz1), abs(Mz2))
    My_gross = My_max
    Vz, Vy = abs(My2 - My1) / L + abs(qz) * L / 2, abs(Mz2 - Mz1) / L
    compression = max(0.0, -N)

    refusals = []
    if min(s.tw, s.tf) < 0.003:
        refusals.append('Plates thinner than 3 mm are outside EN 1993-1-1 (1.1.2)')
    if fy < 215e6:
        refusals.append('A yield strength below 215 MPa is outside EN 1993-1-1 (Table 3.1)')
    if fy > 460e6:
        refusals.append('A yield strength above 460 MPa is outside EN 1993-1-1')
    if any(not 0.5 * L <= value <= L for value in lengths.values()):
        refusals.append('Each buckling length must be 0.5 to 1.0 times the length: sway members and members with '
                        'supports between the ends are not covered')
    if s.kind == 'T' and (My_max > 0 or Mz_max > 0 or qz != 0):
        refusals.append('A T-section is covered for axial force only')
    if s.kind == 'rolled I' and s.h / s.b > 1.2 and s.tf > 0.100:
        refusals.append('Table 6.2 gives no buckling curve for a rolled section with h/b > 1.2 and flanges above 100 mm')
    if not held and s.kind in ('rolled I', 'welded I', 'welded box') and not square and Mz_max > 0 and s.Iz >= s.Iy * (1 - _CLOSE):
        refusals.append('z is the strong axis of this section: lateral-torsional buckling is covered for My only')
    if qz != 0 and load_height is not None and abs(load_height) > s.h / 2:
        refusals.append('load_height is outside the section: a load on a separate part above or below is not covered')
    # The class must hold along the whole member. The web is worst where My is smallest, other parts where it is largest
    section_class = max(_section_class(s, fy, compression, moment, Mz_max) for moment in (My_min, My_max))
    if section_class == 4:
        refusals.append('The section is class 4 somewhere along the member, for a web usually where My is smallest: '
                        'local buckling reduces the resistance (5.5.2)')
    # 6.2.2.3: shear lag
    plated = s.is_i or s.kind == 'welded box'
    parts_y = _shear_lag(s.b / 2, My1, My2, qz, L) if plated else [(My_max, 1.0, False)]
    parts_z = _shear_lag(s.h / 2, Mz1, Mz2, 0.0, L) if s.kind == 'welded box' else [(Mz_max, 1.0, False)]
    lag_y, lag_z = (min(factor for _, factor, minor in parts if not minor) for parts in (parts_y, parts_z))
    if s.is_i:
        lag_z = lag_y ** 2
    if any(minor and factor < 0.5 and other > 0 for parts, other in ((parts_y, Mz_max), (parts_z, My_max)) for _, factor, minor in parts):
        refusals.append('A small moment of opposite sign acts on a short part of the member, together with a moment about '
                        'the other axis: shear lag is not covered for this case')
    planes = []                                             # web depth, web thickness, area of webs and of one flange
    compressed = plated and _flange_in_compression(s, N, (My1, My2), (Mz1, Mz2), qz, L, lag_y, lag_z)
    if compressed and (compression or My_max > 0):
        hw = s.h - 2 * s.tf
        planes.append((hw, s.tw, (1 if s.is_i else 2) * hw * s.tw, s.b * s.tf))
    if compressed and (compression or Mz_max > 0) and s.kind == 'welded box':
        hw = s.b - 2 * s.tw
        planes.append((hw, s.tf, 2 * hw * s.tf, s.h * s.tw))
    for hw, tw, webs, flange in planes:
        if hw / tw > (0.4 if section_class <= 2 else 0.55) * E / fy * math.sqrt(webs / flange):
            refusals.append('The web is too thin to hold the compression flange in place: EN 1993-1-5 (8.1)')
    if s.kind != 'T':
        refusals += _shear_refusals(s, fy, fy / national.gamma_M0, Vy, Vz)
    if ltb_method == ROLLED and not s.is_i:
        refusals.append("The method 'rolled' is for I-sections only (6.3.2.3)")
    steps = {'section class': section_class}
    if refusals:
        return MemberResult('refused', steps=steps, refusals=tuple(refusals))

    plastic = section_class <= 2 and s.Wpl_y is not None
    Wy, Wz = (s.Wpl_y, s.Wpl_z) if plastic else (s.Wel_y, s.Wel_z)
    f1 = fy / national.gamma_M1
    f0 = fy / national.gamma_M0
    if plated:
        largest = My_max, Mz_max
        My_max = _moment_with_shear_lag(s, 'y', plastic, parts_y, Wy)
        Mz_max = Mz_max / lag_z if s.is_i else _moment_with_shear_lag(s, 'z', plastic, parts_z, Wz)
        steps['shear lag y'], steps['shear lag z'] = (old / new if new else 1.0 for old, new in zip(largest, (My_max, Mz_max)))
        checks = {'cross-section': _section_with_shear_lag(s, plastic, f0, abs(N), parts_y, parts_z)}
    else:
        checks = {'cross-section': _cross_section_factor(s, plastic, f0, abs(N), My_max, Mz_max)}

    # 6.3.1: axial compression
    curves = dict(zip('yz', buckling_curves(s, s460, thick_box_welds)))
    slenderness, chi = {}, {}
    for axis, inertia in (('y', s.Iy), ('z', s.Iz)):
        slenderness[axis] = math.sqrt(s.A * fy / critical.n_cr_flexural(E, inertia, lengths[axis]))
        chi[axis] = reduction_factor(slenderness[axis], curves[axis])
    if s.is_open and not held:
        load = critical.n_cr_flexural_torsional(E, G, s.A, s.Iy, s.Iz, s.It, s.Iw, s.z_shear_centre, lengths['z'], lengths['t']) \
            if s.kind == 'T' else critical.n_cr_torsional(E, G, s.A, s.Iy, s.Iz, s.It, s.Iw, 0.0, lengths['t'])
        slenderness['T'] = math.sqrt(s.A * fy / load)
        chi['T'] = reduction_factor(slenderness['T'], curves['z'])      # 6.3.1.4(3)
    usage = {mode: compression / (value * s.A * f1) for mode, value in chi.items()}
    _numbers(My_max, Mz_max, *slenderness.values(), *chi.values(), *usage.values())
    for mode, name in (('y', 'flexural buckling y'), ('z', 'flexural buckling z'), ('T', 'torsional buckling')):
        if mode in chi:
            steps[f'slenderness {mode}'], steps[f'chi {mode}'] = slenderness[mode], chi[mode]
            if compression:
                checks[name] = usage[mode]

    # 6.3.2: lateral-torsional buckling
    chi_lt = 1.0
    if bends_sideways and My_max > 0:
        factor = critical.lateral_torsional_factor(E, G, s.Iz, s.It, s.Iw, L, My1, My2, qz, load_height or 0.0)
        slender_lt = math.sqrt(Wy * fy / (factor * My_gross))
        curve = ltb_curve(s, ltb_method)
        if ltb_method == GENERAL:
            chi_lt = reduction_factor(slender_lt, curve)
        else:
            correction = 1.0                                            # Table 6.6; 1.0 for diagrams it does not show
            if qz == 0:
                large, small = (My1, My2) if abs(My1) >= abs(My2) else (My2, My1)
                correction = 1 / (1.33 - 0.33 * small / large)
            elif My1 == My2 == 0:
                correction = 0.94
            chi_lt = _ltb_factor_rolled(slender_lt, curve, correction, national)
        steps['critical moment'], steps['slenderness LT'] = factor * My_gross, slender_lt
        checks['lateral-torsional buckling'] = My_max / (chi_lt * Wy * f1)
    steps['chi LT'] = chi_lt

    # 6.3.3: bending and axial compression
    notes = ()
    if compression and (My_max > 0 or Mz_max > 0) and s.kind == 'tube':
        notes = ('Annex B has no row for round tubes: the factors for rectangular hollow sections are used, for bending in '
                 'the worst direction',)
        worst = max(usage['y'], usage['z'])
        kyy = _interaction_factors(s, plastic, False, (max(slenderness.values()),) * 2, (worst, worst), (1.0, 1.0, 1.0))[0]
        moment = _tube_moment((My1, My2), (Mz1, Mz2), qz, L, math.hypot(My_max, Mz_max))
        steps.update({'Cm M': moment, 'kyy/Cmy': kyy})
        checks['beam-column (6.61)'] = worst + kyy * moment / (Wy * f1)
    elif s.kind != 'tube' and My_max > 0 and Mz_max > 0 or compression and max(My_max, Mz_max) > 0:
        # Also without compression, with N = 0: otherwise nothing combines lateral-torsional buckling with Mz
        cy, cz = equivalent_moment_factor(My1, My2, middle), equivalent_moment_factor(Mz1, Mz2, (Mz1 + Mz2) / 2)
        kyy, kyz, kzy, kzz = _interaction_factors(s, plastic, not held, (slenderness['y'], slenderness['z']),
                                                  (usage['y'], usage['z']), (cy, cz, cy))
        steps.update({'Cmy': cy, 'Cmz': cz, 'kyy': kyy, 'kyz': kyz, 'kzy': kzy, 'kzz': kzz})
        my, mz = My_max / (chi_lt * Wy * f1), Mz_max / (Wz * f1)
        checks['beam-column (6.61)'] = usage['y'] + kyy * my + kyz * mz
        # The first term is torsional buckling when that is more severe than buckling about z. Its slenderness uses the
        # curve for z as well (6.3.1.4(3)); the interaction factors keep chi_z as Tables B.1 and B.2 are written
        checks['beam-column (6.62)'] = max(usage['z'], usage.get('T', 0.0)) + kzy * my + kzz * mz

    governing = max(checks, key=checks.get)
    # Every number counts: max() and min() can drop one that is not a number.
    if not all(math.isfinite(value) for value in (*checks.values(), *steps.values())):
        raise MemberInputError('The input gives a usage factor outside the range of numbers')
    return MemberResult('calculated', checks[governing], governing, checks, steps, notes=notes)

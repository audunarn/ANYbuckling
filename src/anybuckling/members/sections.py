'''
Cross-section constants for member checks, from nominal dimensions.

Axes: x along the member, y the strong axis (parallel to the flanges), z along the web, origin in the centroid.
All dimensions are in m. A dimension above 5 m is refused, because it is most likely given in mm.
'''
import math
from dataclasses import dataclass

import numpy as np

from ._input import MemberInputError, choice, number, positive

MAX_DIMENSION = 5.0
HOT_FINISHED, COLD_FORMED = 'hot finished', 'cold formed'

# Extra torsion constant of one flange-web junction of a rolled section, divided by tf^4, by tw/tf (rows, 0.25 to 1.5)
# and r/tf (columns, 0 to 3). Own finite-difference solutions of the torsion problem; the published expression for this
# term is too high for large root radii.
_TW, _R = np.linspace(0.25, 1.5, 11), np.linspace(0, 3, 13)
_JUNCTION = np.array((
    (0.006211, 0.04675, 0.138, 0.2927, 0.5255, 0.852, 1.289, 1.855, 2.568, 3.45, 4.523, 5.81, 7.335),
    (0.02417, 0.07767, 0.1897, 0.3723, 0.6402, 1.01, 1.498, 2.124, 2.907, 3.87, 5.033, 6.423, 8.063),
    (0.05236, 0.1192, 0.2532, 0.4652, 0.7703, 1.185, 1.728, 2.417, 3.275, 4.321, 5.581, 7.079, 8.839),
    (0.09177, 0.1723, 0.329, 0.5718, 0.9158, 1.378, 1.978, 2.734, 3.669, 4.804, 6.164, 7.774, 9.66),
    (0.143, 0.2375, 0.4176, 0.6922, 1.077, 1.589, 2.247, 3.073, 4.088, 5.315, 6.778, 8.505, 10.52),
    (0.2061, 0.3149, 0.5189, 0.826, 1.252, 1.815, 2.534, 3.432, 4.529, 5.851, 7.423, 9.271, 11.42),
    (0.2806, 0.4039, 0.6322, 0.9726, 1.441, 2.056, 2.838, 3.809, 4.992, 6.412, 8.094, 10.07, 12.36),
    (0.3658, 0.5036, 0.7565, 1.131, 1.642, 2.311, 3.157, 4.203, 5.473, 6.993, 8.788, 10.89, 13.32),
    (0.46, 0.6124, 0.8901, 1.298, 1.854, 2.576, 3.487, 4.61, 5.97, 7.592, 9.503, 11.73, 14.31),
    (0.5613, 0.7284, 1.031, 1.473, 2.073, 2.85, 3.827, 5.028, 6.478, 8.204, 10.23, 12.6, 15.32),
    (0.667, 0.8487, 1.176, 1.653, 2.297, 3.129, 4.173, 5.453, 6.995, 8.827, 10.98, 13.48, 16.35))) ** 0.25


def _junction(tw, r):
    '''Interpolated on the fourth root, which is nearly linear in both ratios.'''
    return float(np.interp(tw, _TW, [np.interp(r, _R, row) for row in _JUNCTION])) ** 4


def _dimension(value, name):
    return positive(value, f'{name} [m]', MAX_DIMENSION)


@dataclass(frozen=True)
class MemberSection:
    '''
    Constants of one uniform cross-section. Use one of the constructors, not the class itself.

    It is the St Venant torsion constant, Iw the warping constant and z_shear_centre the z coordinate of the shear
    centre. The plastic moduli of a T-section are None: it is for axial compression only.
    '''
    kind: str
    h: float
    b: float
    tw: float
    tf: float
    r: float
    A: float
    Iy: float
    Iz: float
    It: float
    Iw: float
    Wel_y: float
    Wel_z: float
    Wpl_y: float | None
    Wpl_z: float | None
    z_shear_centre: float = 0.0
    forming: str | None = None

    @classmethod
    def rolled_i(cls, h, b, tw, tf, r):
        '''
        Rolled I- or H-section with parallel flanges: depth, width, web, flange, root radius. The torsion constant is
        verified for tw/tf from 0.25 to 1.5, r/tf up to 3, and flanges that project at least tf beyond the root radius.
        '''
        r = number(r, 'r [m]', 0.0, MAX_DIMENSION)
        section = cls._i_section('rolled I', h, b, tw, tf, r)
        if section.tw < 0.25 * section.tf or r > 3 * section.tf or (section.b - section.tw) / 2 - r < section.tf * (1 - 1e-12):
            raise MemberInputError('The proportions are outside the verified range of the torsion constant')
        return section

    @classmethod
    def welded_i(cls, h, b, tw, tf):
        '''Welded I-section with equal flanges. The welds are not included in the constants.'''
        return cls._i_section('welded I', h, b, tw, tf, 0.0)

    @classmethod
    def _i_section(cls, kind, h, b, tw, tf, r):
        h, b, tw, tf = (_dimension(v, n) for v, n in ((h, 'h'), (b, 'b'), (tw, 'tw'), (tf, 'tf')))
        hw = h - 2 * tf
        if hw - 2 * r <= 0 or b - tw - 2 * r <= 0:
            raise MemberInputError('The flanges, web and root radii do not fit within h and b')
        if tw > 1.5 * tf:
            raise MemberInputError('tw above 1.5 tf is outside the verified range of the torsion constant')
        area = (1 - math.pi / 4) * r ** 2                               # one root fillet
        lever = r * (10 - 3 * math.pi) / (12 - 3 * math.pi)             # its centroid from the web and from the flange
        own = r ** 4 * (1 / 3 - math.pi / 16 - 1 / (9 * (4 - math.pi)))  # its second moment about the own centroid
        zf, yf = hw / 2 - lever, tw / 2 + lever
        hs = h - tf
        Iy = b * tf ** 3 / 6 + b * tf * hs ** 2 / 2 + tw * hw ** 3 / 12 + 4 * (own + area * zf ** 2)
        Iz = tf * b ** 3 / 6 + hw * tw ** 3 / 12 + 4 * (own + area * yf ** 2)
        # Three rectangles with the loss at the flange ends. The junctions are left out for welded sections, which makes
        # It slightly low
        It = 2 / 3 * b * tf ** 3 + hw * tw ** 3 / 3 - 0.420 * tf ** 4
        if kind == 'rolled I':
            # The interpolation is up to 0.4 % high; the factor keeps It below the exact value everywhere
            It = 0.995 * (It + 2 * _junction(tw / tf, r / tf) * tf ** 4)
        return cls(kind, h, b, tw, tf, r, A=2 * b * tf + hw * tw + 4 * area, Iy=Iy, Iz=Iz, It=It,
                   Iw=tf * b ** 3 * hs ** 2 / 24, Wel_y=2 * Iy / h, Wel_z=2 * Iz / b,
                   Wpl_y=b * tf * hs + tw * hw ** 2 / 4 + 4 * area * zf,
                   Wpl_z=tf * b ** 2 / 2 + hw * tw ** 2 / 4 + 4 * area * yf)

    @classmethod
    def tube(cls, diameter, thickness, forming):
        '''Round tube: outer diameter, thickness, and 'hot finished' or 'cold formed'.'''
        d, t = _dimension(diameter, 'diameter'), _dimension(thickness, 'thickness')
        choice(forming, 'forming', (HOT_FINISHED, COLD_FORMED))
        if 2 * t >= d:
            raise MemberInputError('The tube thickness must be less than half the diameter')
        inner = d - 2 * t
        inertia, plastic = math.pi / 64 * (d ** 4 - inner ** 4), (d ** 3 - inner ** 3) / 6
        return cls('tube', d, d, t, t, 0.0, A=math.pi * t * (d - t), Iy=inertia, Iz=inertia, It=2 * inertia, Iw=0.0,
                   Wel_y=2 * inertia / d, Wel_z=2 * inertia / d, Wpl_y=plastic, Wpl_z=plastic, forming=forming)

    @classmethod
    def welded_box(cls, h, b, tw, tf):
        '''Welded rectangular box from four plates, with the webs at the flange edges. Warping is neglected.'''
        h, b, tw, tf = (_dimension(v, n) for v, n in ((h, 'h'), (b, 'b'), (tw, 'tw'), (tf, 'tf')))
        hi, bi = h - 2 * tf, b - 2 * tw
        if hi <= 0 or bi <= 0:
            raise MemberInputError('The plates do not fit within h and b')
        Iy, Iz = (b * h ** 3 - bi * hi ** 3) / 12, (h * b ** 3 - hi * bi ** 3) / 12
        hm, bm = h - tf, b - tw
        return cls('welded box', h, b, tw, tf, 0.0, A=b * h - bi * hi, Iy=Iy, Iz=Iz,
                   It=4 * (hm * bm) ** 2 / (2 * bm / tf + 2 * hm / tw), Iw=0.0, Wel_y=2 * Iy / h, Wel_z=2 * Iz / b,
                   Wpl_y=(b * h ** 2 - bi * hi ** 2) / 4, Wpl_z=(h * b ** 2 - hi * bi ** 2) / 4)

    @classmethod
    def tee(cls, web_height, web_thickness, flange_width, flange_thickness):
        '''T-section from two rectangles, as the T-bar in ANYfem. The web height does not include the flange.'''
        hw, tw = _dimension(web_height, 'web_height'), _dimension(web_thickness, 'web_thickness')
        b, tf = _dimension(flange_width, 'flange_width'), _dimension(flange_thickness, 'flange_thickness')
        if tw > b:
            raise MemberInputError('The web must not be thicker than the flange width')
        web, flange = hw * tw, b * tf
        zc = (web * hw / 2 + flange * (hw + tf / 2)) / (web + flange)     # from the web tip
        Iy = tw * hw ** 3 / 12 + web * (zc - hw / 2) ** 2 + b * tf ** 3 / 12 + flange * (hw + tf / 2 - zc) ** 2
        Iz = (hw * tw ** 3 + tf * b ** 3) / 12
        It = (hw * tw ** 3 + b * tf ** 3) / 3 - 0.210 * tf ** 4 - 0.105 * tw ** 4      # with the loss at the free ends
        if It <= 0:
            raise MemberInputError('The plates of the T-section are too short for their thickness')
        return cls('T', hw + tf, b, tw, tf, 0.0, A=web + flange, Iy=Iy, Iz=Iz, It=It,
                   Iw=(b * tf) ** 3 / 144 + (hw * tw) ** 3 / 36, Wel_y=Iy / max(zc, hw + tf - zc), Wel_z=2 * Iz / b,
                   Wpl_y=None, Wpl_z=None, z_shear_centre=hw + tf / 2 - zc)

    @property
    def is_i(self):
        return self.kind in ('rolled I', 'welded I')

    @property
    def is_open(self):
        return self.is_i or self.kind == 'T'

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
_TW, _R = np.linspace(0.25, 1.5, 11), np.array((0, 0.0625, 0.125, *np.linspace(0.25, 3, 12)))
_JUNCTION = np.array((
    (0.006293, 0.01254, 0.02097, 0.04683, 0.1381, 0.2928, 0.5256, 0.852, 1.289, 1.855, 2.568, 3.45, 4.523, 5.81, 7.335),
    (0.02429, 0.03297, 0.0443, 0.07779, 0.1899, 0.3724, 0.6403, 1.01, 1.498, 2.124, 2.907, 3.87, 5.034, 6.423, 8.063),
    (0.05252, 0.06365, 0.07796, 0.1194, 0.2533, 0.4653, 0.7704, 1.185, 1.728, 2.417, 3.275, 4.322, 5.581, 7.079, 8.84),
    (0.09198, 0.1056, 0.123, 0.1725, 0.3292, 0.572, 0.916, 1.379, 1.978, 2.734, 3.669, 4.804, 6.164, 7.774, 9.66),
    (0.1432, 0.1594, 0.1799, 0.2378, 0.4179, 0.6924, 1.077, 1.589, 2.247, 3.073, 4.088, 5.315, 6.779, 8.506, 10.52),
    (0.2063, 0.2251, 0.2488, 0.3151, 0.5191, 0.8263, 1.252, 1.815, 2.535, 3.432, 4.53, 5.852, 7.423, 9.271, 11.42),
    (0.281, 0.3023, 0.3292, 0.4042, 0.6325, 0.9729, 1.441, 2.056, 2.839, 3.809, 4.992, 6.412, 8.094, 10.07, 12.36),
    (0.3661, 0.3902, 0.4202, 0.5039, 0.7568, 1.131, 1.643, 2.311, 3.157, 4.203, 5.474, 6.993, 8.789, 10.89, 13.32),
    (0.4604, 0.4871, 0.5204, 0.6128, 0.8905, 1.299, 1.854, 2.577, 3.488, 4.611, 5.97, 7.592, 9.503, 11.73, 14.31),
    (0.5617, 0.5911, 0.6276, 0.7288, 1.031, 1.474, 2.073, 2.851, 3.828, 5.029, 6.479, 8.205, 10.23, 12.6, 15.32),
    (0.6675, 0.6995, 0.7393, 0.8492, 1.177, 1.653, 2.298, 3.13, 4.174, 5.454, 6.996, 8.827, 10.98, 13.48, 16.35))) ** 0.25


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
        if section.tw < 0.25 * section.tf or r > 3 * section.tf or (section.b - section.tw) / 2 - r < section.tf:
            raise MemberInputError('The proportions are outside the verified range of the torsion constant')
        return section

    @classmethod
    def welded_i(cls, h, b, tw, tf):
        '''
        Welded I-section with equal flanges. The welds are not included in the constants. The torsion constant is
        verified for flanges that project at least 0.5 tf from the web, and a web at least as deep as tf.
        '''
        section = cls._i_section('welded I', h, b, tw, tf, 0.0)
        if section.b - section.tw < section.tf or section.h - 2 * section.tf < section.tf:
            raise MemberInputError('The proportions are outside the verified range of the torsion constant')
        return section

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
            # The interpolation is up to 0.25 % high; the factor keeps It below the exact value everywhere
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
        '''
        Welded rectangular box from four plates, with the webs at the flange edges. Warping is neglected, and so is the
        torsional stiffness of each plate by itself. The space between two plates must be at least their thickness.
        '''
        h, b, tw, tf = (_dimension(v, n) for v, n in ((h, 'h'), (b, 'b'), (tw, 'tw'), (tf, 'tf')))
        hi, bi = h - 2 * tf, b - 2 * tw
        if hi < tf or bi < tw:
            raise MemberInputError('The plates do not fit within h and b with a space between them')
        Iy, Iz = (b * h ** 3 - bi * hi ** 3) / 12, (h * b ** 3 - hi * bi ** 3) / 12
        hm, bm = h - tf, b - tw
        return cls('welded box', h, b, tw, tf, 0.0, A=b * h - bi * hi, Iy=Iy, Iz=Iz,
                   It=4 * (hm * bm) ** 2 / (2 * bm / tf + 2 * hm / tw), Iw=0.0, Wel_y=2 * Iy / h, Wel_z=2 * Iz / b,
                   Wpl_y=(b * h ** 2 - bi * hi ** 2) / 4, Wpl_z=(h * b ** 2 - hi * bi ** 2) / 4)

    @classmethod
    def tee(cls, web_height, web_thickness, flange_width, flange_thickness):
        '''
        T-section from two rectangles, as the T-bar in ANYfem. The web height does not include the flange. The torsion
        constant is verified for webs up to 2 flange thicknesses thick and at least as deep as thick, and flanges that
        project at least 0.5 flange thickness from the web.
        '''
        hw, tw = _dimension(web_height, 'web_height'), _dimension(web_thickness, 'web_thickness')
        b, tf = _dimension(flange_width, 'flange_width'), _dimension(flange_thickness, 'flange_thickness')
        if tw > 2 * tf or hw < tw or b - tw < tf:
            raise MemberInputError('The proportions are outside the verified range of the torsion constant')
        web, flange = hw * tw, b * tf
        zc = (web * hw / 2 + flange * (hw + tf / 2)) / (web + flange)     # from the web tip
        Iy = tw * hw ** 3 / 12 + web * (zc - hw / 2) ** 2 + b * tf ** 3 / 12 + flange * (hw + tf / 2 - zc) ** 2
        Iz = (hw * tw ** 3 + tf * b ** 3) / 12
        It = (hw * tw ** 3 + b * tf ** 3) / 3 - 0.210 * tf ** 4 - 0.105 * tw ** 4      # with the loss at the free ends
        return cls('T', hw + tf, b, tw, tf, 0.0, A=web + flange, Iy=Iy, Iz=Iz, It=It,
                   Iw=(b * tf) ** 3 / 144 + (hw * tw) ** 3 / 36, Wel_y=Iy / max(zc, hw + tf - zc), Wel_z=2 * Iz / b,
                   Wpl_y=None, Wpl_z=None, z_shear_centre=hw + tf / 2 - zc)

    @property
    def is_i(self):
        return self.kind in ('rolled I', 'welded I')

    @property
    def is_open(self):
        return self.is_i or self.kind == 'T'

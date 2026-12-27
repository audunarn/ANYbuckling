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

# Extra torsion constant of one flange-web junction of a rolled section, divided by tf^4, by tw/tf (rows) and r/tf
# (columns). Own finite-difference solutions of the torsion problem; the published expression for this term is up to
# 40 % too high for large root radii.
_TW = (0.25, 0.375, 0.5, 0.625, 0.75, 1, 1.25, 1.5)
_R = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
_JUNCTION = np.array((
    (0.0224, 0.0625, 0.1525, 0.2981, 0.5286, 0.8706, 1.2906, 2.5903, 4.5752, 7.2961),
    (0.0420, 0.0945, 0.2051, 0.3770, 0.6425, 1.0293, 1.4988, 2.9306, 5.0906, 8.0225),
    (0.0718, 0.1373, 0.2695, 0.4694, 0.7718, 1.2060, 1.7279, 3.2991, 5.6436, 8.7969),
    (0.1129, 0.1917, 0.3463, 0.5755, 0.9167, 1.4005, 1.9772, 3.6941, 6.2316, 9.6160),
    (0.1657, 0.2583, 0.4361, 0.6956, 1.0769, 1.6121, 2.2458, 4.1139, 6.8521, 10.4764),
    (0.3067, 0.4276, 0.6531, 0.9758, 1.4404, 2.0829, 2.8357, 5.0202, 8.1795, 12.3074),
    (0.4894, 0.6393, 0.9135, 1.3014, 1.8525, 2.6064, 3.4835, 5.9992, 9.6014, 14.2595),
    (0.6999, 0.8788, 1.2022, 1.6563, 2.2956, 3.1636, 4.1686, 7.0262, 11.0883, 16.2986))) ** 0.25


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
            It += 2 * _junction(tw / tf, r / tf) * tf ** 4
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

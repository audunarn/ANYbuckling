'''
Elastic critical loads of uniform members between fork supports (no lateral displacement and no twist at the ends,
free rotation and warping). These are results of elastic beam theory and do not belong to a design standard.

Units are N, m and Pa. Compression and critical loads are positive.
'''
import math

import numpy as np

from ._input import modulus, number, positive

_MODES = 24
_XI, _WEIGHT = np.polynomial.legendre.leggauss(96)
_XI, _WEIGHT = (_XI + 1) / 2, _WEIGHT / 2
_ORDER = np.arange(1, _MODES + 1) * math.pi
_SINE = math.sqrt(2) * np.sin(np.outer(_XI, _ORDER))        # orthonormal on 0..1


def n_cr_flexural(E, inertia, length):
    '''Flexural buckling load for the buckling length.'''
    E, inertia, length = modulus(E, 'E'), positive(inertia, 'second moment of area'), positive(length, 'buckling length')
    return math.pi ** 2 * E * inertia / length ** 2


def n_cr_torsional(E, G, A, Iy, Iz, It, Iw, z_shear_centre, length):
    '''Torsional buckling load about the shear centre, for the torsional buckling length.'''
    E, G, length = modulus(E, 'E'), modulus(G, 'G'), positive(length, 'torsional buckling length')
    A, Iy, Iz, It = (positive(v, n) for v, n in ((A, 'A'), (Iy, 'Iy'), (Iz, 'Iz'), (It, 'It')))
    Iw, z0 = number(Iw, 'Iw', 0.0), number(z_shear_centre, 'z_shear_centre')
    return (G * It + math.pi ** 2 * E * Iw / length ** 2) / ((Iy + Iz) / A + z0 ** 2)


def n_cr_flexural_torsional(E, G, A, Iy, Iz, It, Iw, z_shear_centre, length_z, length_t):
    '''
    Lowest load for buckling sideways (about z) combined with twist, for a section that is symmetric about z.
    Without a distance between centroid and shear centre it is the lower of the two separate loads.
    '''
    nz = n_cr_flexural(E, Iz, length_z)
    nt = n_cr_torsional(E, G, A, Iy, Iz, It, Iw, z_shear_centre, length_t)
    z0 = float(z_shear_centre)
    coupling = z0 ** 2 / ((Iy + Iz) / A + z0 ** 2)
    # Smaller root of (1 - coupling) N^2 - (nz + nt) N + nz nt = 0, written without cancellation
    total = nz + nt
    return 2 * nz * nt / (total + math.sqrt((nz - nt) ** 2 + 4 * coupling * nz * nt))


def lateral_torsional_factor(E, G, Iz, It, Iw, length, My_start, My_end, qz=0.0, load_height=0.0):
    '''
    Factor on the moment diagram at which a doubly symmetric member buckles sideways between fork supports.

    The diagram is linear between My_start and My_end, plus a uniform load qz [N/m, positive along +z] that acts
    load_height above the shear centre (positive along +z). A positive My gives tension at positive z. A load that
    points towards the shear centre lowers the factor. The critical moment is the factor times the largest moment.
    Without moment the factor is infinite.

    The twist is a sum of 24 sine terms, and the lateral displacement is eliminated exactly.
    '''
    E, G, L = modulus(E, 'E'), modulus(G, 'G'), positive(length, 'length')
    Iz, It, Iw = positive(Iz, 'Iz'), positive(It, 'It'), number(Iw, 'Iw', 0.0)
    a, b = number(My_start, 'My_start [Nm]'), number(My_end, 'My_end [Nm]')
    q, z = number(qz, 'qz [N/m]'), number(load_height, 'load_height [m]')
    scale = max(abs(a), abs(b), abs(q) * L ** 2 / 8)
    if scale == 0:
        return math.inf
    a, b, q = a / scale, b / scale, q / scale
    moment = a * (1 - _XI) + b * _XI + q * L ** 2 * _XI * (1 - _XI) / 2
    root = np.sqrt((G * It + E * Iw * (_ORDER / L) ** 2) * (_ORDER / L) ** 2)
    # Buckling: K c = f B c + f^2 D'D c. With K = diag(root^2) this is a symmetric standard problem in 1/f.
    curvature = np.linalg.qr((moment * np.sqrt(_WEIGHT / (E * Iz)))[:, None] * _SINE / root, mode='r')
    height = np.diag(-q * z / root ** 2)
    matrix = np.block([[height, curvature.T], [curvature, np.zeros_like(curvature)]])
    return float(1 / np.linalg.eigvalsh(matrix)[-1] / scale)

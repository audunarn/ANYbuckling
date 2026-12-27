'''
Independent reference calculations for the member checks. Nothing here imports anybuckling.

* ``eigen_factor``: finite-element eigenvalue of a thin-walled beam on fork supports (cubic Hermite
  elements for lateral displacement, twist and vertical displacement).
* ``torsion_constant_fd``: St Venant torsion constant of an I-section from the Prandtl stress function.
* ``ec3_*``: plain arithmetic of EN 1993-1-1:2005 6.3 for class 1/2 I-sections, in N and mm.
'''
import math

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spl

_G, _W = np.polynomial.legendre.leggauss(5)


def eigen_factor(E, G, Iy, Iz, It, Iw, L, A=1.0, compression=0.0, z0=0.0, moment=None, q_down=0.0, height=0.0, n=24):
    '''
    Lowest positive factor on (compression, moment(x), q_down) that gives buckling. ``z0`` is the distance between
    shear centre and centroid, ``height`` the height of the load ``q_down`` above the shear centre.
    '''
    size, l = 6 * (n + 1), L / n
    K, S = np.zeros((size, size)), np.zeros((size, size))
    i02 = (Iy + Iz) / A + z0 ** 2
    for i in range(n):
        for g, w in zip(_G, _W):
            x, c = (g + 1) / 2, w * l / 2
            H = [1 - 3 * x ** 2 + 2 * x ** 3, l * (x - 2 * x ** 2 + x ** 3), 3 * x ** 2 - 2 * x ** 3, l * (x ** 3 - x ** 2)]
            D = np.array([-6 * x + 6 * x ** 2, l * (1 - 4 * x + 3 * x ** 2), 6 * x - 6 * x ** 2, l * (3 * x ** 2 - 2 * x)]) / l
            C = np.array([-6 + 12 * x, l * (-4 + 6 * x), 6 - 12 * x, l * (6 * x - 2)]) / l ** 2

            def row(values, k):
                r = np.zeros(size)
                r[[6 * i + k, 6 * i + k + 1, 6 * i + 6 + k, 6 * i + 7 + k]] = values
                return r

            v1, v2, t0, t1, t2, w1, w2 = (row(D, 0), row(C, 0), row(H, 2), row(D, 2), row(C, 2), row(D, 4), row(C, 4))
            o = np.outer
            K += c * (E * Iz * o(v2, v2) + E * Iw * o(t2, t2) + G * It * o(t1, t1) + E * Iy * o(w2, w2))
            S += c * compression * (o(v1, v1) + o(w1, w1) + i02 * o(t1, t1) + z0 * (o(v1, t1) + o(t1, v1)))
            if moment is not None:
                S += c * (moment((i + x) * l) * (o(v2, t0) + o(t0, v2)) + q_down * height * o(t0, t0))
    free = np.setdiff1d(np.arange(size), [0, 2, 4, 6 * n, 6 * n + 2, 6 * n + 4])
    mu = scipy.linalg.eigh(S[np.ix_(free, free)], K[np.ix_(free, free)], eigvals_only=True)
    return 1 / mu[-1]


def torsion_constant_fd(h, b, tw, tf, r, d):
    """
    Finite differences on a quarter of the section, with the true position of the root fillet between the grid points
    (Shortley-Weller), so that the error falls with d squared. h/2, b/2, tw/2 and tf must be multiples of ``d``.
    """
    ny, nz, hi = round(b / 2 / d), round(h / 2 / d), h / 2 - tf
    yc, zc, e = tw / 2 + r, hi - r, 1e-9 * d
    Y, Z = np.meshgrid(np.arange(ny + 1) * d, np.arange(nz + 1) * d, indexing='ij')
    inside = (Y < tw / 2 - e) | (Z > hi + e)
    inside |= (Y < yc - e) & (Z > zc + e) & ((Y - yc) ** 2 + (Z - zc) ** 2 > (r + e) ** 2)
    inside &= (Y < b / 2 - e) & (Z < h / 2 - e)
    I, J = np.nonzero(inside)
    n, y, z = len(I), I * d, J * d
    index = -np.ones(inside.shape, int)
    index[inside] = np.arange(n)
    right, left, up, down = (np.full(n, float(d)) for _ in range(4))
    k = (index[np.minimum(I + 1, ny), J] < 0) & (z > zc + e) & (z < hi - e)
    right[k] = np.minimum(d, yc - np.sqrt(np.maximum(r ** 2 - (z[k] - zc) ** 2, 0)) - y[k])
    k = (index[I, abs(J - 1)] < 0) & (y > tw / 2 + e) & (y < yc - e)
    down[k] = np.minimum(d, z[k] - zc - np.sqrt(np.maximum(r ** 2 - (y[k] - yc) ** 2, 0)))
    rows, columns, values = [np.arange(n)], [np.arange(n)], [2 / (right * left) + 2 / (up * down)]
    for di, dj, own, other in ((1, 0, right, left), (-1, 0, left, right), (0, 1, up, down), (0, -1, down, up)):
        k = index[abs(I + di), abs(J + dj)]
        rows.append(np.arange(n)[k >= 0])
        columns.append(k[k >= 0])
        values.append(-(2 / (own * (own + other)))[k >= 0])
    matrix = sp.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), (n, n))
    phi = spl.spsolve(matrix, np.full(n, 2.0))
    return 8 * d ** 2 * (phi * np.where(I == 0, .5, 1) * np.where(J == 0, .5, 1)).sum()


def plate_torsion_constant_fd(plates, d):
    '''Section of stacked rectangles (half width, z0, z1) from the bottom up, symmetric about y = 0. Two grids, extrapolated.'''
    def solve(d):
        ny, nz = round(max(p[0] for p in plates) / d), round(plates[-1][2] / d)
        Y, Z = np.meshgrid(np.arange(ny + 1) * d, np.arange(nz + 1) * d, indexing='ij')
        inside = np.zeros(Y.shape, bool)
        for w, low, high in plates:
            inside |= (Y < w - 1e-9) & (Z > low + 1e-9) & (Z < high - 1e-9)
        for below, above in zip(plates, plates[1:]):
            inside |= (abs(Z - above[1]) < 1e-9) & (Y < min(below[0], above[0]) - 1e-9)
        index, (I, J) = -np.ones(inside.shape, int), np.nonzero(inside)
        n = len(I)
        index[inside] = np.arange(n)
        rows, columns, values = [np.arange(n)], [np.arange(n)], [np.full(n, 4.0)]
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = index[abs(I + di), J + dj]
            rows.append(np.arange(n)[k >= 0])
            columns.append(k[k >= 0])
            values.append(np.full((k >= 0).sum(), -1.0))
        matrix = sp.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), (n, n))
        return 4 * d ** 2 * (spl.spsolve(matrix, np.full(n, 2 * d ** 2)) * np.where(I == 0, .5, 1)).sum()
    return (4 * solve(d / 2) - solve(d)) / 3


def box_torsion_constant_fd(h, b, tw, tf, d):
    '''Cell-centred grid on a quarter of the section. The hole is a region in which the stress function is constant.'''
    ny, nz = round(b / 2 / d), round(h / 2 / d)
    Y, Z = np.meshgrid((np.arange(ny) + .5) * d, (np.arange(nz) + .5) * d, indexing='ij')
    k = np.where((Y < b / 2 - tw) & (Z < h / 2 - tf), 1e7, 1.0)
    index, diagonal = np.arange(ny * nz).reshape(ny, nz), np.zeros((ny, nz))
    diagonal[-1] += 2 * k[-1]
    diagonal[:, -1] += 2 * k[:, -1]
    diagonal, rows, columns, values = diagonal.ravel(), [], [], []
    for a, c, ka, kc in ((index[:-1], index[1:], k[:-1], k[1:]), (index[:, :-1], index[:, 1:], k[:, :-1], k[:, 1:])):
        a, c, w = a.ravel(), c.ravel(), (2 * ka * kc / (ka + kc)).ravel()
        rows, columns, values = rows + [a, c], columns + [c, a], values + [-w, -w]
        np.add.at(diagonal, a, w)
        np.add.at(diagonal, c, w)
    every = index.ravel()
    matrix = sp.csc_matrix((np.concatenate(values + [diagonal]), (np.concatenate(rows + [every]), np.concatenate(columns + [every]))))
    return 8 * d ** 2 * spl.spsolve(matrix, np.full(ny * nz, 2 * d * d)).sum()


ALPHA = {'a0': .13, 'a': .21, 'b': .34, 'c': .49, 'd': .76}


def ec3_chi(slenderness, curve):
    '''Larger root form of the Ayrton-Perry equation, solved as a quadratic in chi (not the form used in the code).'''
    eta = ALPHA[curve] * max(slenderness - .2, 0)
    s2 = slenderness ** 2
    if s2 == 0:
        return 1.0
    # (1 - chi)(1 - chi s2) = eta chi
    b = 1 + s2 + eta
    return min(1.0, (b - math.sqrt(b * b - 4 * s2)) / (2 * s2))

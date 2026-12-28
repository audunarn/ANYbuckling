'''
Independent reference for tripping: finite strip solution of one bay of a stiffened panel, thin folded plates with membrane and
bending action, 8 strips in the plate, 6 in the web and 4 in the flange (Cheung's strips: linear u and v, cubic w).

All movements follow sin(m pi x / L), u follows cos: the exact shape between frames that hold the section sideways and vertically
and leave it free to warp.  The bay repeats across the panel, neighbouring stiffeners moving alike (+1) or opposite (-1).  The
web spans its clear height; rigid links join it to the mid-planes of plate and flange.  Nothing here uses the solver.
MPa, mm, compression positive.
'''
import math

import numpy as np
from scipy.linalg import eigh

E, NU = 210000.0, 0.3


def _strip(b, t, k):
    '''Stiffness and work of a unit stress along x and across, for u1 v1 w1 q1 u2 v2 w2 q2 in the axes of the strip.'''
    membrane, shear, bending = E * t / (1 - NU ** 2), E * t / 2 / (1 + NU), E * t ** 3 / 12 / (1 - NU ** 2)
    stiffness, along, across = np.zeros((3, 8, 8))
    points, weights = np.polynomial.legendre.leggauss(5)
    for y, weight in zip((points + 1) / 2, weights / 2 * b):
        linear, slope = np.array([1 - y, y]), np.array([-1, 1]) / b
        cubic = np.array([1 - 3 * y ** 2 + 2 * y ** 3, b * (y - 2 * y ** 2 + y ** 3), 3 * y ** 2 - 2 * y ** 3, b * (y ** 3 - y ** 2)])
        first = np.array([-6 * y + 6 * y ** 2, b * (1 - 4 * y + 3 * y ** 2), 6 * y - 6 * y ** 2, b * (3 * y ** 2 - 2 * y)]) / b
        second = np.array([-6 + 12 * y, b * (-4 + 6 * y), 6 - 12 * y, b * (6 * y - 2)]) / b ** 2
        ex, ey, g, cx, cy, cxy, w, wy, v = np.zeros((9, 8))
        ex[[0, 4]], ey[[1, 5]], g[[0, 4]], g[[1, 5]] = -k * linear, slope, slope, k * linear
        cx[[2, 3, 6, 7]], cy[[2, 3, 6, 7]], cxy[[2, 3, 6, 7]] = k * k * cubic, -second, 2 * k * first
        w[[2, 3, 6, 7]], wy[[2, 3, 6, 7]], v[[1, 5]] = cubic, first, linear
        o = np.outer
        stiffness += weight * (membrane * (o(ex, ex) + o(ey, ey) + NU * (o(ex, ey) + o(ey, ex))) + shear * o(g, g)
                               + bending * (o(cx, cx) + o(cy, cy) + NU * (o(cx, cy) + o(cy, cx)) + (1 - NU) / 2 * o(cxy, cxy)))
        along += weight * t * k * k * (o(w, w) + o(v, v))
        across += weight * t * o(wy, wy)
    return stiffness, along, across


def strip_model(spacing, plate, stiffener, k, parts=(8, 6, 4)):
    '''Stiffness, work of unit sigma_x in the plate, of unit sigma_x in the stiffener, of unit sigma_y in the plate.'''
    kind, height, web, width, flange = stiffener
    flanged = kind != 'Flatbar' and width > 0
    np_, nw, nf = parts
    y = 0.5 * (1 - np.cos(np.linspace(0, math.pi, np_ + 1))) * spacing
    strips = [(i, i + 1, y[i + 1] - y[i], plate, 0, 0, 0, True) for i in range(np_)]
    count, last = np_ + 1, 0
    for i in range(nw):
        links = plate / 2 if i == 0 else 0, -flange / 2 if flanged and i == nw - 1 else 0
        strips.append((last, count, height / nw, web, 90, *links, False))
        count, last = count + 1, count
    top = last
    for side in ((0, 180) if kind == 'T-bar' else (0,)) if flanged else ():
        last, pieces = top, nf // 2 if kind == 'T-bar' else nf
        breadth = (width / 2 if kind == 'T-bar' else width - web / 2) / pieces
        for _ in range(pieces):
            strips.append((last, count, breadth, flange, side, 0, 0, False))
            count, last = count + 1, count
    total = np.zeros((4, 4 * count, 4 * count))
    for i, j, breadth, thickness, angle, low, high, is_plate in strips:
        stiffness, along, across = _strip(breadth, thickness, k)
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        turn, link = np.zeros((8, 8)), np.eye(8)
        for a, offset in ((0, low), (4, high)):
            turn[a, a] = turn[a + 3, a + 3] = 1
            turn[a + 1:a + 3, a + 1:a + 3] = [[c, s], [-s, c]]
            link[a + 1, a + 3], link[a, a + 2] = -offset, -offset * k  # v = v0 - o q, u = u0 - o w,x
        change = turn @ link
        at = np.ix_(*[np.r_[4 * i:4 * i + 4, 4 * j:4 * j + 4]] * 2)
        total[0][at] += change.T @ stiffness @ change
        total[1 if is_plate else 2][at] += change.T @ along @ change
        if is_plate:
            total[3][at] += change.T @ across @ change
    return total, np_, top


def tripping_factor(length, spacing, plate, stiffener, plate_stress, stiffener_stress, transverse=0.0, waves=range(1, 9)):
    '''Load factor and half-waves of the lowest mode in which the web top moves sideways most: at least 0.9 of the largest movement
    of the web and more than three times the deflection of the plate.'''
    best = math.inf, 0
    for m in waves:
        matrices, edge, top = strip_model(spacing, plate, stiffener, m * math.pi / length)
        size = matrices.shape[1]
        for neighbour in (-1, 1):
            tie = np.eye(size)
            tie[4 * edge:4 * edge + 4] = 0
            tie[range(4 * edge, 4 * edge + 4), range(4)] = neighbour
            tie = np.delete(tie, range(4 * edge, 4 * edge + 4), axis=1)
            stiffness, along_plate, along_stiffener, across = (tie.T @ a @ tie for a in matrices)
            work = plate_stress * along_plate + stiffener_stress * along_stiffener + transverse * across
            values, vectors = eigh(work, stiffness)
            for value, vector in list(zip(values, vectors.T))[:-11:-1]:
                if value <= 0:
                    break
                shape = (tie @ vector).reshape(-1, 4)
                sideways = np.abs(shape[edge + 1:top + 1, 1])
                if sideways[-1] >= 0.9 * sideways.max() and sideways[-1] > 3 * np.abs(shape[:edge + 1, 2]).max():
                    best = min(best, (1 / value, m))
                    break
    return best

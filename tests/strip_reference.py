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


# --- stresses that vary along the span and over the height ----------------------------------------------------------

def _web_work(spacing, plate, stiffener, parts=(8, 6, 4)):
    '''Work (without wave numbers) of the stress profiles of a beam: plate along and across; axial stress s(x) of the stiffener and
    M(x) (z - z_c) / I, moment positive when it compresses the flange; web shear in equilibrium with s' and M'; vertical web stress in
    equilibrium with M'' (load from the plate).  Area, centroid, second moment, plate edge line and web top as well.'''
    kind, height, web, width, flange = stiffener
    flanged = kind != 'Flatbar' and width > 0
    flange = flange if flanged else 0
    np_, nw, nf = parts
    areas, levels = np.array([spacing * plate, height * web, width * flange]), np.array([0, (plate + height) / 2, plate / 2 + height + flange / 2])
    area = areas.sum()
    zc = areas @ levels / area
    inertia = areas @ (levels - zc) ** 2 + (spacing * plate ** 3 + web * height ** 3 + width * flange ** 3) / 12
    end = plate / 2 + height
    points, weights = np.polynomial.legendre.leggauss(8)
    above = lambda z: web * (end - z) + areas[2]
    first = lambda z: web * ((end ** 2 - z ** 2) / 2 - zc * (end - z)) + areas[2] * (levels[2] - zc)
    carried = lambda z: (first(z + (points + 1) / 2 * (end - z)) * weights).sum() / 2 * (end - z)
    y = 0.5 * (1 - np.cos(np.linspace(0, math.pi, np_ + 1))) * spacing
    strips = [(i, i + 1, y[i + 1] - y[i], 0, 0, 0, 'plate', 0) for i in range(np_)]
    count, last = np_ + 1, 0
    for i in range(nw):
        links = plate / 2 if i == 0 else 0, -flange / 2 if flanged and i == nw - 1 else 0
        strips.append((last, count, height / nw, 90, *links, 'web', plate / 2 + i * height / nw))
        count, last = count + 1, count
    top = last
    for side in ((0, 180) if kind == 'T-bar' else (0,)) if flanged else ():
        last, pieces = top, nf // 2 if kind == 'T-bar' else nf
        for _ in range(pieces):
            strips.append((last, count, (width / 2 if kind == 'T-bar' else width - web / 2) / pieces, side, 0, 0, 'flange', levels[2]))
            count, last = count + 1, count
    work = {name: np.zeros((4 * count, 4 * count)) for name in ('plate', 'across', 's', 's1', 'm', 'm1', 'm2')}
    for i, j, breadth, angle, low, high, part, start in strips:
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        turn, link = np.zeros((8, 8)), np.eye(8)
        for a, offset in ((0, low), (4, high)):
            turn[a, a] = turn[a + 3, a + 3] = 1
            turn[a + 1:a + 3, a + 1:a + 3] = [[c, s], [-s, c]]
            link[a + 1, a + 3] = -offset
        change, at = turn @ link, np.ix_(*[np.r_[4 * i:4 * i + 4, 4 * j:4 * j + 4]] * 2)
        for g, weight in zip((points + 1) / 2, weights / 2 * breadth):
            w, slope, v = np.zeros((3, 8))
            w[[2, 3, 6, 7]] = 1 - 3 * g ** 2 + 2 * g ** 3, breadth * (g - 2 * g ** 2 + g ** 3), 3 * g ** 2 - 2 * g ** 3, breadth * (g ** 3 - g ** 2)
            slope[[2, 3, 6, 7]] = 6 * (g ** 2 - g) / breadth, 1 - 4 * g + 3 * g ** 2, 6 * (g - g ** 2) / breadth, 3 * g ** 2 - 2 * g
            v[[1, 5]] = 1 - g, g
            w, slope, v = w @ change, slope @ change, v @ change
            along = weight * (np.outer(w, w) + np.outer(v, v))
            if part == 'plate':
                work['plate'][at] += plate * along
                work['across'][at] += plate * weight * np.outer(slope, slope)
                continue
            z, thickness = (start + g * breadth, web) if part == 'web' else (start, flange)
            work['s'][at] += thickness * along
            work['m'][at] += thickness * (z - zc) / inertia * along
            if part == 'web':
                work['s1'][at] += weight * above(z) * np.outer(w, slope)
                work['m1'][at] += weight * first(z) / inertia * np.outer(w, slope)
                work['m2'][at] += weight * carried(z) / inertia * np.outer(slope, slope)
    return work, area, zc, inertia, np_, top


def clamped_moment(load, length, u, x):
    '''Moment of a clamped span under the lateral load from the plate side, flange compression positive, at the frames q L^2 / 12;
    u = pi / 2 sqrt(N / N_E), 0 or in compression.'''
    z = 1 - 2 * x / length
    shape = 1.5 * z ** 2 - 0.5 if u < 1e-3 else 3 * (1 - u * np.cos(u * z) / math.sin(u)) / u ** 2
    return load * length ** 2 / 12 * shape


class CoupledStrips:
    '''Lowest load factor on sigma_x and sigma_y (linear along the span) of a continuous panel with the pressure held; the half-waves
    couple through the stresses.  Dense eigenvalues, so the lowest mode of any kind.'''

    def __init__(self, length, spacing, plate, stiffener, waves):
        self.length, self.spacing, self.plate = length, spacing, plate
        self.work, self.area, self.zc, self.inertia, edge, self.top = _web_work(spacing, plate, stiffener)
        self.k = np.array(list(waves)) * math.pi / length
        blocks = [strip_model(spacing, plate, stiffener, k)[0][0] for k in self.k]
        size = blocks[0].shape[0]
        self.sides = []
        for neighbour in (-1, 1):
            tie = np.eye(size)
            tie[4 * edge:4 * edge + 4] = 0
            tie[range(4 * edge, 4 * edge + 4), range(4)] = neighbour
            tie = np.delete(tie, range(4 * edge, 4 * edge + 4), axis=1)
            stiffness = np.zeros((tie.shape[1] * len(self.k),) * 2)
            for i, block in enumerate(blocks):
                at = slice(i * tie.shape[1], (i + 1) * tie.shape[1])
                stiffness[at, at] = tie.T @ block @ tie
            self.sides.append((stiffness, {name: tie.T @ matrix @ tie for name, matrix in self.work.items()}))
        points, weights = np.polynomial.legendre.leggauss(4 * len(self.k) + 16)
        self.x, self.weights = (points + 1) / 2 * length, weights  # 2 / L times the integral over the span

    def _geometric(self, work, plate, across, axial, axial_slope, moment, slope, curvature):
        c, s = np.cos(np.outer(self.k, self.x)) * self.k[:, None], np.sin(np.outer(self.k, self.x))
        over = lambda f, a, b: (a * f * self.weights) @ b.T
        crossed = np.kron(over(axial_slope, c, s), work['s1']) + np.kron(over(slope, c, s), work['m1'])
        return (np.kron(over(plate - moment * self.zc / self.inertia, c, c), work['plate']) + np.kron(over(across, s, s), work['across'])
                + np.kron(over(axial, c, c), work['s']) + np.kron(over(moment, c, c), work['m']) + np.kron(over(curvature, s, s), work['m2'])
                + crossed + crossed.T)

    def lowest(self, factor, sx, sy1, sy2, load):
        '''Lowest eigenvalue of stiffness less work at a load factor; ``load`` per length, positive on the plate side.'''
        one, length = np.ones_like(self.x), self.length
        across = factor * (sy1 + (sy2 - sy1) * self.x / length)
        share = NU * self.spacing * self.plate / self.area
        euler = math.pi ** 2 * E * self.inertia / length ** 2
        u = math.pi / 2 * math.sqrt(factor * sx * self.area / euler)
        moment = lambda x: clamped_moment(load, length, u, x)
        h = 1e-3 * length
        slope = (moment(self.x + h) - moment(self.x - h)) / 2 / h
        curvature = (moment(self.x + h) - 2 * moment(self.x) + moment(self.x - h)) / h ** 2
        fields = (factor * sx + (NU - share) * across, across, factor * sx - share * across, -share * factor * (sy2 - sy1) / length * one,
                  moment(self.x), slope, curvature)
        lowest = []
        for stiffness, work in self.sides:
            size = 1 / np.sqrt(np.diag(stiffness))
            matrix = (stiffness - self._geometric(work, *fields)) * np.outer(size, size)
            lowest.append(eigh(matrix, eigvals_only=True, subset_by_index=[0, 0])[0])
        return min(lowest)

    def factor(self, upper, sx, sy1=0.0, sy2=None, load=0.0, steps=14):
        sy2 = sy1 if sy2 is None else sy2
        low, high = 0.0, upper
        for _ in range(steps):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if self.lowest(middle, sx, sy1, sy2, load) > 0 else (low, middle)
        return 0.5 * (low + high)

'''
Independent path follower for the first singular point (limit point or
bifurcation) of the S3/U3 Ritz model.

Only the definition of the model is taken from the solver under test: the list
of sine modes with their bending stiffness, normal-stress term, pressure force
and imperfection.  Membrane energy, shear coupling, load-dependent stiffness of
the global modes, equilibrium and path following are written here on their own:
the membrane energy from the products of sine terms and Gauss quadrature of the
stresses, the path with small steps of controlled arc length and the
definiteness of the Hessian at every step.
'''
import math

import numpy as np
from scipy import sparse


def positive_definite(matrix):
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return False
    return True


class Energy:
    '''Potential energy of the panel, E(q, load), with gradient and Hessian.'''

    def __init__(self, modes, length, width, t, e, nu, shear, imperfection):
        self.m = np.array([mode.m for mode in modes])
        self.n = np.array([mode.n for mode in modes])
        self.global_ = np.array([mode.family.startswith('global') for mode in modes])
        self.linear = np.array([mode.linear_stiffness for mode in modes])
        self.pressure = np.array([mode.pressure_force for mode in modes])
        self.q0 = np.asarray(imperfection, dtype=float)
        a, b = math.pi * self.m / length, math.pi * self.n / width
        # normal stresses: diagonal; shear: 2 N_xy int w,x w,y between terms of one family
        self.load = np.diag([mode.geometric_stiffness for mode in modes])
        for i, first in enumerate(modes):
            for j, second in enumerate(modes[:i]):
                if first.family == second.family and first.n and second.n:
                    x = self._sin_cos(first.m, second.m, length)  # sin(m_i) cos(m_j)
                    y = self._sin_cos(first.n, second.n, width)
                    xt = self._sin_cos(second.m, first.m, length)
                    yt = self._sin_cos(second.n, first.n, width)
                    value = shear * t * (a[i] * b[j] * xt * y + a[j] * b[i] * x * yt)
                    self.load[i, j] += value
                    self.load[j, i] += value
        # reduction of the longitudinal stiffness of the global modes above local buckling
        local = [mode.linear_stiffness / mode.geometric_stiffness for mode in modes
                 if mode.family == 'local' and mode.geometric_stiffness > 0]
        self.kink = min(local) if local and self.global_.any() else math.inf
        self.reducible = np.zeros(len(modes))
        # membrane: E L(w, w) as cosine/sine products; harmonic key (p, q, sine in y)
        keys, rows, cols, harmonics, values = {}, [], [], [], []

        def add(i, j, p, q, sine, value):
            if value and (p or q):
                rows.append(i), cols.append(j), values.append(value)
                harmonics.append(keys.setdefault((p, q, sine), len(keys)))

        for i in range(len(modes)):
            for j in range(len(modes)):
                if self.n[i] and self.n[j]:
                    twist, bend = a[i] * b[i] * a[j] * b[j], 0.5 * (a[i] ** 2 * b[j] ** 2 + a[j] ** 2 * b[i] ** 2)
                    if abs(twist - bend) <= 1e-12 * bend:
                        bend = twist
                    for sx in (1, -1):
                        for sy in (1, -1):
                            add(i, j, abs(self.m[i] - sx * self.m[j]), abs(self.n[i] - sy * self.n[j]), False,
                                0.25 * (twist - sx * sy * bend))
                elif self.n[i] or self.n[j]:
                    cylinder, plate = (j, i) if self.n[i] else (i, j)
                    for sx in (1, -1):
                        add(i, j, abs(self.m[i] - sx * self.m[j]), self.n[plate], True,
                            -0.25 * sx * a[cylinder] ** 2 * b[plate] ** 2)
        self.pairs = [np.array(x) for x in (rows, cols, harmonics, values)]
        self.count = len(keys)
        p, q, sine = [np.array(x) for x in zip(*keys)]
        px, qy = p * math.pi / length, q * math.pi / width
        airy = e / (px ** 2 + qy ** 2) ** 2
        self.waves, self.airy, self.size = (px, qy, sine), airy, (length, width)
        # exact to round-off for cos(p pi x / L)^2: more than p pi / 2 points
        xs, wx = np.polynomial.legendre.leggauss(int(1.6 * p.max()) + 14)
        ys, wy = np.polynomial.legendre.leggauss(int(1.6 * q.max()) + 14)
        xs, ys = 0.5 * length * (xs + 1), 0.5 * width * (ys + 1)
        weight = np.sqrt(np.outer(wx * length / 2, wy * width / 2).ravel() * t / e)
        cx, sx = np.cos(np.outer(xs, px)), np.sin(np.outer(xs, px))
        cy, sy = np.cos(np.outer(ys, qy)), np.sin(np.outer(ys, qy))
        shape_y, slope_y = np.where(sine, sy, cy), np.where(sine, cy, -sy)
        field = lambda fx, fy: weight[:, None] * (fx[:, None, :] * fy[None, :, :]).reshape(-1, len(p)) * airy
        stress_x, stress_y = -field(cx, shape_y) * qy ** 2, -field(cx, shape_y) * px ** 2
        stress_t = field(sx, slope_y) * px * qy
        self.metric = (stress_x.T @ stress_x + stress_y.T @ stress_y - nu * (stress_x.T @ stress_y + stress_y.T @ stress_x)
                       + 2 * (1 + nu) * stress_t.T @ stress_t)
        self.metric[np.abs(self.metric) < 1e-13 * np.sqrt(np.outer(np.diag(self.metric), np.diag(self.metric)))] = 0
        self.metric = sparse.csr_matrix(self.metric)
        self.offset = np.zeros(self.count)
        self.offset = self.harmonics(self.q0)

    @staticmethod
    def _sin_cos(m, k, length):
        '''int_0^L sin(m pi x / L) cos(k pi x / L) dx.'''
        return 0.0 if (m + k) % 2 == 0 else 2 * length * m / (math.pi * (m * m - k * k))

    def harmonics(self, w):
        i, j, h, c = self.pairs
        return np.bincount(h, c * w[i] * w[j], self.count) - self.offset

    def stiffness(self, load):
        '''Secant stiffness of the buckled plating s = u / (2 u - 1), u = load / local elastic factor.'''
        u = load / self.kink
        return self.linear - self.reducible * (1 - u / (2 * u - 1) if u > 1 else 0.0)

    def stiffness_rate(self, load):
        u = load / self.kink
        return -self.reducible / (2 * u - 1) ** 2 / self.kink if u > 1 else np.zeros(len(self.linear))

    def energy(self, q, load):
        w, harmonic = q + self.q0, self.harmonics(q + self.q0)
        return (0.5 * q @ (self.stiffness(load) * q) + 0.5 * harmonic @ (self.metric @ harmonic)
                - 0.5 * load * (w @ self.load @ w - self.q0 @ self.load @ self.q0) - self.pressure @ q)

    def derivatives(self, q, load):
        i, j, h, c = self.pairs
        w, k = q + self.q0, self.stiffness(load)
        count = len(w)
        force = self.metric @ self.harmonics(w)
        slope = 2 * np.asarray(sparse.coo_matrix((c * w[i], (h, j)), shape=(self.count, count)).todense())
        gradient = k * q + slope.T @ force - load * self.load @ w - self.pressure
        hessian = (slope.T @ (self.metric @ slope) - load * self.load + np.diag(k)
                   + 2 * np.bincount(i * count + j, c * force[h], count * count).reshape(count, count))
        return gradient, hessian, self.stiffness_rate(load) * q - self.load @ w


def panel_energy(solver, panel, config, imperfection):
    '''Energy of an S3 or U3 panel with the plate imperfection given per mode.'''
    if isinstance(panel, solver.U3PanelInput):
        modes = solver.build_u3_ritz_modes(panel, config, imperfection)
        return Energy(modes, panel.length, panel.width, panel.plate_thickness, panel.elastic_modulus,
                      panel.poisson_ratio, panel.shear_stress, [mode.imperfection for mode in modes])
    section = solver.build_section_properties(panel)
    panel, _ = solver._ultimate_load_panel(panel, section, config)
    modes = solver.build_ritz_modes(panel, section, config, 1.0, imperfection)
    half = solver.build_ritz_modes(panel, section, config, 0.5, imperfection)
    energy = Energy(modes, panel.length, panel.width, panel.plate_thickness, panel.elastic_modulus,
                    panel.poisson_ratio, panel.shear_stress, [mode.imperfection for mode in modes])
    energy.reducible = 2 * np.array([x.linear_stiffness - y.linear_stiffness for x, y in zip(modes, half)])
    return energy


def first_singular_load(energy, end, share=0.01, disturbance=1e-5):
    '''Follow the path to the load factor ``end``; return the first load with a singular Hessian, or None.

    A small random force keeps the path away from exactly symmetric states: at a stable symmetric bifurcation it
    then turns smoothly into the branch, at an unstable one it has a limit point.
    '''
    size = 1 / np.sqrt(energy.linear)
    noise = np.random.default_rng(1).normal(size=len(size))
    drive = size * (energy.pressure + end * energy.load @ energy.q0)
    noise *= disturbance * np.linalg.norm(drive) / np.linalg.norm(noise)

    def equations(y, load):
        gradient, hessian, rate = energy.derivatives(y * size, load)
        return gradient * size - noise, hessian * size[:, None] * size, rate * size

    y, load = np.zeros(len(size)), 0.0
    for fraction in np.linspace(0, 1, 101):  # pressure in small steps
        for _ in range(60):
            gradient, hessian, rate = equations(y, 0.0)
            gradient += (1 - fraction) * size * energy.pressure
            step = np.linalg.solve(hessian, -gradient)
            y = y + step
            if np.abs(step).max() <= 1e-10 * (np.abs(y).max() + np.abs(size * energy.pressure).max()
                                           + 1e-12 * np.abs(energy.q0 / size).max()):
                break
        else:
            return 0.0
    tangent, steps, scale = None, 0, 1.0
    gradient, hessian, rate = equations(y, load)
    if not positive_definite(hessian):
        return 0.0
    while load < end and steps < 20000:
        total = np.linalg.norm(y + energy.q0 / size)
        weight = total / max(load, 0.05 * end)
        matrix = np.zeros((len(y) + 1, len(y) + 1))
        matrix[:-1, :-1], matrix[:-1, -1] = hessian, rate
        matrix[-1] = np.append(np.zeros(len(y)), 1.0) if tangent is None else tangent * np.append(np.ones(len(y)), weight ** 2)
        direction = np.linalg.solve(matrix, np.append(np.zeros(len(y)), 1.0))
        direction /= math.sqrt(direction[:-1] @ direction[:-1] + (weight * direction[-1]) ** 2)
        if direction[-1] <= 0:
            return load
        plane = direction * np.append(np.ones(len(y)), weight ** 2)
        length = scale * min(share * total, share * end / max(direction[-1], 1e-300))
        trial, trial_load = y + length * direction[:-1], load + length * direction[-1]
        for iteration in range(15):
            gradient, new_hessian, new_rate = equations(trial, trial_load)
            matrix[:-1, :-1], matrix[:-1, -1], matrix[-1] = new_hessian, new_rate, plane
            step = np.linalg.solve(matrix, np.append(-gradient, 0.0))
            trial, trial_load = trial + step[:-1], trial_load + step[-1]
            if np.linalg.norm(step[:-1]) <= 1e-9 * total:
                break
        moved = np.linalg.norm(trial - y - length * direction[:-1])
        gradient, new_hessian, new_rate = equations(trial, trial_load)
        steps += 1
        if iteration == 14 or moved > 0.2 * length or not positive_definite(new_hessian):
            if scale > 1e-4:
                scale *= 0.25
                continue
            return max(load, trial_load)
        tangent = direction
        y, load, hessian, rate = trial, trial_load, new_hessian, new_rate
        scale = min(1.0, 1.5 * scale)
    return None if load >= end else load


def plate_axial_stress(panel):
    '''sigma_x of the plate from equal strain (sigma_p - nu sigma_y = sigma_s) and the force sigma_x A = sigma_p A_p + sigma_s A_s.'''
    if panel.stiffener_boundary == 'Sniped':
        return panel.axial_stress
    plate = panel.stiffener_spacing * panel.plate_thickness
    stiffener = panel.stiffener_height * panel.web_thickness
    if panel.stiffener_type != 'Flatbar':
        stiffener += panel.flange_width * panel.flange_thickness
    return np.linalg.solve([[1, -1], [plate, stiffener]],
                           [panel.poisson_ratio * panel.transverse_stress_1, panel.axial_stress * (plate + stiffener)])[0]


def plate_yield_load(energy, panel, start):
    '''Load factor at first membrane yield of the plate (von Mises, no bending) under uniform stresses, near ``start``.

    Stresses at 60 points per half-wave of the shortest wave, edges included; the path is followed at growing load.
    The plate of a continuous stiffened panel has the axial strain of the stiffeners (:func:`plate_axial_stress`).
    '''
    length, width = energy.size
    px, qy, sine = energy.waves
    x = np.linspace(0, length, 60 * int(energy.m.max()) + 1)
    y = np.linspace(0, width, 60 * int(energy.n.max()) + 1)
    cx, sx, cy, sy = np.cos(np.outer(x, px)), np.sin(np.outer(x, px)), np.cos(np.outer(y, qy)), np.sin(np.outer(y, qy))
    # Airy function a cos(p x) f(q y): f is the cosine, or the sine for products with a cylindrical shape of the S3 panel.
    fy, dy = np.where(sine, sy, cy), np.where(sine, -cy, sy)
    axial = plate_axial_stress(panel) if hasattr(panel, 'stiffener_spacing') else panel.axial_stress_1

    def equilibrium(q, load):
        for _ in range(40):
            gradient, hessian, _ = energy.derivatives(q, load)
            step = np.linalg.solve(hessian, -gradient)
            q = q + step
            if np.abs(step).max() <= 1e-11 * np.abs(q).max():
                assert positive_definite(energy.derivatives(q, load)[1])
                return q
        raise AssertionError('no equilibrium')

    def ratio(q, load):
        a = energy.harmonics(q + energy.q0) * energy.airy  # tension positive
        stress_x = -(cx * (a * qy ** 2)) @ fy.T - load * axial
        stress_y = -(cx * (a * px ** 2)) @ fy.T - load * panel.transverse_stress_1
        shear = -(sx * (a * px * qy)) @ dy.T
        # the load works on -N_xy w,x w,y, as compression does on -N_x (w,x)^2 / 2
        total = shear - load * panel.shear_stress
        return np.sqrt(stress_x ** 2 - stress_x * stress_y + stress_y ** 2 + 3 * total ** 2).max() / panel.yield_stress_plate

    q = np.zeros(len(energy.linear))
    for load in np.linspace(0, start, 81)[1:]:
        q = equilibrium(q, load)
    loads = [start, 1.002 * start]
    ratios = [ratio(equilibrium(q, load), load) for load in loads]
    for _ in range(20):
        load = loads[-1] + (1 - ratios[-1]) * (loads[-1] - loads[-2]) / (ratios[-1] - ratios[-2])
        q = equilibrium(q, load)
        loads.append(load), ratios.append(ratio(q, load))
        if abs(ratios[-1] - 1) < 1e-9:
            return load
    raise AssertionError('no yield load')


def yield_load_through_changes_of_form(energy, panel, end, steps=250, points=None):
    '''
    Load factor at first membrane yield (von Mises) of a plate without stiffeners that keeps to a stable state while the load grows,
    or None when it has not yielded at ``end``.

    No path is followed: at every load the energy is minimised from the state at the load before, with steps that always lower it.
    Where that state is lost the plate slides down to another one, as a plate under a dead load does.

    Stresses at 60 points per half-wave of the shortest wave, or at the given parts of length and width.
    '''
    length, width = energy.size
    px, qy, _ = energy.waves
    if points is None:
        points = [np.linspace(0, 1, 60 * int(waves.max()) + 1) for waves in (energy.m, energy.n)]
    x, y = length * np.asarray(points[0]), width * np.asarray(points[1])
    cx, sx, cy, sy = np.cos(np.outer(x, px)), np.sin(np.outer(x, px)), np.cos(np.outer(y, qy)), np.sin(np.outer(y, qy))
    axial = panel.axial_stress_1 + (panel.axial_stress_2 - panel.axial_stress_1) * y[None, :] / width
    transverse = panel.transverse_stress_1 + (panel.transverse_stress_2 - panel.transverse_stress_1) * x[:, None] / length
    size = 1 / np.sqrt(energy.linear)
    noise = np.random.default_rng(1).normal(size=len(size)) * 1e-7

    def ratio(q, load):
        a = energy.harmonics(q + energy.q0) * energy.airy  # tension positive
        stress_x = -(cx * (a * qy ** 2)) @ cy.T - load * axial
        stress_y = -(cx * (a * px ** 2)) @ cy.T - load * transverse
        total = -(sx * (a * px * qy)) @ sy.T - load * panel.shear_stress
        return np.sqrt(stress_x ** 2 - stress_x * stress_y + stress_y ** 2 + 3 * total ** 2).max() / panel.yield_stress_plate

    def settle(q, load):
        z = q / size
        z = z + noise * np.linalg.norm(z + energy.q0 / size)    # not on top of a saddle
        value = energy.energy(z * size, load)
        for _ in range(2000):
            gradient, hessian, _ = energy.derivatives(z * size, load)
            gradient, hessian = gradient * size, hessian * size[:, None] * size
            values, vectors = np.linalg.eigh(hessian)
            step = -vectors @ ((vectors.T @ gradient) / np.maximum(np.abs(values), 1e-3))
            step *= min(1.0, 0.05 * np.linalg.norm(z + energy.q0 / size) / np.linalg.norm(step))
            if values[0] > 0 and np.linalg.norm(step) <= 1e-9 * np.linalg.norm(z + energy.q0 / size):
                return z * size
            while True:
                lower = energy.energy((z + step) * size, load)
                w = z * size + energy.q0                    # round-off is that of the terms, which cancel in a flat plate
                if lower <= value + 1e-13 * (z @ z + load * np.abs(w) @ np.abs(energy.load) @ np.abs(w) + abs(value)):
                    break
                step = step / 2
                assert np.linalg.norm(step) > 1e-14 * np.linalg.norm(z + energy.q0 / size), 'no lower energy'
            z, value = z + step, lower
        raise AssertionError('no stable state')

    q, load, before = np.zeros(len(size)), 0.0, 0.0
    for after in np.linspace(0, end, steps + 1)[1:]:
        state = settle(q, after)
        if ratio(state, after) >= 1:
            before = load
            break
        q, load = state, after
    else:
        return None
    # The state before stays the start, so that the same change of form is found again if it is in this step.
    for _ in range(12):
        middle = 0.5 * (before + after)
        state = settle(q, middle)
        if ratio(state, middle) >= 1:
            after = middle
        else:
            q, before = state, middle
    return after

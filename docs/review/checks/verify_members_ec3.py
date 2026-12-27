"""Independent verification of anybuckling.members (EN 1993-1-1:2005) against a second-order plastic column model.

Run from the repository root after ``pip install -e .``::

    python docs/review/checks/verify_members_ec3.py

The model shares no code with the package. The section is a set of fibres (elastic, perfectly plastic) with residual
stresses, and the member is a pin-ended column with a bow of L/1000 and a linear moment diagram, solved in the deformed
position. For a given axial force it finds the largest end moment the member can carry. These loads are then given to
check_ec3, and the usage factor is printed: 1.00 is full agreement, above 1.00 means that the standard is on the safe
side.

Equations (6.36) to (6.40) give no reduction of the plastic moment for a small axial force, where the exact plastic
moment is a few per cent lower. The first table shows this for the section alone, in two ways: the usage factor at the
exact plastic state (force and moment scaled together), and the moment allowed at a fixed force. Members that fail by reaching the
exact plastic moment are therefore compared with it, and listed separately. The script stops with an error if any other
usage factor is below 0.97, or if the first measure for the section is below 0.92.

Only bending in one plane is modelled. Lateral-torsional buckling resistance is not covered here; its critical moments
are compared with a finite-element eigenvalue in tests/test_members_sections_critical.py.
"""
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from anybuckling.members import MemberSection, check_ec3
from anybuckling.members.ec3 import buckling_curves, reduction_factor

E, FY, NODES = 210e9, 355e6, 60
SECTIONS = {
    'HEB 200': (MemberSection.rolled_i(.2, .2, .009, .015, .018), (.2, .2, .009, .015, .018)),
    'IPE 300': (MemberSection.rolled_i(.3, .15, .0071, .0107, .015), (.3, .15, .0071, .0107, .015)),
    'welded I': (MemberSection.welded_i(.3, .25, .010, .018), (.3, .25, .010, .018, 0.0)),
    'tube': (MemberSection.tube(.2191, .008, 'hot finished'), (.2191, .008)),
    'box': (MemberSection.welded_box(.3, .2, .012, .012), (.3, .2, .012, .012)),
}


def rectangle(y0, y1, z0, z1, ny, nz):
    y, z = (np.arange(ny) + .5) / ny * (y1 - y0) + y0, (np.arange(nz) + .5) / nz * (z1 - z0) + z0
    y, z = (v.ravel() for v in np.meshgrid(y, z))
    return y, z, np.full(y.size, (y1 - y0) * (z1 - z0) / y.size)


def fibres(kind, dims):
    """y, z, area and residual stress (tension positive) of each fibre."""
    if kind == 'tube':                                      # hot finished: no residual stress
        d, t = dims
        angle = (np.arange(360) + .5) * math.pi / 180
        parts = [(r * np.cos(angle), r * np.sin(angle), np.full(360, 2 * math.pi * r * t / 4 / 360), np.zeros(360))
                 for r in d / 2 - t * (np.arange(4) + .5) / 4]
    elif kind == 'box':                                     # welds in the corners: yield stress over 1.5 t each way
        h, b, tw, tf = dims
        parts = []
        for s in (-1, 1):
            for y0, y1, z0, z1, ny, nz in ((-b / 2, b / 2, s * h / 2 - (s > 0) * tf, s * h / 2 + (s < 0) * tf, 100, 4),
                                           (s * b / 2 - (s > 0) * tw, s * b / 2 + (s < 0) * tw, tf - h / 2, h / 2 - tf, 4, 100)):
                y, z, a = rectangle(y0, y1, z0, z1, ny, nz)
                edge = np.minimum(b / 2 - abs(y), 1) + np.minimum(h / 2 - abs(z), 1)
                parts.append((y, z, a, np.where(edge < 2.5 * tf, FY, 0.0)))
    else:
        h, b, tw, tf, r = dims
        hw, parts = h - 2 * tf, []
        level = (.5 if h / b <= 1.2 else .3) * 235e6        # usual level for rolled sections
        for s in (-1, 1):
            y, z, a = rectangle(-b / 2, b / 2, s * h / 2 - (s > 0) * tf, s * h / 2 + (s < 0) * tf, 80, 5)
            parts.append((y, z, a, level * (1 - 4 * abs(y) / b)))
        y, z, a = rectangle(-tw / 2, tw / 2, -hw / 2, hw / 2, 5, 80)
        parts.append((y, z, a, level * (4 * abs(z) / hw - 1)))
        if r:
            y, z, a = rectangle(0, r, 0, r, 12, 12)         # root fillet: outside the circle around (r, r)
            keep = (y - r) ** 2 + (z - r) ** 2 > r ** 2
            y, z, a = y[keep], z[keep], a[keep] * (1 - math.pi / 4) * r ** 2 / a[keep].sum()
            parts += [(p * (tw / 2 + y), s * (hw / 2 - z), a, np.full(y.size, level)) for p in (-1, 1) for s in (-1, 1)]
    y, z, a, res = (np.concatenate(v) for v in zip(*parts))
    return y, z, a, res - (a * res).sum() / a.sum()


def plastic_moment(depth, area, N):
    """Exact plastic moment of the fibres at the axial compression N."""
    order = np.argsort(depth)
    below = np.cumsum(area[order]) - area[order] / 2        # tension above the neutral axis, compression below
    share = np.clip(((area.sum() + N / FY) / 2 - below) / area[order] + .5, 0, 1)
    return FY * ((1 - 2 * share) * area[order]) @ depth[order]


def moment_curvature(depth, area, residual, N, top):
    """Moment for a set of curvatures at the axial compression N, the strain of the axis from bisection."""
    curvature = np.linspace(0, top, 400)
    low, high = np.full(400, -.1), np.full(400, .1)
    for _ in range(60):
        strain = (low + high) / 2
        stress = np.clip(E * (strain[:, None] + curvature[:, None] * depth) + residual, -FY, FY)
        over = stress @ area + N > 0
        low, high = np.where(over, low, strain), np.where(over, strain, high)
    return curvature, stress @ (area * depth)


def largest_moment(depth, area, residual, inertia, N, L, psi):
    """Largest end moment M with diagram M to psi M, compression N, and a bow of L/1000 in the worse direction."""
    curvature, moment = moment_curvature(depth, area, residual, N, 25 * FY / E / depth.max())
    last = int(np.argmax(moment))
    if last == 0:
        return 0.0
    rising = np.maximum.accumulate(moment[:last + 1]) + np.arange(last + 1) * 1e-6
    curvature, capacity = curvature[:last + 1], rising[-1]
    x = np.linspace(0, 1, NODES + 1)
    # Deflection from curvature: Green's function of the simply supported beam with the trapezoidal rule
    green = np.where(x[:, None] < x, x[:, None] * (1 - x), x * (1 - x[:, None])) * L ** 2 / NODES
    bow = L / 1000 * np.sin(math.pi * x)

    def stands(M):
        w = np.zeros(NODES + 1)
        for _ in range(60):                                 # Newton from the straight member
            m = M * (1 - x + psi * x) + N * (w + bow)
            if abs(m).max() >= capacity or not np.isfinite(m).all():
                return False
            k = np.sign(m) * np.interp(abs(m), rising, curvature)
            i = np.clip(np.searchsorted(rising, abs(m)), 1, last)
            slope = (curvature[i] - curvature[i - 1]) / (rising[i] - rising[i - 1])
            step = np.linalg.solve(np.eye(NODES + 1) - green * slope * N, green @ k - w)
            w += step
            if abs(step).max() < 1e-9 * L:
                return w[1:-1].min() > -L / 20 and np.linalg.eigvals(green * slope * N).real.max() < 1
        return False

    if not stands(0.0):
        return 0.0
    low, high = 0.0, capacity
    for _ in range(14):
        middle = (low + high) / 2
        low, high = (middle, high) if stands(middle) else (low, middle)
    return low


def case(args):
    name, axis, slenderness, share, psi = args
    section, dims = SECTIONS[name]
    y, z, area, residual = fibres(name, dims)
    depth, inertia = (z, section.Iy) if axis == 'y' else (y, section.Iz)
    L = slenderness * math.pi * math.sqrt(E * inertia / (section.A * FY))
    options = dict(fy=FY, length=L, buckling_length_y=L, buckling_length_z=L, buckling_length_t=L, torsionally_restrained=True)
    if axis == 'y':                                         # held sideways, as the model only bends in its own plane
        options['buckling_length_z'] = L / 2
    curve = buckling_curves(section, s460=False, thick_box_welds=True)['yz'.index(axis)]
    N = share * reduction_factor(slenderness, curve) * section.A * FY           # only to choose the load level
    M = largest_moment(depth, area, residual, inertia, N, L, psi)
    r = check_ec3(section, N=-N, **{f'M{axis}': (M, psi * M)}, **options)
    if r.status == 'refused':
        return args, M, None, '; '.join(r.refusals)
    wanted = {'y': ('flexural buckling y', 'beam-column (6.61)', 'cross-section'),
              'z': ('flexural buckling z', 'beam-column (6.62)', 'cross-section')}[axis]
    # The section rule is met by the model when it reaches the exact plastic moment
    plastic = M > 0.985 * plastic_moment(depth, area, N)
    return args, M, max(r.checks.get(k, 0.0) for k in wanted), 'plastic' if plastic else 'buckling'


def section_rule(name, axis):
    """Lowest usage factor at the exact plastic state, and largest excess of moment at a fixed force, over all forces."""
    section, dims = SECTIONS[name]
    y, z, area, _ = fibres(name, dims)
    found, excess = [], []
    W = section.Wpl_y if axis == 'y' else section.Wpl_z
    for n in np.linspace(0, .98, 99):
        N = n * section.A * FY
        M = plastic_moment(z if axis == 'y' else y, area, N)
        r = check_ec3(section, fy=FY, length=4.0, buckling_length_y=4.0, buckling_length_z=4.0, buckling_length_t=4.0,
                      N=N, **{f'M{axis}': (M, M)})          # in tension, so that the section class does not matter
        found.append((r.checks['cross-section'], n))
        low, high = 0.0, 1.2 * W * FY                       # moment at which the check gives 1.0
        for _ in range(30):
            m = (low + high) / 2
            r = check_ec3(section, fy=FY, length=4.0, buckling_length_y=4.0, buckling_length_z=4.0, buckling_length_t=4.0,
                          N=N, torsionally_restrained=True, **{f'M{axis}': (m, m)})
            low, high = (m, high) if r.checks['cross-section'] <= 1 else (low, m)
        if M > 0.05 * W * FY:
            excess.append((low / M - 1, n))
    return min(found) + max(excess)


def main():
    cases = [(name, axis, slenderness, share, psi) for name in SECTIONS for axis in ('y' if name == 'tube' else 'yz')
             for slenderness in (.4, .8, 1.2, 1.8) for share in (.15, .5, .85) for psi in (1.0, 0.0, -1.0)]
    start, failed = time.perf_counter(), []
    print('Cross-section rule against the exact plastic state, worst over the axial force:')
    for name in SECTIONS:
        for axis in 'y' if name == 'tube' else 'yz':
            low, n, excess, at = section_rule(name, axis)
            print(f'{name:9s} {axis}  usage factor {low:.3f} at N/Npl = {n:.2f};  moment at fixed N {excess:+.1%} at N/Npl = {at:.2f}')
            if low < 0.92:
                failed.append(f'{name} {axis} section rule {low:.3f}')
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(case, cases, chunksize=6))
    print(f'{len(cases)} cases. Usage factor of check_ec3 at the loads where the column model fails:')
    print('section   axis   cases   lowest    mean  highest  | failing at the plastic moment: cases   lowest')
    for name in SECTIONS:
        for axis in 'yz':
            rows = [r for r in results if r[0][:2] == (name, axis)]
            refused = {r[3] for r in rows if r[2] is None}
            if refused:
                print(f'{name:9s} {axis:4s} refused: {"; ".join(sorted(refused))}')
                if not all('class 4' in reason for reason in refused):
                    failed.append(f'{name} {axis} refused')
            rows = [r for r in rows if r[2] is not None]
            if not rows:
                continue
            values = [r[2] for r in rows if r[3] == 'buckling']
            plastic = [r[2] for r in rows if r[3] == 'plastic']
            print(f'{name:9s} {axis:4s} {len(values):7d} {min(values):8.3f} {np.mean(values):7.3f} {max(values):8.3f}  | '
                  f'{len(plastic):36d} {min(plastic, default=math.nan):8.3f}')
            failed += [f'{r[0]}: {r[2]} {r[3]}' for r in rows if r[2] < 0.97 and r[3] == 'buckling']
    if failed:
        raise SystemExit('FAIL:\n' + '\n'.join(failed))
    print(f'PASS: no member that fails by buckling has a usage factor below 0.97; {time.perf_counter() - start:.0f} s')


if __name__ == '__main__':
    main()

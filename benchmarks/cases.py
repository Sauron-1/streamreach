"""Generated benchmark inputs with analytic streamline endpoints.

Only NumPy is needed. The frame loader in prepare_fefi.py is independent.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass
class Case:
    name: str
    field: tuple
    labels: np.ndarray
    exact: object
    # The "interior" subset removes known geometric ambiguities. Metrics for
    # all seeds, including the ambiguous ones, are reported alongside it.
    max_length: float


def _pair(back, forward):
    return (np.uint16(back) << 8) | np.uint16(forward)


def _box(n, shell):
    if n <= 2 * shell + 4 or shell < 1:
        raise ValueError("case requires an interior and a positive shell thickness")
    return np.arange(n, dtype=np.float32) - (n - 1) / 2


def tilted(n=192, shell=6):
    """Oblique, uniform flow, with a different terminal ID on each face."""
    _box(n, shell)
    velocity = (1.0, -0.534, 0.211)
    shape = (n,) * 3
    field = tuple(np.full(shape, b, np.float32) for b in velocity)
    labels = np.zeros(shape, np.uint8)
    for d in range(3):
        view = labels.swapaxes(0, d)
        view[:shell] = 2 * d + 1
        view[-shell:] = 2 * d + 2

    def exact(ijk):
        interior = np.ones(ijk[0].size, bool)
        pair = []
        for sign in (-1, 1):
            vel = sign * np.array(velocity, np.float64)
            faces = np.where(vel < 0, shell - 0.5, n - shell - 0.5)
            times = np.array([(a - i) / v for a, i, v in zip(faces, ijk, vel)])
            first = np.argmin(times, axis=0)
            pair.append((1 + 2 * first + (vel[first] > 0)).astype(np.uint8))
            times.sort(axis=0)
            interior &= times[1] - times[0] > 1
        return _pair(*pair), interior

    return Case("tilted", field, labels, exact, 2 * n)


def saddle(n=193, shell=6):
    """A divergence-free magnetic saddle with a uniform axial guide field.

    Broadcasting the three 1D profiles limits input storage even at a
    billion samples. The solver still packs and solves the entire volume.
    """
    a = _box(n, shell)
    radius = n / 2 - shell
    guide = radius / 2
    shape = (n,) * 3
    field = (
        np.broadcast_to(a[:, None, None], shape),
        np.broadcast_to(-a[None, :, None], shape),
        np.broadcast_to(np.float32(guide), shape),
    )
    labels = np.zeros(shape, np.uint8)
    for d in range(3):
        planes = labels.swapaxes(0, d)
        planes[:shell] = 2 * d + 1
        planes[-shell:] = 2 * d + 2

    def exact(ijk):
        # x(t) = x0 exp(t), y(t) = y0 exp(-t), z(t) = z0 + guide t.
        # Only x grows in forward time and only y grows in reverse time.
        x, y, z = (i - (n - 1) / 2 for i in ijk)
        with np.errstate(divide="ignore"):
            forward = z + guide * np.log(radius / np.abs(x))
            backward = z - guide * np.log(radius / np.abs(y))
        high = np.where(forward >= radius, 6, 1 + (x > 0))
        low = np.where(backward <= -radius, 5, 3 + (y > 0))
        # Require a two-cell margin between the side and cap crossings.
        interior = (np.abs(forward - radius) > 2) & (np.abs(backward + radius) > 2)
        return _pair(low, high), interior

    return Case("saddle", field, labels, exact, 3 * n)


def dipole(n=193, shell=6):
    """Axial magnetic dipole. Its lines obey r = L sin(theta)^2."""
    a = _box(n, shell)
    outer = n / 2 - shell
    inner = outer / 4
    c = (n - 1) / 2
    shape = (n,) * 3
    field = tuple(np.empty(shape, np.float32) for _ in range(3))
    labels = np.zeros(shape, np.uint8)
    y, z = a[:, None], a[None, :]
    for i, x in enumerate(a):
        r2 = x * x + y * y + z * z
        labels[i][r2 >= outer * outer] = 2
        labels[i][r2 <= inner * inner] = 1
        inv = np.maximum(r2, 1) ** (-2.5)
        field[0][i] = 3 * x * z * inv
        field[1][i] = 3 * y * z * inv
        field[2][i] = (3 * z * z - r2) * inv

    def exact(ijk):
        x, y, z = [i - c for i in ijk]
        rho2 = x * x + y * y
        r2 = rho2 + z * z
        with np.errstate(divide="ignore"):
            equator = r2**1.5 / rho2
        crossed = equator >= outer
        tag = _pair(1 + (crossed & (z < 0)), 1 + (crossed & (z >= 0)))
        # A continuous sphere and the union of its voxel cells differ by up
        # to half the main diagonal. Allow an additional cell for interpolation.
        return tag, (np.abs(equator - outer) > 2) & (np.sqrt(r2) < outer - 1.5)

    return Case("dipole", field, labels, exact, 4 * n)


def dipole_uniform(n=193, shell=6):
    """Oblique dipole plus a uniform field parallel to the dipole moment.

    A circular line of magnetic nulls separates closed inner field lines
    from exterior field lines. Polar field lines connect the two spheres.
    The continuum flux function gives both endpoints without integration.
    """
    a = _box(n, shell).astype(np.float64)
    outer = n / 2 - shell
    inner = 0.2 * outer
    ring = 0.55 * outer
    moment = np.array([2.0, -3.0, 6.0]) / 7.0
    shape = (n,) * 3
    labels = np.zeros(shape, np.uint8)
    field = tuple(np.empty(shape, np.float32) for _ in range(3))
    y, z = a[:, None], a[None, :]
    for i, x in enumerate(a):
        r2 = x * x + y * y + z * z
        labels[i][r2 <= inner**2] = 1
        labels[i][r2 >= outer**2] = 2
        projection = moment[0] * x + moment[1] * y + moment[2] * z
        # The origin is inside the absorbing sphere.
        r2 = np.maximum(r2, 1.0)
        dip = (ring**2 / r2) ** 1.5
        radial = 3 * projection * dip / r2
        for d, position in enumerate((x, y, z)):
            field[d][i] = (1 - dip) * moment[d] + radial * position

    def exact(ijk):
        x, y, z = (a[i] for i in ijk)
        r2 = x * x + y * y + z * z
        axial = moment[0] * x + moment[1] * y + moment[2] * z
        rho2 = np.maximum(0.0, r2 - axial * axial)
        dip = (ring**2 / r2) ** 1.5
        flux = (rho2 / ring**2) * (dip + 0.5)
        # The equatorial minimum is 3/2. Below it, the field line stays
        # in one hemisphere and the sign of the radial field is fixed.
        linked = flux < 1.5
        same = 1 + (r2 > ring**2)
        back = np.where(linked, 1 + (axial < 0), same)
        forward = np.where(linked, 1 + (axial >= 0), same)
        # On a separatrix a path ends at a magnetic null in one direction.
        # Allow for rounding in the double-precision flux evaluation.
        separatrix = np.abs(flux - 1.5) <= 32 * np.finfo(float).eps
        toward = (r2 < ring**2) == (axial > 0)
        at_null = np.abs(axial) <= 16 * np.finfo(float).eps * ring
        forward[separatrix & (toward | at_null)] = 0
        back[separatrix & (~toward | at_null)] = 0
        # A two-cell margin in flux, using |grad flux| = rho |B| / ring^2.
        # Add a quadratic margin at the null ring where the gradient vanishes.
        b2 = (1 - dip) ** 2 + (6 + 3 * dip) * dip * axial**2 / r2
        gap = (2 * np.sqrt(rho2 * b2) + 6) / ring**2
        interior = (np.abs(flux - 1.5) > gap) & (r2 > (inner + 2) ** 2) & (r2 < (outer - 2) ** 2)
        return _pair(back, forward), interior

    return Case("dipole_uniform", field, labels, exact, 4 * n)


@lru_cache(maxsize=2048)
def _wall_arcs(n, radius, r2):
    """Angular intervals on a circle that are in the voxelized side wall.

    Only circles within a half diagonal of the cylinder can enter such a
    voxel. Enumerate changes of nearest x or y sample analytically on each
    of the few distinct affected radii, then inspect each open interval.
    """
    r = np.sqrt(r2)
    c = (n - 1) / 2
    planes = np.arange(n - 1) + 0.5 - c
    theta = np.arccos(planes[np.abs(planes) < r] / r)
    theta = np.concatenate((theta, -theta))
    limits = np.concatenate((theta, theta + np.pi / 2)) % (2 * np.pi)
    edges = np.sort(np.append(limits, [0.0, 2 * np.pi]))
    middle = 0.5 * (edges[1:] + edges[:-1])
    x = np.floor(c + r * np.cos(middle) + 0.5) - c
    y = np.floor(c + r * np.sin(middle) + 0.5) - c
    # Simultaneously crossed x and y planes form a single corner event.
    # The width tolerance covers trig and subtraction rounding in double.
    inside = (x * x + y * y >= radius * radius) & (np.diff(edges) > 1e-12)
    return edges[:-1][inside], edges[1:][inside]


def _wall_hits(n, radius, r2, theta, forward, length):
    hit = np.zeros(len(r2), bool)
    band = np.flatnonzero(r2 >= (radius - np.sqrt(0.5)) ** 2)
    # Process equal radii together without constructing a full coordinate grid.
    ids = band[np.argsort(r2[band])]
    starts = np.flatnonzero(np.diff(r2[ids])) + 1
    for group in np.split(ids, starts) if ids.size else ():
        enter, leave = _wall_arcs(n, radius, r2[group[0]])
        if not enter.size:
            continue
        angle = theta[group] % (2 * np.pi)
        if forward:
            j = np.searchsorted(enter, angle) % len(enter)
            travel = (enter[j] - angle) % (2 * np.pi)
        else:
            j = np.searchsorted(leave, angle, side="right") - 1
            travel = (angle - leave[j]) % (2 * np.pi)
        hit[group] = travel < length[group]
    return hit


def helix(n=192, shell=6, turns=2.0, sectors=4, edge_turns=None):
    """Helices with a segmented terminal on each end cap.

    Giving edge_turns varies the pitch with radius. The angular velocity
    is constant along any one streamline of the continuous field.
    """
    a = _box(n, shell)
    if edge_turns is None:
        edge_turns = turns
    if not 1 <= sectors <= 127 or not turns > 0 or not edge_turns > 0:
        raise ValueError("use 1..127 sectors and a positive number of turns")
    shape = (n,) * 3
    c = (n - 1) / 2
    radius = n / 2 - shell
    ix, iy = np.meshgrid(a.astype(float), a.astype(float), indexing="ij")

    def frequency(r2):
        return 2 * math.pi * (turns + (edge_turns - turns) * (r2 / radius**2)) / (n - 2 * shell)

    field = tuple(np.empty(shape, np.float32) for _ in range(3))
    if edge_turns == turns:
        omega = 2 * math.pi * turns / (n - 2 * shell)
        field[0][:] = -omega * a[None, :, None]
        field[1][:] = omega * a[:, None, None]
    else:
        omega = frequency(ix * ix + iy * iy)
        field[0][:] = (-omega * iy)[..., None]
        field[1][:] = (omega * ix)[..., None]
    field[2].fill(1.0)
    caps = ((np.arctan2(iy, ix) / (2 * np.pi) % 1) * sectors).astype(np.uint8) + 1
    labels = np.zeros(shape, np.uint8)
    labels[:, :, :shell] = caps[:, :, None]
    labels[:, :, -shell:] = caps[:, :, None] + sectors
    side = 2 * sectors + 1
    labels[ix * ix + iy * iy >= radius * radius, :] = side

    def exact(ijk):
        x, y, z = [i - c for i in ijk]
        r2 = x * x + y * y
        r = np.sqrt(r2)
        interior = (r < radius - 1.5) & (r > 1.0)
        theta = np.arctan2(y, x)
        pair = []
        for sign in (-1, 1):
            rotation = frequency(r2) * (sign * radius - z)
            angle = theta + rotation
            rx, ry = r * np.cos(angle), r * np.sin(angle)
            i = np.floor(c + rx + 0.5).astype(np.intp)
            j = np.floor(c + ry + 0.5).astype(np.intp)
            endpoint = labels[i, j, 0 if sign < 0 else -1]
            wall = _wall_hits(n, radius, r2, theta, sign > 0, np.abs(rotation))
            endpoint[wall] = side
            pair.append(endpoint)
            # Exclude the thin band next to sector boundaries and the
            # outer cylindrical wall, where stair-stepping of voxels matters.
            delta = (angle * sectors / (2 * np.pi) + 0.5) % 1 - 0.5
            interior &= r * np.abs(delta * (2 * np.pi / sectors)) > 1.5
        return _pair(*pair), interior

    length = (n - 2 * shell) * math.hypot(1.0, math.pi * max(turns, edge_turns))
    return Case("helix", field, labels, exact, math.ceil(1.1 * length))


def vortex(n=513, shell=6):
    """Periodic 2D flow with a stationary center and no interior terminals."""
    a = _box(n, shell)
    x, y = np.meshgrid(a, a, indexing="ij")
    radius = n / 2 - shell
    labels = np.uint8((x * x + y * y) >= radius**2)
    field = (-y, x)

    def exact(ij):
        dx, dy = (a[k].astype(float) for k in ij)
        r2 = dx * dx + dy * dy
        # The budget exceeds one full orbit. A wall intersection is thus
        # accessible in both directions. Interior periodic paths stay unknown.
        hit = _wall_hits(n, radius, r2, np.arctan2(dy, dx), True, np.full(len(dx), 2 * np.pi))
        return _pair(hit, hit), r2 < (radius - 1.5) ** 2

    return Case("vortex", field, labels, exact, 4 * n)


def stripe(n=257, shell=6):
    """A one-node-wide end-cap stripe deliberately off a coarse lattice."""
    _box(n, shell)
    shape = (n, n)
    field = (np.ones(shape, np.float32), np.zeros(shape, np.float32))
    labels = np.zeros(shape, np.uint8)
    labels[:shell] = 1
    labels[-shell:] = 2
    labels[-shell:, n // 2 | 1] = 3

    def exact(ij):
        pair = _pair(1, labels[-1, ij[1]])
        return pair, np.ones(pair.size, bool)

    return Case("stripe", field, labels, exact, n)


def cells(n=140, shell=6, width=16):
    """A slab of Taylor-Green vortices beside a slab of through flow.

    All z planes are invariant. In the first slab the nonzero streamfunction
    sin(x) sin(y) prevents a path from crossing a vortex-cell boundary. In the
    second slab a constant field connects the two x faces.
    """
    _box(n, shell)
    if width < 4 or (n - 2 * shell) % width:
        raise ValueError("the free side length must be a multiple of width >= 4")
    phase = (np.arange(n, dtype=np.float64) - shell + 0.5) * (np.pi / width)
    a = np.sin(phase)
    b = np.cos(phase)
    shape = (n,) * 3
    cut = n // 2
    u, v, w = (np.zeros(shape, np.float32) for _ in range(3))
    u[:, :, :cut] = (a[:, None] * b[None, :])[:, :, None]
    v[:, :, :cut] = -(b[:, None] * a[None, :])[:, :, None]
    u[:, :, cut:] = 1.0
    labels = np.zeros(shape, np.uint8)
    for d in range(3):
        planes = labels.swapaxes(0, d)
        planes[:shell] = 2 * d + 1
        planes[-shell:] = 2 * d + 2

    def exact(ijk):
        i, j, k = ijk
        expected = np.where(k < cut, 0, _pair(1, 2)).astype(np.uint16)
        # Most sensitive to orbit drift next to a separatrix and to
        # subsampling near the tangential discontinuity at the slab interface.
        interior = ((k >= cut) | (np.abs(a[i] * a[j]) > 0.1)) & (np.abs(k - cut + 0.5) > 2)
        return expected, interior

    return Case("cells", (u, v, w), labels, exact, 4096)


GENERATORS = {
    f.__name__: f for f in (tilted, saddle, dipole, dipole_uniform, helix, vortex, stripe, cells)
}

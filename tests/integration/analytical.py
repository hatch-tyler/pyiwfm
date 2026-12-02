"""Analytical solutions used as references by the benchmark tests.

Kept free of SciPy so the benchmarks run in a lean test environment.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

_EULER_GAMMA = 0.5772156649015329


def exp1(u: float) -> float:
    """Exponential integral E1(u) for u > 0 (the Theis well function W(u)).

    Power series for u <= 1, Lentz continued fraction above (Numerical
    Recipes ``expint``); both converge to machine precision.
    """
    if u <= 0.0:
        raise ValueError("E1 is defined for u > 0")
    if u <= 1.0:
        total = -_EULER_GAMMA - math.log(u)
        term = 1.0
        k = 1
        while True:
            term *= -u / k
            add = -term / k
            total += add
            if abs(add) < 1e-16 * abs(total):
                return total
            k += 1
    # Continued fraction, modified Lentz
    tiny = 1e-300
    b = u + 1.0
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 200):
        a = -float(i * i)
        b += 2.0
        d = 1.0 / (a * d + b)
        c = b + a / c
        delta = c * d
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return h * math.exp(-u)


def theis_drawdown(
    q: float, transmissivity: float, storativity: float, r: ArrayLike, t: float
) -> NDArray[np.float64]:
    """Theis (1935) drawdown at radius *r* and time *t* for pumping rate *q*.

    ``s = q / (4 pi T) * W(u)``,  ``u = r^2 S / (4 T t)``. Units must be
    consistent (e.g. ft, ft^2/day, cu.ft/day, days).
    """
    radii = np.atleast_1d(np.asarray(r, dtype=float))
    u = radii**2 * storativity / (4.0 * transmissivity * t)
    w = np.array([exp1(float(x)) for x in u])
    return q / (4.0 * math.pi * transmissivity) * w


def erfcx(z: float) -> float:
    """Scaled complementary error function ``exp(z^2) erfc(z)`` for z >= 0."""
    if z < 0.0:
        raise ValueError("erfcx is implemented for z >= 0")
    if z < 20.0:
        return math.exp(z * z) * math.erfc(z)
    # Asymptotic series; at z >= 20 the next term is below 1e-16
    z2 = 1.0 / (2.0 * z * z)
    total, term = 1.0, 1.0
    for k in range(1, 8):
        term *= -(2 * k - 1) * z2
        total += term
    return total / (z * math.sqrt(math.pi))


def hunt_depletion(
    transmissivity: float,
    storativity: float,
    streambed_conductance: float,
    distance: float,
    t: float,
) -> float:
    """Hunt (1999) stream depletion as a fraction of the pumping rate.

    Well at *distance* from a straight, infinitely long stream that partly
    penetrates an aquifer extending on both sides, connected through a
    streambed of conductance *streambed_conductance* (``lambda = K' w / b'``,
    per unit length)::

        dQ/Q = erfc(y) - exp(x^2 + 2 x y) erfc(x + y)
        x = sqrt(lambda^2 t / (4 S T)),  y = sqrt(S d^2 / (4 T t))

    As lambda grows this tends to Glover & Balmer (1954), ``erfc(y)``.
    """
    x = math.sqrt(streambed_conductance**2 * t / (4.0 * storativity * transmissivity))
    y = math.sqrt(storativity * distance**2 / (4.0 * transmissivity * t))
    # exp(x^2 + 2xy) erfc(x + y) = exp(-y^2) erfcx(x + y), free of overflow
    return math.erfc(y) - math.exp(-y * y) * erfcx(x + y)


def ogata_banks(x: ArrayLike, t: float, velocity: float, dispersion: float) -> NDArray[np.float64]:
    """Ogata & Banks (1961): C/C0 in 1-D flow with C = C0 held at x = 0.

    ``C/C0 = 1/2 [erfc((x - vt) / (2 sqrt(Dt))) + exp(vx/D) erfc((x + vt) / (2 sqrt(Dt)))]``

    The second term is written as ``exp(-a^2) erfcx(b)`` (``a`` and ``b``
    the two erfc arguments), which cannot overflow.
    """
    out = []
    root = 2.0 * math.sqrt(dispersion * t)
    for xi in np.atleast_1d(np.asarray(x, dtype=float)):
        a = (xi - velocity * t) / root
        b = (xi + velocity * t) / root
        # exp(vx/D) erfc(b) = exp(b^2 - a^2) erfc(b) since b^2 - a^2 = vx/D
        out.append(0.5 * (math.erfc(a) + math.exp(-a * a) * erfcx(b)))
    return np.array(out)


def injection_1d(x: ArrayLike, t: float, velocity: float, dispersion: float) -> NDArray[np.float64]:
    """C/C0 downstream (x > 0) of a continuous mass injection at x = 0 in
    an infinite 1-D domain; C0 = mass rate / water flux.

    ``C/C0 = 1/2 [erfc((x - vt) / (2 sqrt(Dt))) - exp(vx/D) erfc((x + vt) / (2 sqrt(Dt)))]``

    Ogata–Banks with the sign of the second term flipped: the two differ
    only within a few dispersivities of the source.
    """
    out = []
    root = 2.0 * math.sqrt(dispersion * t)
    for xi in np.atleast_1d(np.asarray(x, dtype=float)):
        a = (xi - velocity * t) / root
        b = (xi + velocity * t) / root
        out.append(0.5 * (math.erfc(a) - math.exp(-a * a) * erfcx(b)))
    return np.array(out)


def hantush_well_function(u: float, beta: float, n: int = 20_001) -> float:
    """Hantush–Jacob leaky well function W(u, beta), beta = r / B.

    ``W(u, beta) = integral_u^inf exp(-y - beta^2 / (4 y)) / y dy``, evaluated
    with composite Simpson in ``t = ln y`` (smooth, decays double
    exponentially). ``W(u, 0) = E1(u)``; ``W(0, beta) = 2 K0(beta)``.
    """
    if u <= 0.0:
        raise ValueError("W(u, beta) is defined for u > 0")
    if beta == 0.0:
        return exp1(u)
    t0 = math.log(u)
    t1 = max(t0, 0.0) + math.log(60.0)  # exp(-y) < 1e-26 beyond y = 60 u or 60
    if n % 2 == 0:
        n += 1
    t = np.linspace(t0, t1, n)
    y = np.exp(t)
    f = np.exp(-y - beta * beta / (4.0 * y))
    h = (t1 - t0) / (n - 1)
    return float(h / 3.0 * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum()))


def hantush_drawdown(
    q: float,
    transmissivity: float,
    storativity: float,
    leakage_factor: float,
    r: ArrayLike,
    t: float,
) -> NDArray[np.float64]:
    """Hantush & Jacob (1955) drawdown in a leaky confined aquifer.

    ``s = q / (4 pi T) * W(u, r / B)``, ``u = r^2 S / (4 T t)``, with leakage
    factor ``B = sqrt(T b' / K')`` for an aquitard of thickness ``b'`` and
    vertical conductivity ``K'`` (no aquitard storage) over a source bed
    whose head does not change.
    """
    radii = np.atleast_1d(np.asarray(r, dtype=float))
    u = radii**2 * storativity / (4.0 * transmissivity * t)
    w = np.array(
        [
            hantush_well_function(float(x), float(rr) / leakage_factor)
            for x, rr in zip(u, radii, strict=True)
        ]
    )
    return q / (4.0 * math.pi * transmissivity) * w


def terzaghi_consolidation(time_factor: ArrayLike, n_terms: int = 200) -> NDArray[np.float64]:
    """Terzaghi (1925) average degree of consolidation ``U(Tv)``.

    For a layer drained at both faces after a step change of the head at
    the faces: ``U = 1 - sum 2/M^2 exp(-M^2 Tv)``, ``M = pi (2m + 1) / 2``,
    with ``Tv = cv t / H^2``, ``cv = K / Ss`` and ``H`` half the thickness.
    Compaction is ``U * Ss * b * dh``.
    """
    tv = np.atleast_1d(np.asarray(time_factor, dtype=float))
    m = math.pi * (2.0 * np.arange(n_terms) + 1.0) / 2.0
    terms = 2.0 / m[None, :] ** 2 * np.exp(-np.outer(tv, m**2))
    u = 1.0 - terms.sum(axis=1)
    # Early times: the series converges slowly; U = 2 sqrt(Tv / pi) is exact
    # to machine precision while Tv < 0.01
    early = tv < 0.01
    u[early] = 2.0 * np.sqrt(tv[early] / math.pi)
    return u

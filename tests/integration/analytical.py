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

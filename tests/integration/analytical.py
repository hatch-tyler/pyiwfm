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


# ---------------------------------------------------------------------------
# K0 and numerical Laplace inversion, for the Laplace-domain solutions below.
# Stehfest's weights reach ~1e6, so the transform must be accurate to ~1e-13:
# polynomial approximations of K0 (A&S 9.8, |error| ~ 1e-7) are not enough.
# ---------------------------------------------------------------------------


def bessel_k0(x: float) -> float:
    """Modified Bessel function K0(x), x > 0, to ~1e-15 relative.

    ``K0(x) = integral_0^inf exp(-x cosh t) dt``; the trapezoid rule
    converges geometrically for this analytic, double-exponentially decaying
    integrand.
    """
    if x <= 0.0:
        raise ValueError("K0 is defined for x > 0")
    if x > 700.0:
        return 0.0
    t_max = math.acosh(max(745.0 / x, 1.0)) + 1.0
    h = 0.05
    t = np.arange(0.0, t_max + h, h)
    f = np.exp(-x * np.cosh(t))
    return float(h * (0.5 * f[0] + f[1:].sum()))


def _stehfest_weights(n: int) -> list[float]:
    half = n // 2
    weights = []
    for i in range(1, n + 1):
        total = 0.0
        for k in range((i + 1) // 2, min(i, half) + 1):
            total += (
                k**half
                * math.factorial(2 * k)
                / (
                    math.factorial(half - k)
                    * math.factorial(k)
                    * math.factorial(k - 1)
                    * math.factorial(i - k)
                    * math.factorial(2 * k - i)
                )
            )
        weights.append((-1) ** (i + half) * total)
    return weights


def stehfest_inverse(transform, t: float, n: int = 16) -> float:  # noqa: ANN001
    """Value at time *t* > 0 of the function whose Laplace transform is
    ``transform(p)`` (Gaver-Stehfest, *n* even). Accurate to ~1e-6 for the
    smooth, monotone responses of diffusion problems."""
    ln2_t = math.log(2.0) / t
    return ln2_t * sum(
        w * transform(i * ln2_t) for i, w in enumerate(_stehfest_weights(n), start=1)
    )


def _two_aquifer_modes(
    p: float, q: float, t1: float, s1: float, t2: float, s2: float, leakance: float, pumped: int
) -> tuple[tuple[float, float], NDArray[np.float64], NDArray[np.float64]]:
    """Laplace-domain modes of the two-aquifer problem at parameter *p*:
    eigenvalues ``lam``, eigenvectors (columns of ``vec``) and coefficients,
    ``s_bar(r) = vec @ (coef * K0(r sqrt(lam)))``.

    The eigen-system of ``A = [[a, b], [c, d]]`` is computed in closed form:
    Stehfest needs the transform to ~1e-15 and LAPACK's ``eig`` loses digits.
    """
    a = (s1 * p + leakance) / t1
    b = -leakance / t1
    c = -leakance / t2
    d = (s2 * p + leakance) / t2
    disc = math.sqrt(0.25 * (a - d) ** 2 + b * c)
    lam_big = 0.5 * (a + d) + disc
    lam_small = (a * d - b * c) / lam_big  # no cancellation
    cols = []
    for lam in (lam_big, lam_small):
        # (b, lam - a) and (lam - d, c) are both eigenvectors; take the
        # better conditioned one
        if abs(lam - a) + abs(b) >= abs(lam - d) + abs(c):
            cols.append((b, lam - a))
        else:
            cols.append((lam - d, c))
    vec = np.array(cols).T
    # Near the well s = sum_k a_k v_k K0(r sqrt(lam_k)) ~ -ln r sum_k a_k v_k:
    # flux 2 pi T_i sum_k a_k v_ik = q / p into the pumped aquifer, 0 into
    # the other
    rhs = np.zeros(2)
    rhs[pumped - 1] = q / (p * 2.0 * math.pi * (t1, t2)[pumped - 1])
    return (lam_big, lam_small), vec, np.linalg.solve(vec, rhs)


def two_aquifer_drawdown(
    q: float,
    t1: float,
    s1: float,
    t2: float,
    s2: float,
    leakance: float,
    r: ArrayLike,
    t: float,
    pumped: int = 2,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Drawdown in two confined aquifers coupled through an aquitard without
    storage, one of them pumped at a constant rate (Hantush 1967; Neuman &
    Witherspoon 1969 with no aquitard storage).

    ``T_i lap(s_i) = S_i ds_i/dt + c (s_i - s_j)`` (+ the well in the pumped
    aquifer), ``c = K' / b'`` the aquitard's leakance. In the Laplace domain
    ``lap(s) = A s`` with ``A`` 2x2; on its eigenvectors the solution is a
    sum of ``K0(r sqrt(lambda))``, fitted to the well flux, and inverted
    with Stehfest. ``pumped`` is 1 or 2. Returns ``(s1, s2)`` at radii *r*.
    """
    radii = np.atleast_1d(np.asarray(r, dtype=float))

    def transform(p: float, radius: float, layer: int) -> float:
        lam, vec, coef = _two_aquifer_modes(p, q, t1, s1, t2, s2, leakance, pumped)
        k0 = np.array([bessel_k0(radius * math.sqrt(lk)) for lk in lam])
        return float((vec @ (coef * k0))[layer])

    out1 = [stehfest_inverse(lambda p, rr=rr: transform(p, rr, 0), t) for rr in radii]
    out2 = [stehfest_inverse(lambda p, rr=rr: transform(p, rr, 1), t) for rr in radii]
    return np.array(out1), np.array(out2)


def two_aquifer_drawdown_volume(
    q: float,
    t1: float,
    s1: float,
    t2: float,
    s2: float,
    leakance: float,
    t: float,
    pumped: int = 2,
) -> tuple[float, float]:
    """Volume of the drawdown cone of each aquifer, ``V_i = integral s_i dA``,
    for :func:`two_aquifer_drawdown`. Water released from storage is
    ``S_i V_i``, so ``S1 V1 + S2 V2 = q t``; with the well in aquifer 2,
    ``S1 V1`` is what has leaked through the aquitard by time *t*
    (``integral K0(r sqrt(lam)) 2 pi r dr = 2 pi / lam``)."""

    def transform(p: float, layer: int) -> float:
        lam, vec, coef = _two_aquifer_modes(p, q, t1, s1, t2, s2, leakance, pumped)
        return float((vec @ (coef * 2.0 * math.pi / np.array(lam)))[layer])

    return (
        stehfest_inverse(lambda p: transform(p, 0), t),
        stehfest_inverse(lambda p: transform(p, 1), t),
    )


def recharge_mound_rise(
    w: float,
    transmissivity: float,
    storativity: float,
    half_x: float,
    half_y: float,
    x: ArrayLike,
    y: ArrayLike,
    t: float,
    n: int = 400,
) -> NDArray[np.float64]:
    """Head rise under uniform recharge *w* (length per time) over the
    rectangle ``|x| < half_x, |y| < half_y`` of a confined aquifer
    (Hantush 1967, the linear form; exact for constant T and S):

    ``dh = w / (4 S) integral_0^t F(x, half_x, tau) F(y, half_y, tau) dtau``,
    ``F(x, a, tau) = erf((a + x) / sqrt(4 nu tau)) + erf((a - x) / sqrt(4 nu tau))``,
    ``nu = T / S``. Gauss-Legendre in ``sqrt(tau)`` (``dtau = 2 u du``).
    """
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    ys = np.atleast_1d(np.asarray(y, dtype=float))
    nu = transmissivity / storativity
    nodes, weights = np.polynomial.legendre.leggauss(n)
    u = 0.5 * math.sqrt(t) * (nodes + 1.0)  # sqrt(tau) in (0, sqrt(t))
    wu = 0.5 * math.sqrt(t) * weights * 2.0 * u  # dtau = 2 u du
    scale = np.sqrt(4.0 * nu) * u
    erf = np.vectorize(math.erf)
    out = []
    for xx, yy in zip(
        np.broadcast_to(xs, np.broadcast(xs, ys).shape),
        np.broadcast_to(ys, np.broadcast(xs, ys).shape),
        strict=True,
    ):
        fx = erf((half_x + xx) / scale) + erf((half_x - xx) / scale)
        fy = erf((half_y + yy) / scale) + erf((half_y - yy) / scale)
        out.append(w / (4.0 * storativity) * float(np.sum(wu * fx * fy)))
    return np.array(out)


def ferris_periodic(
    amplitude: float,
    period: float,
    transmissivity: float,
    storativity: float,
    x: ArrayLike,
    t: ArrayLike,
) -> NDArray[np.float64]:
    """Ferris (1951): head in a semi-infinite confined aquifer whose
    boundary head is ``amplitude * sin(2 pi t / period)``, once periodic:
    ``h = A exp(-a x) sin(2 pi t / period - a x)``, ``a = sqrt(pi S / (period T))``.
    Amplitude damps as ``exp(-a x)``; the lag is ``a x period / (2 pi)``."""
    a = math.sqrt(math.pi * storativity / (period * transmissivity))
    xs = np.asarray(x, dtype=float)
    ts = np.asarray(t, dtype=float)
    return amplitude * np.exp(-a * xs) * np.sin(2.0 * math.pi * ts / period - a * xs)


def ferris_from_rest(
    amplitude: float,
    period: float,
    transmissivity: float,
    storativity: float,
    x: float,
    t: float,
    points_per_period: int = 400,
) -> float:
    """Head at *x* > 0 and time *t* when the boundary head of a
    semi-infinite confined aquifer at rest follows ``A sin(2 pi t / period)``
    from ``t = 0`` (Duhamel): ``h = integral_0^t f'(t - s) erfc(x / sqrt(4 nu s)) ds``,
    ``nu = T / S``. Tends to :func:`ferris_periodic`."""
    if t <= 0.0:
        return 0.0
    omega = 2.0 * math.pi / period
    nu = transmissivity / storativity
    n = max(int(points_per_period * t / period), 200)
    n += n % 2  # Simpson: even number of intervals
    s = np.linspace(0.0, t, n + 1)
    with np.errstate(divide="ignore"):
        arg = np.where(s > 0.0, x / np.sqrt(4.0 * nu * np.where(s > 0.0, s, 1.0)), np.inf)
    erfc = np.array([math.erfc(v) if np.isfinite(v) else 0.0 for v in arg])
    f = amplitude * omega * np.cos(omega * (t - s)) * erfc
    h = t / n
    return float(h / 3.0 * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum()))


def stream_step_rise(
    rise: float,
    transmissivity: float,
    storativity: float,
    conductance: float,
    x: ArrayLike,
    t: float,
) -> NDArray[np.float64]:
    """Hall & Moench (1972): head rise at distance *x* from a stream whose
    stage rises by *rise* at ``t = 0``, in a semi-infinite confined aquifer
    connected to it through a streambed of *conductance* per unit length
    (``K' w / b'``; Carslaw & Jaeger's radiation boundary):

    ``s / H = erfc(u) - exp(h x + h^2 nu t) erfc(u + h sqrt(nu t))``,
    ``u = x / (2 sqrt(nu t))``, ``h = conductance / T``, ``nu = T / S``;
    the second term is ``exp(-u^2) erfcx(u + h sqrt(nu t))``.
    A perfect streambed (``h -> inf``) gives ``erfc(u)``.
    """
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    nu = transmissivity / storativity
    root = math.sqrt(nu * t)
    h = conductance / transmissivity
    out = []
    for xx in xs:
        u = xx / (2.0 * root)
        out.append(rise * (math.erfc(u) - math.exp(-u * u) * erfcx(u + h * root)))
    return np.array(out)


def stream_step_loss(
    rise: float, transmissivity: float, storativity: float, conductance: float, t: float
) -> float:
    """Flow from the stream into the aquifer per unit stream length after
    the stage rise of :func:`stream_step_rise`: ``C (H - s(0, t)) =
    C H erfcx(h sqrt(nu t))`` (one-sided: aquifer on one bank only)."""
    nu = transmissivity / storativity
    h = conductance / transmissivity
    return conductance * rise * erfcx(h * math.sqrt(nu * t))


def thiem_drawdown(
    q: float, transmissivity: float, r: ArrayLike, radius: float
) -> NDArray[np.float64]:
    """Thiem (1906): steady drawdown at *r* from a well pumping *q* from a
    confined aquifer whose head is fixed at radius *radius*,
    ``s = Q / (2 pi T) ln(R / r)``."""
    r = np.asarray(r, dtype=float)
    return q / (2.0 * math.pi * transmissivity) * np.log(radius / r)


def dupuit_head(
    x: ArrayLike,
    h_left: float,
    h_right: float,
    length: float,
    k: float = 1.0,
    recharge: float = 0.0,
) -> NDArray[np.float64]:
    """Dupuit-Forchheimer: steady saturated thickness of an unconfined
    aquifer between heads *h_left* (x = 0) and *h_right* (x = *length*),
    both above an impervious base at 0, with uniform *recharge*,
    ``h^2 = h1^2 - (h1^2 - h2^2) x / L + (w / K) x (L - x)``."""
    x = np.asarray(x, dtype=float)
    h2 = h_left**2 - (h_left**2 - h_right**2) * x / length + recharge / k * x * (length - x)
    return np.sqrt(h2)


def dupuit_discharge(
    x: ArrayLike,
    h_left: float,
    h_right: float,
    length: float,
    k: float,
    recharge: float = 0.0,
) -> NDArray[np.float64]:
    """Flow per unit width in +x of :func:`dupuit_head`,
    ``q = K (h1^2 - h2^2) / (2 L) - w (L / 2 - x)``."""
    x = np.asarray(x, dtype=float)
    return k * (h_left**2 - h_right**2) / (2.0 * length) - recharge * (length / 2.0 - x)


def flood_wave_stage(
    height: float, decay: float, duration: float, t: ArrayLike
) -> NDArray[np.float64]:
    """Cooper & Rorabaugh (1963) flood wave: stage rise
    ``H0 exp(-delta t) (1 - cos(2 pi t / tau))`` for ``0 <= t <= tau``, 0 after."""
    t = np.asarray(t, dtype=float)
    wave = height * np.exp(-decay * t) * (1.0 - np.cos(2.0 * math.pi * t / duration))
    return np.where((t >= 0.0) & (t <= duration), wave, 0.0)


def stream_stage_steps_rise(
    stages: ArrayLike,
    step: float,
    transmissivity: float,
    storativity: float,
    conductance: float,
    x: ArrayLike,
    t: float,
) -> NDArray[np.float64]:
    """Head rise for a stage held at ``stages[k]`` (above the initial head)
    during ``(k step, (k+1) step]``: :func:`stream_step_rise` superposed
    over the stage changes (exact for a stage constant over each step)."""
    jumps = np.diff(np.concatenate([[0.0], np.asarray(stages, dtype=float)]))
    total = np.zeros(np.atleast_1d(np.asarray(x, dtype=float)).shape)
    for k, dh in enumerate(jumps):
        begin = k * step
        if dh != 0.0 and t > begin + 1e-12:
            total += stream_step_rise(dh, transmissivity, storativity, conductance, x, t - begin)
    return total


def stream_stage_steps_loss(
    stages: ArrayLike,
    step: float,
    transmissivity: float,
    storativity: float,
    conductance: float,
    t: float,
) -> float:
    """Stream loss per unit length for :func:`stream_stage_steps_rise`."""
    jumps = np.diff(np.concatenate([[0.0], np.asarray(stages, dtype=float)]))
    total = 0.0
    for k, dh in enumerate(jumps):
        begin = k * step
        if dh != 0.0 and t > begin + 1e-12:
            total += stream_step_loss(dh, transmissivity, storativity, conductance, t - begin)
    return total


def manning_flow(depth: float, width: float, side: float, n: float, slope: float) -> float:
    """IWFM stream v5.0 flow (Manning, no 1.486: n in the model's length
    unit and seconds) of a trapezoidal channel of bottom *width* and inverse
    side gradient *side*, in length^3 per second."""
    area = depth * (width + side * depth)
    wetted = width + 2.0 * depth * math.sqrt(1.0 + side * side)
    return area * (area / wetted) ** (2.0 / 3.0) * math.sqrt(slope) / n


def manning_normal_depth(q: float, width: float, side: float, n: float, slope: float) -> float:
    """Depth at which :func:`manning_flow` carries *q* (bisection)."""
    lo, hi = 0.0, 1.0
    while manning_flow(hi, width, side, n, slope) < q:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if manning_flow(mid, width, side, n, slope) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def delay_interbed_compaction(
    heads: ArrayLike,
    h0: float,
    storage: float,
    thickness: float,
    cv: float,
    step: float,
    t: float,
) -> float:
    """Compaction at time *t* of a doubly drained delay interbed whose
    boundary head is ``heads[k]`` during step ``k`` (``(k step, (k+1)
    step]``), starting at *h0* in equilibrium (Helm 1975, linear case:
    all elastic or all inelastic, one *storage* ``Ss``): Terzaghi's
    ``U(cv t / H^2)`` superposed over the head changes."""
    h = np.concatenate([[h0], np.asarray(heads, dtype=float)])
    half = thickness / 2.0
    total = 0.0
    for k, dh in enumerate(h[:-1] - h[1:]):  # decline during step k
        begin = k * step
        if dh != 0.0 and t > begin + 1e-12:
            u = float(terzaghi_consolidation(cv * (t - begin) / half**2)[0])
            total += storage * thickness * dh * u
    return total


def no_delay_compaction(
    heads: ArrayLike,
    h0: float,
    precompaction_head: float,
    elastic: float,
    inelastic: float,
    thickness: float,
) -> NDArray[np.float64]:
    """Compaction after each head of *heads* of a no-delay interbed (Leake &
    Prudic 1991, IBS1): elastic storage above the preconsolidation head,
    inelastic below it, the preconsolidation head following the lowest
    head reached."""
    precon = min(precompaction_head, h0)
    previous, total, out = h0, 0.0, []
    for h in np.asarray(heads, dtype=float):
        lo, hi = min(h, previous), max(h, previous)
        inel = max(0.0, min(hi, precon) - lo)  # part of the change below precon
        el = (hi - lo) - inel
        sign = 1.0 if h < previous else -1.0  # decline compacts
        total += sign * thickness * (elastic * el + inelastic * inel)
        precon = min(precon, h)
        previous = h
        out.append(total)
    return np.array(out)


def capture_zone_halfwidth(x: float, q_well: float, thickness: float, darcy_flux: float) -> float:
    """Javandel & Tsang (1986): half-width of the capture zone of a well at
    the origin in uniform flow ``darcy_flux`` along +x, at *x* upstream of
    the stagnation point: the dividing streamline ``y = Q theta / (2 pi B q)``,
    ``theta = atan2(y, x)`` (``Q / (2 B q)`` far upstream, ``Q / (4 B q)`` at
    x = 0)."""
    scale = q_well / (2.0 * math.pi * thickness * darcy_flux)
    lo, hi = 0.0, math.pi * scale  # y in (0, Q / 2Bq)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid < scale * math.atan2(mid, x):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def point_source_plume(
    mass_rate: float,
    porosity: float,
    thickness: float,
    velocity: float,
    d_long: float,
    d_trans: float,
    x: float,
    y: float,
    t: float,
) -> float:
    """Wilson & Miller (1978): concentration at (*x*, *y*) from the source at
    time *t* of a continuous point source releasing *mass_rate* through
    *thickness*, in uniform flow *velocity* along +x::

        C = M' / (4 pi n b sqrt(DL DT)) exp(x v / 2 DL) W(u, beta)
        r^2 = x^2 + (DL / DT) y^2,  u = r^2 / (4 DL t),  beta = r v / (2 DL)

    W is the Hantush leaky well function.
    """
    r = math.sqrt(x * x + d_long / d_trans * y * y)
    u = r * r / (4.0 * d_long * t)
    beta = r * velocity / (2.0 * d_long)
    scale = mass_rate / (4.0 * math.pi * porosity * thickness * math.sqrt(d_long * d_trans))
    # exp(x v / 2 DL) W(u, beta): large exponent and tiny W far downstream;
    # beta >= x v / 2 DL, so the product stays finite
    return scale * math.exp(x * velocity / (2.0 * d_long)) * hantush_well_function(u, beta)


def scs_runoff(
    rain: float,
    smax: float,
    ia_ratio: float = 0.2,
    moisture: float = 0.0,
    field_capacity: float = 1.0,
    porosity: float = 1.0,
) -> float:
    """SCS curve-number runoff of *rain* (USDA SCS 1972) with the HELP
    soil-moisture modification (Schroeder et al. 1994): the retention
    ``S = Smax`` while the soil moisture is at most half the field capacity,
    falling linearly to 0 at saturation above it::

        S = Smax (1 - (SM - FC/2) / (TN - FC/2)),  Ia = ia_ratio S
        Q = (P - Ia)^2 / (P - Ia + S)  for P > Ia, else 0

    Moisture, field capacity and porosity in the same units (fractions or
    depths).
    """
    s = smax
    if moisture > field_capacity / 2.0:
        sm = min(moisture, porosity)
        s = smax * (1.0 - (sm - field_capacity / 2.0) / (porosity - field_capacity / 2.0))
    ia = ia_ratio * s
    if rain <= ia:
        return 0.0
    return min((rain - ia) ** 2 / (rain + (1.0 - ia_ratio) * s), rain)


def fao56_drydown(
    t: ArrayLike,
    moisture0: float,
    wilting_point: float,
    field_capacity: float,
    etc: float,
    root_depth: float,
    p: float = 0.5,
) -> NDArray[np.float64]:
    """Soil moisture (volume fraction) of a root zone drying under potential
    ET *etc* with no inflow or drainage (FAO-56, Allen et al. 1998): ET at
    the potential rate while the depletion is at most ``p TAW`` (readily
    available water), then ``Ks = (TAW - Dr) / ((1 - p) TAW)``, so the
    moisture above the wilting point decays exponentially at
    ``etc / ((1 - p) TAW)``. ``TAW = (FC - WP) root_depth``."""
    t = np.asarray(t, dtype=float)
    taw = (field_capacity - wilting_point) * root_depth
    store0 = (moisture0 - wilting_point) * root_depth  # water above WP, depth
    threshold = (1.0 - p) * taw  # store at the end of the unstressed phase
    t1 = max(0.0, (store0 - threshold) / etc)
    rate = etc / ((1.0 - p) * taw)
    start = min(store0, threshold)
    store = np.where(t <= t1, store0 - etc * t, start * np.exp(-rate * (t - t1)))
    return wilting_point + store / root_depth


def iwfm_fast_exp(x: float) -> float:
    """IWFM's FEXP (Schraudolph 1999 without the error-balancing shift):
    exp(x) from the bits of a double. Never low, up to 6.1% high. IWFM
    2026.0.1848 evaluates the unsaturated conductivity with it."""
    import struct

    if x < -500.0:
        return 0.0
    bits = int(6497320848556798 * x + 4607182418800017408)
    return float(struct.unpack("<d", struct.pack("<q", bits))[0])


def campbell_conductivity(
    moisture: float, k_sat: float, porosity: float, pore_size_index: float, fast: bool = False
) -> float:
    """Campbell's unsaturated conductivity ``K (theta / n)^(3 + 2 / lambda)``;
    ``fast=True``: as IWFM computes it (:func:`iwfm_fast_exp`)."""
    if moisture <= 0.0:
        return 0.0
    if moisture >= porosity:
        return k_sat
    x = (3.0 + 2.0 / pore_size_index) * math.log(moisture / porosity)
    return k_sat * (iwfm_fast_exp(x) if fast else math.exp(x))


def campbell_moisture(
    flux: float, k_sat: float, porosity: float, pore_size_index: float, fast: bool = False
) -> float:
    """Moisture content at which Campbell's unsaturated conductivity equals
    *flux* (gravity drainage: the steady moisture of a deep vadose zone
    carrying *flux*); ``fast=True`` for IWFM's conductivity."""
    if not fast:
        return porosity * (flux / k_sat) ** (1.0 / (3.0 + 2.0 / pore_size_index))
    lo, hi = 0.0, porosity
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if campbell_conductivity(mid, k_sat, porosity, pore_size_index, fast=True) < flux:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def van_genuchten_conductivity(
    moisture: float, k_sat: float, porosity: float, pore_size_index: float, fast: bool = False
) -> float:
    """van Genuchten-Mualem unsaturated conductivity as IWFM defines it
    (``m = lambda / (lambda + 1)``, residual moisture 0):
    ``K (theta/n)^0.5 (1 - (1 - (theta/n)^(1/m))^m)^2``. ``fast=True``: as
    IWFM 2026.0.1848 computes it, both powers through :func:`iwfm_fast_exp`;
    the cancellation in ``1 - F2^m`` turns its few percent into ~40% low
    conductivity in the field-capacity range."""
    if moisture <= 0.0:
        return 0.0
    if moisture >= porosity:
        return k_sat
    exp = iwfm_fast_exp if fast else math.exp
    m = pore_size_index / (pore_size_index + 1.0)
    ratio = moisture / porosity
    f2 = 1.0 - exp(math.log(ratio) / m)
    f1 = 1.0 - exp(m * math.log(f2))
    return k_sat * math.sqrt(ratio) * f1 * f1


def van_genuchten_moisture(
    flux: float, k_sat: float, porosity: float, pore_size_index: float, fast: bool = False
) -> float:
    """Moisture at which :func:`van_genuchten_conductivity` equals *flux*
    (the steady moisture of a deep vadose zone draining *flux*)."""
    lo, hi = 0.0, porosity
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if van_genuchten_conductivity(mid, k_sat, porosity, pore_size_index, fast=fast) < flux:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lake_aquifer_steps(
    lake0: float,
    head0: float,
    leakance: float,
    storativity: float,
    dt: float,
    n_steps: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lake elevation and aquifer head after each implicit (backward Euler)
    step of a lake over an aquifer of the same area, both above the ground:
    ``dE/dt = -k (E - h)``, ``S dh/dt = k (E - h)``, ``k = K'/b'``. The
    difference decays by ``1 / (1 + k (1 + 1/S) dt)`` a step towards
    ``(E0 + S h0) / (1 + S)``; as dt -> 0, ``exp(-k (1 + 1/S) t)``."""
    s = storativity
    final = (lake0 + s * head0) / (1.0 + s)
    n = np.arange(1, n_steps + 1)
    diff = (lake0 - head0) / (1.0 + leakance * (1.0 + 1.0 / s) * dt) ** n
    return final + diff * s / (1.0 + s), final - diff / (1.0 + s)


def lake_steps(
    lake0: float,
    ground: float,
    leakance: float,
    dt: float,
    precip: ArrayLike,
    et: float,
    outflow_coeff: float = 0.0,
    outflow_elev: float = math.inf,
    max_elev: float = math.inf,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Implicit steps of a vertical-walled lake on flat ground (elevation
    ``ground``) over an aquifer below the ground, as IWFM computes them:

    * rain ``precip[i] dt`` (depth) on step i;
    * evaporation ``min(depth + rain, et dt)``, from the depth at the
      start of the step (IWFM's lake ETa);
    * drainage through the bed ``k (E - ground)`` (implicit);
    * outflow ``outflow_coeff (E - outflow_elev)`` above outflow_elev (a
      linear rating, v5.0; implicit; per unit lake area);
    * above ``max_elev`` (v4.0) the lake stays there and the excess leaves.

    Returns the elevation and the outflow (depth over the lake) of each
    step. The lake bed is the lowest elevation."""
    k, out_c = leakance, outflow_coeff
    e, elevs, outs = lake0, [], []
    for rain in np.asarray(precip, dtype=float) * dt:
        eta = min(max(e - ground, 0.0) + rain, et * dt)
        rhs = e + rain - eta + dt * k * ground
        new = rhs / (1.0 + dt * k)
        out = 0.0
        if out_c and new > outflow_elev:
            new = (rhs + dt * out_c * outflow_elev) / (1.0 + dt * (k + out_c))
            out = dt * out_c * (new - outflow_elev)
        if new > max_elev:
            out = e + rain - eta - dt * k * (max_elev - ground) - max_elev
            new = max_elev
        e = max(new, ground)
        elevs.append(e)
        outs.append(out)
    return np.array(elevs), np.array(outs)


def campbell_drainage(
    t: ArrayLike,
    moisture0: float,
    k_sat: float,
    porosity: float,
    pore_size_index: float,
    depth: float,
) -> NDArray[np.float64]:
    """Moisture of a root zone of thickness *depth* draining by gravity
    (no inflow or ET) with Campbell's conductivity:
    ``dtheta/dt = -(K / D) (theta / n)^c``, ``c = 3 + 2 / lambda``, so
    ``(theta/n)^(1-c) = (theta0/n)^(1-c) + (c - 1) K t / (n D)``."""
    c = 3.0 + 2.0 / pore_size_index
    u0 = moisture0 / porosity
    t = np.asarray(t, dtype=float)
    return porosity * (u0 ** (1.0 - c) + (c - 1.0) * k_sat * t / (porosity * depth)) ** (
        1.0 / (1.0 - c)
    )


def campbell_drainage_steps(
    moisture0: float,
    k_sat: float,
    porosity: float,
    pore_size_index: float,
    depth: float,
    dt: float,
    n_steps: int,
    fast: bool = False,
) -> NDArray[np.float64]:
    """The same drainage in implicit steps, as IWFM's root zone takes them:
    ``theta' + (dt / D) K(theta') = theta`` (``fast=True``: IWFM's
    conductivity, :func:`iwfm_fast_exp`)."""
    out, theta = [], moisture0
    for _ in range(n_steps):
        lo, hi = 0.0, theta
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            f = mid + dt / depth * campbell_conductivity(
                mid, k_sat, porosity, pore_size_index, fast
            )
            lo, hi = (mid, hi) if f < theta else (lo, mid)
        theta = 0.5 * (lo + hi)
        out.append(theta)
    return np.array(out)

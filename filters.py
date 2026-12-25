"""Analog filter maths for SP01 (no user interface code here).

Every filter is made in two steps:
  1. a normalised low-pass prototype (cutoff 1 rad/s, 1 ohm)
  2. a frequency transformation to the wanted type and frequency
The same two steps are used for the poles/zeros and for the RLC ladder.
"""
import numpy as np
from scipy import signal

APPROX = ["Butterworth", "Chebyshev I", "Bessel"]
TYPES = ["Low-pass", "High-pass", "Band-pass", "Band-stop"]
MAX_N = 10

# Bessel prototype element values, equal 1 ohm terminations, -3 dB at 1 rad/s.
# Butterworth and Chebyshev have closed formulas; Bessel is normally read from a table.
BESSEL_G = {
    1: [2.0],
    2: [2.1478055, 0.57550275],
    3: [2.2034114, 0.97051182, 0.33742148],
    4: [2.2403786, 1.0815161, 0.67252481, 0.2334158],
    5: [2.2582171, 1.1110332, 0.80401117, 0.50724063, 0.17431938],
    6: [2.2645236, 1.112643, 0.85378587, 0.6391554, 0.40018984, 0.13649238],
    7: [2.2659006, 1.1051644, 0.86902684, 0.70200915, 0.52489273, 0.32588813, 0.11056245],
    8: [2.2656071, 1.0955593, 0.86950037, 0.73025665, 0.59357268, 0.44092213,
        0.27191069, 0.091905558],
    9: [2.2648789, 1.0862838, 0.86387345, 0.74073299, 0.63059516, 0.5107787,
        0.37698651, 0.23129119, 0.077965506],
    10: [2.2641262, 1.0780948, 0.85607238, 0.74201735, 0.64933545, 0.55281473,
         0.44543381, 0.32699699, 0.19984023, 0.067229245],
}


# ---------- prototype ----------
def prototype(approx, N, rp=1.0):
    """Zeros, poles, gain of the low-pass prototype. Peak gain is 0 dB."""
    if approx == "Butterworth":
        return signal.buttap(N)
    if approx == "Chebyshev I":
        return signal.cheb1ap(N, rp)
    return signal.besselap(N, norm="mag")      # "mag": -3 dB at 1 rad/s


def centre_and_width(ftype, edges_hz):
    """Return (w0, bw) in rad/s. For LP and HP, w0 is the cutoff and bw is None."""
    e = 2 * np.pi * np.asarray(edges_hz, dtype=float)
    if ftype in ("Low-pass", "High-pass"):
        return e[0], None
    return np.sqrt(e[0] * e[1]), e[1] - e[0]   # geometric centre, bandwidth


def design(approx, ftype, N, edges_hz, rp=1.0):
    """Zeros, poles, gain of the final filter. edges_hz = [fc] or [f1, f2]."""
    z, p, k = prototype(approx, N, rp)
    w0, bw = centre_and_width(ftype, edges_hz)
    if ftype == "Low-pass":
        return signal.lp2lp_zpk(z, p, k, wo=w0)            # s -> s/wc
    if ftype == "High-pass":
        return signal.lp2hp_zpk(z, p, k, wo=w0)            # s -> wc/s
    if ftype == "Band-pass":
        return signal.lp2bp_zpk(z, p, k, wo=w0, bw=bw)     # s -> (s^2+w0^2)/(bw s)
    return signal.lp2bs_zpk(z, p, k, wo=w0, bw=bw)         # s -> bw s/(s^2+w0^2)


def response(zpk, f_hz):
    """Complex H(j 2 pi f)."""
    w = 2 * np.pi * np.atleast_1d(np.asarray(f_hz, dtype=float))
    return signal.freqs_zpk(*zpk, worN=w)[1]


def db(h):
    return 20 * np.log10(np.maximum(np.abs(h), 1e-20))


# ---------- order from specifications ----------
def selectivity(ftype, pass_hz, stop_hz):
    """Stopband edge seen by the prototype when its passband edge is 1 rad/s.

    With two stopband edges, the harder one (smaller value) decides the order.
    """
    p, s = np.asarray(pass_hz, float), np.asarray(stop_hz, float)
    if ftype == "Low-pass":
        ok, val = s[0] > p[0], s[0] / p[0]
    elif ftype == "High-pass":
        ok, val = s[0] < p[0], p[0] / s[0]
    else:
        f0sq, bw = p[0] * p[1], p[1] - p[0]
        if ftype == "Band-pass":
            ok = s[0] < p[0] < p[1] < s[1]
        else:
            ok = p[0] < s[0] < s[1] < p[1]
        if ok:
            x = np.abs(s**2 - f0sq) / (bw * s)
            if ftype == "Band-stop":
                x = 1 / np.maximum(x, 1e-12)
            val = x.min()
    if not ok:
        raise ValueError({
            "Low-pass": "Low-pass needs passband edge < stopband edge.",
            "High-pass": "High-pass needs stopband edge < passband edge.",
            "Band-pass": "Band-pass needs fs1 < fp1 < fp2 < fs2.",
            "Band-stop": "Band-stop needs fp1 < fs1 < fs2 < fp2.",
        }[ftype])
    return float(val)


def _edge_for_attenuation(approx, N, ap):
    """Prototype frequency at which the attenuation reaches ap dB."""
    if approx == "Chebyshev I":
        return 1.0                              # the ripple band ends at 1 rad/s
    if approx == "Butterworth":
        return (10 ** (ap / 10) - 1) ** (1 / (2 * N))
    zpk = prototype(approx, N)
    lo, hi = 0.0, 50.0                          # Bessel: attenuation only rises, so bisect
    for _ in range(80):
        mid = (lo + hi) / 2
        if -db(signal.freqs_zpk(*zpk, worN=[mid])[1])[0] < ap:
            lo = mid
        else:
            hi = mid
    return hi


def order_from_specs(approx, ftype, pass_hz, stop_hz, ap, as_):
    """Minimum order and the design edges. Returns (N, edges_hz)."""
    if as_ <= ap:
        raise ValueError("Stopband attenuation must be larger than passband attenuation.")
    k = selectivity(ftype, pass_hz, stop_hz)
    ratio = np.sqrt((10 ** (as_ / 10) - 1) / (10 ** (ap / 10) - 1))
    if approx == "Butterworth":
        N = int(np.ceil(np.log(ratio) / np.log(k) - 1e-9))
    elif approx == "Chebyshev I":
        N = int(np.ceil(np.arccosh(ratio) / np.arccosh(k) - 1e-9))
    else:                                       # no closed formula: try each order
        for N in range(1, MAX_N + 1):
            x = _edge_for_attenuation(approx, N, ap)
            if -db(signal.freqs_zpk(*prototype(approx, N), worN=[k * x])[1])[0] >= as_:
                break
        else:
            N = MAX_N + 1
    N = max(N, 1)
    if N > MAX_N:
        why = ("Bessel has a very gentle roll-off, so raising the order barely helps. "
               if approx == "Bessel" else "")
        raise ValueError(f"These specs cannot be met with {approx} up to order {MAX_N}. {why}"
                         "Relax the specs or choose another approximation.")

    # Move the design cutoff so the attenuation is exactly ap at the passband edge.
    x = _edge_for_attenuation(approx, N, ap)
    p = np.asarray(pass_hz, float)
    if ftype == "Low-pass":
        return N, [p[0] / x]
    if ftype == "High-pass":
        return N, [p[0] * x]
    f0sq, bw = p[0] * p[1], p[1] - p[0]
    bw = bw / x if ftype == "Band-pass" else bw * x
    half = np.sqrt((bw / 2) ** 2 + f0sq)
    return N, [half - bw / 2, half + bw / 2]


# ---------- RLC ladder ----------
def g_values(approx, N, rp=1.0):
    """Prototype element values g1..gN and the load g(N+1). Source is 1 ohm."""
    k = np.arange(1, N + 1)
    if approx == "Butterworth":
        return list(2 * np.sin((2 * k - 1) * np.pi / (2 * N))), 1.0
    if approx == "Bessel":
        return list(BESSEL_G[N]), 1.0
    beta = np.log(1 / np.tanh(rp * np.log(10) / 40))       # ln(coth(rp/17.37))
    gamma = np.sinh(beta / (2 * N))
    a = np.sin((2 * k - 1) * np.pi / (2 * N))
    b = gamma**2 + np.sin(k * np.pi / N) ** 2
    g = [2 * a[0] / gamma]
    for i in range(1, N):
        g.append(4 * a[i - 1] * a[i] / (b[i - 1] * g[i - 1]))
    load = 1.0 if N % 2 else float(1 / np.tanh(beta / 4) ** 2)
    return g, load


def ladder(approx, ftype, N, edges_hz, R=50.0, rp=1.0):
    """LC ladder between source R and a load. Returns (branches, R_load).

    Odd branches are in series, even branches go to ground. Each branch is a dict:
    n, place (series/shunt), form (L, C, LC series, LC parallel), L (H), C (F).
    """
    g, g_load = g_values(approx, N, rp)
    w0, bw = centre_and_width(ftype, edges_hz)
    out = []
    for i, gi in enumerate(g):
        series = i % 2 == 0
        L = C = None
        if ftype == "Low-pass":
            form = "L" if series else "C"
            if series:
                L = gi * R / w0
            else:
                C = gi / (R * w0)
        elif ftype == "High-pass":
            form = "C" if series else "L"
            if series:
                C = 1 / (gi * R * w0)
            else:
                L = R / (gi * w0)
        elif ftype == "Band-pass":
            form = "LC series" if series else "LC parallel"
            if series:
                L = gi * R / bw
                C = 1 / (w0**2 * L)
            else:
                C = gi / (R * bw)
                L = 1 / (w0**2 * C)
        else:
            form = "LC parallel" if series else "LC series"
            if series:
                C = 1 / (gi * R * bw)
                L = 1 / (w0**2 * C)
            else:
                L = R / (gi * bw)
                C = 1 / (w0**2 * L)
        out.append(dict(n=i + 1, place="series" if series else "shunt", form=form, L=L, C=C))
    return out, R * g_load


def ladder_response(branches, R, R_load, f_hz):
    """Circuit response from the component values only (ABCD matrices).

    Scaled so that 0 dB = maximum power transfer from source to load.
    """
    s = 2j * np.pi * np.atleast_1d(np.asarray(f_hz, dtype=float))
    one, zero = np.ones_like(s), np.zeros_like(s)
    A, B, C_, D = one, R * one, zero, one                  # source resistor
    for b in branches:
        # x is the series impedance or the shunt admittance of the branch
        zl = s * b["L"] if b["L"] else None
        yc = s * b["C"] if b["C"] else None
        if b["form"] == "L":
            zb = zl
        elif b["form"] == "C":
            zb = 1 / yc
        elif b["form"] == "LC series":
            zb = zl + 1 / yc
        else:
            zb = 1 / (1 / zl + yc + 1e-30)
        if b["place"] == "series":
            B, D = A * zb + B, C_ * zb + D
        else:
            y = 1 / (zb + 1e-30)
            A, C_ = A + B * y, C_ + D * y
    return 2 * np.sqrt(R / R_load) / (A + B / R_load)


# ---------- formatting ----------
def eng(x, unit):
    """12.3e-6, 'F' -> '12.3 uF'"""
    if x is None:
        return "-"
    for m, pre in [(1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "u"),
                   (1e-9, "n"), (1e-12, "p")]:
        if abs(x) >= m:
            return f"{x / m:.4g} {pre}{unit}"
    return f"{x / 1e-15:.4g} f{unit}"

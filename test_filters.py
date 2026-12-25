"""Checks for filters.py. Run with: python test_filters.py"""
import itertools

import numpy as np
from scipy import signal

import filters as fl

EDGES = {"Low-pass": [1000], "High-pass": [1000], "Band-pass": [1000, 2000], "Band-stop": [1000, 2000]}
BT = {"Low-pass": "low", "High-pass": "high", "Band-pass": "bandpass", "Band-stop": "bandstop"}


def test_design_matches_scipy():
    f = np.logspace(1.5, 4.5, 301)
    for t, a, N in itertools.product(fl.TYPES, fl.APPROX, range(1, 11)):
        e = 2 * np.pi * np.array(EDGES[t], float)
        e = e[0] if len(e) == 1 else e
        kw = dict(btype=BT[t], analog=True, output="zpk")
        ref = {"Butterworth": lambda: signal.butter(N, e, **kw),
               "Chebyshev I": lambda: signal.cheby1(N, 1.0, e, **kw),
               "Bessel": lambda: signal.bessel(N, e, norm="mag", **kw)}[a]()
        assert np.allclose(fl.response(fl.design(a, t, N, EDGES[t]), f),
                           signal.freqs_zpk(*ref, worN=2 * np.pi * f)[1], atol=1e-8)


def test_ladder_matches_transfer_function():
    f = np.logspace(1.5, 4.5, 400)
    worst = 0
    for t, a, N, rp, R in itertools.product(fl.TYPES, fl.APPROX, range(1, 11), (0.1, 1, 3), (50, 1000)):
        br, RL = fl.ladder(a, t, N, EDGES[t], R, rp)
        h1 = np.abs(fl.response(fl.design(a, t, N, EDGES[t], rp), f))
        h2 = np.abs(fl.ladder_response(br, R, RL, f))
        worst = max(worst, np.abs(h1 - h2).max())
    print("largest ladder error (linear gain):", worst)
    assert worst < 1e-5


def test_orders():
    P = {"Low-pass": ([1000], [2000]), "High-pass": ([2000], [1000]),
         "Band-pass": ([1000, 2000], [600, 3000]), "Band-stop": ([500, 4000], [1000, 2500])}
    n = 0
    for (t, (p, s)), a, ap, as_ in itertools.product(P.items(), fl.APPROX, (0.5, 1, 3), (15, 20, 40)):
        try:
            N, e = fl.order_from_specs(a, t, p, s, ap, as_)
        except ValueError:
            continue
        n += 1
        zpk = fl.design(a, t, N, e, ap)
        assert np.allclose(max(-fl.db(fl.response(zpk, p))), ap, atol=1e-3)
        assert min(-fl.db(fl.response(zpk, s))) >= as_ - 1e-6
        if a != "Bessel" and t in ("Low-pass", "High-pass"):
            f = signal.buttord if a == "Butterworth" else signal.cheb1ord
            assert N == f(p[0], s[0], ap, as_, analog=True)[0]
        if N > 1:                               # one order less must fail: N is the minimum
            x = fl._edge_for_attenuation(a, N - 1, ap) * fl.selectivity(t, p, s)
            low = signal.freqs_zpk(*fl.prototype(a, N - 1, ap), worN=[x])[1]
            assert -fl.db(low)[0] < as_
    print("spec cases checked:", n)
    assert n > 50


def test_hand_values():
    # 3rd-order Butterworth, 50 ohm, 1 kHz: g = 1, 2, 1
    br, RL = fl.ladder("Butterworth", "Low-pass", 3, [1000], 50)
    assert np.isclose(br[0]["L"], 50 / (2 * np.pi * 1000))
    assert np.isclose(br[1]["C"], 2 / (50 * 2 * np.pi * 1000))
    assert RL == 50


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

# SP01: Analog Filter Designer
# User interface. The filter maths is in filters.py.
# Run with: streamlit run app.py

import io
import threading

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

import filters as fl

st.set_page_config(page_title="Analog Filter Designer", layout="wide")
# Fit everything on one screen: less padding, and plot heights tied to the window height.
st.markdown("""<style>
header[data-testid="stHeader"] {height: 0; min-height: 0; overflow: visible; background: none;}
.block-container {padding: 0.8rem 1.2rem 0 1.2rem; max-width: 100%;}
[data-testid="stSidebarHeader"] {height: 1.6rem; min-height: 0; padding: 0; margin: 0;}
[data-testid="stSidebarUserContent"] {padding: 0 1rem 0.5rem 1rem;}
[data-testid="stVerticalBlock"] {gap: 0.45rem;}
[data-testid="stMetricValue"] {font-size: 1.25rem;}
[data-testid="stMetric"] {padding: 0;}
.st-key-plots img {max-height: 44vh; object-fit: contain;}
.st-key-circuit img {max-height: 29vh; object-fit: contain;}
</style>""", unsafe_allow_html=True)

# ---------------- inputs ----------------
sb = st.sidebar
sb.markdown("#### Analog Filter Designer")
ftype = sb.selectbox("Filter type", fl.TYPES)
approx = sb.selectbox("Approximation", fl.APPROX)
mode = sb.radio("Design from", ["Order and cutoff", "Passband/stopband specs"])
left, right = sb.columns(2)                    # frequency boxes go in pairs
band = ftype in ("Band-pass", "Band-stop")


def freq(label, value, col=left):
    return col.number_input(label, min_value=0.1, max_value=1e9, value=float(value),
                           step=100.0, format="%g", key=f"{ftype}-{label}")


rp = 1.0
specs = None
try:
    if mode == "Order and cutoff":
        N = sb.slider("Order N", 1, fl.MAX_N, 4)
        if band:
            edges = [freq("Lower f1 (Hz)", 1000), freq("Upper f2 (Hz)", 2000, right)]
            if edges[0] >= edges[1]:
                raise ValueError("Lower cutoff must be smaller than upper cutoff.")
        else:
            edges = [freq("Cutoff fc (Hz)", 1000)]
        if approx == "Chebyshev I":
            rp = right.number_input("Ripple (dB)", 0.01, 10.0, 1.0)
    else:
        if ftype == "Low-pass":
            pas, stp = [freq("Pass fp (Hz)", 1000)], [freq("Stop fs (Hz)", 2000, right)]
        elif ftype == "High-pass":
            pas, stp = [freq("Pass fp (Hz)", 2000)], [freq("Stop fs (Hz)", 1000, right)]
        elif ftype == "Band-pass":
            pas = [freq("Pass fp1 (Hz)", 1000), freq("Pass fp2 (Hz)", 2000, right)]
            stp = [freq("Stop fs1 (Hz)", 500), freq("Stop fs2 (Hz)", 4000, right)]
        else:
            pas = [freq("Pass fp1 (Hz)", 500), freq("Pass fp2 (Hz)", 4000, right)]
            stp = [freq("Stop fs1 (Hz)", 1000), freq("Stop fs2 (Hz)", 2000, right)]
        ap = left.number_input("Max Ap (dB)", 0.01, 10.0, 1.0)
        as_ = right.number_input("Min As (dB)", 1.0, 120.0, 20.0)
        rp = ap
        N, edges = fl.order_from_specs(approx, ftype, pas, stp, ap, as_)
        specs = (pas, stp, ap, as_)
except ValueError as e:
    st.error(str(e))
    st.stop()

R = sb.number_input("Source resistance R (ohm)", 1.0, 1e6, 50.0, format="%g")

# ---------------- design ----------------
zpk = fl.design(approx, ftype, N, edges, rp)
z, p, k = zpk
branches, R_load = fl.ladder(approx, ftype, N, edges, R, rp)
f_centre = float(np.sqrt(edges[0] * edges[-1]))

lo, hi = edges[0], edges[-1]
if specs:
    lo, hi = min([lo] + specs[1]), max([hi] + specs[1])
f = np.logspace(np.log10(lo / 30), np.log10(hi * 30), 3000)
if band:                                       # extra points so narrow bands are not missed
    f = np.unique(np.concatenate([f, np.linspace(edges[0] * 0.8, edges[1] * 1.2, 2000)]))
H = fl.response(zpk, f)
mag = fl.db(H)
phase = np.degrees(np.unwrap(np.angle(H)))

# ---------------- summary line ----------------
if specs:
    pas, stp, ap, as_ = specs
    a_p = max(-fl.db(fl.response(zpk, pas)))
    a_s = min(-fl.db(fl.response(zpk, stp)))
    cards = [("Minimum order N", str(N)),
             (f"At passband edge (max {ap:g} dB)", f"{a_p:.2f} dB"),
             (f"At stopband edge (min {as_:g} dB)", f"{a_s:.2f} dB"),
             ("Design cutoff", " / ".join(fl.eng(e, "Hz") for e in edges))]
else:
    if band:
        points = [("f1", edges[0]), ("centre f0", f_centre), ("f2", edges[1])]
    elif ftype == "Low-pass":
        points = [("fc", edges[0]), ("2 fc", 2 * edges[0]), ("10 fc", 10 * edges[0])]
    else:
        points = [("fc", edges[0]), ("fc/2", edges[0] / 2), ("fc/10", edges[0] / 10)]
    cards = []
    for name, x in points:
        g = round(float(fl.db(fl.response(zpk, x))[0]), 2) + 0.0      # + 0.0 avoids "-0.00"
        cards.append((f"Gain at {name}", f"{g:.2f} dB" if g > -200 else "below -200 dB"))
    cards.append(("Number of poles", str(len(p))))
for col, (name, value) in zip(st.columns(4), cards):
    col.metric(name, value)

# ---------------- plots ----------------
@st.cache_resource
def plot_lock():
    return threading.Lock()


def show(fig, place):
    """Draw a figure. Matplotlib is not thread safe, so only one user draws at a time."""
    buf = io.BytesIO()
    with plot_lock():
        fig.savefig(buf, format="png", dpi=150)
    place.image(buf.getvalue(), width="stretch")


SIZE = (5.2, 4.3)
with st.container(key="plots"):
    col_mag, col_phase, col_pz = st.columns(3)

fig = Figure(figsize=SIZE, layout="constrained")
ax = fig.add_subplot()
ax.semilogx(f, mag, lw=2, label="Transfer function")
ax.semilogx(f, fl.db(fl.ladder_response(branches, R, R_load, f)), "--", lw=1.5,
            color="tab:orange", label="RLC circuit")
if specs:
    ax.plot(pas, [-ap] * len(pas), "g^", label="Passband spec")
    ax.plot(stp, [-as_] * len(stp), "rv", label="Stopband spec")
ax.set_ylim(max(mag.min(), -120) - 5, 5)
ax.set(title="Bode magnitude", xlabel="Frequency (Hz)", ylabel="Magnitude (dB)")
ax.legend(loc="best", fontsize=8)
for e in edges:
    ax.axvline(e, color="gray", ls="--", lw=1)
ax.grid(True, which="both", alpha=0.35)
show(fig, col_mag)

fig = Figure(figsize=SIZE, layout="constrained")
ax = fig.add_subplot()
ax.semilogx(f, phase)
ax.set(title="Bode phase", xlabel="Frequency (Hz)", ylabel="Phase (deg)")
for e in edges:
    ax.axvline(e, color="gray", ls="--", lw=1)
ax.grid(True, which="both", alpha=0.35)
show(fig, col_phase)

w0 = 2 * np.pi * f_centre
pn, zn = p / w0, z / w0                        # unit circle = cutoff (or centre) frequency
fig = Figure(figsize=SIZE, layout="constrained")
ax = fig.add_subplot()
th = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(th), np.sin(th), "k--", lw=0.8, alpha=0.5)
ax.axhline(0, color="k", lw=0.8)
ax.axvline(0, color="k", lw=0.8)
ax.plot(pn.real, pn.imag, "rx", ms=8, mew=2, label="poles")
if len(zn):
    ax.plot(zn.real, zn.imag, "bo", mfc="none", ms=8, label="zeros")
    for pt in np.unique(np.round(zn, 6)):
        m = int(np.sum(np.abs(zn - pt) < 1e-4))
        if m > 1:                              # several zeros at the same point
            ax.annotate(f"x{m}", (pt.real, pt.imag), xytext=(8, 8),
                        textcoords="offset points", color="b")
lim = 1.2 * max(1.0, np.abs(pn).max())
ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", title="Poles and zeros (s / w0)",
       xlabel="Real", ylabel="Imaginary")
ax.grid(True, alpha=0.4)
ax.legend(loc="upper right", fontsize=8)
show(fig, col_pz)

# ---------------- RLC circuit ----------------
table = pd.DataFrame([{
    "Branch": b["n"], "Position": b["place"], "Type": b["form"],
    "L": fl.eng(b["L"], "H"), "C": fl.eng(b["C"], "F"),
} for b in branches])

c_text, c_table, c_poles = st.columns([4, 1, 1])
note = " (even-order Chebyshev needs an unequal load)" if abs(R_load / R - 1) > 1e-6 else ""
c_text.markdown(f"**RLC circuit**: source {fl.eng(R, 'ohm')}, load {fl.eng(R_load, 'ohm')}{note}")
with c_table.popover("Component table"):
    st.dataframe(table, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False), "components.csv", "text/csv")
    st.caption("Ideal parts. The real output voltage is lower than the plotted gain by a fixed "
               "amount because of the source and load resistors (6 dB when they are equal).")
with c_poles.popover("Pole values"):
    st.write(f"Divided by w0 = {w0:.5g} rad/s")
    st.dataframe(pd.DataFrame({"Real": np.round(pn.real, 4), "Imag": np.round(pn.imag, 4)},
                              index=[f"p{i + 1}" for i in range(len(pn))]))


def label(b):
    parts = []
    if b["L"]:
        parts.append(f"L{b['n']} {fl.eng(b['L'], 'H')}")
    if b["C"]:
        parts.append(f"C{b['n']} {fl.eng(b['C'], 'F')}")
    if len(parts) == 2:
        parts.append("(" + b["form"].split()[1] + ")")
    return "\n".join(parts)


# series branches sit on the top line, shunt branches go down to ground
end = N + 1
fig = Figure(figsize=(15, 2.9), layout="constrained")
ax = fig.add_subplot()
box = dict(boxstyle="round,pad=0.35", fc="white", ec="black")
text = dict(ha="center", va="center", bbox=box, fontsize=11 if N <= 7 else 9.5)
ax.plot([0, end, end, 0, 0], [1, 1, 0, 0, 1], "k", lw=1.2, zorder=0)
ax.text(0, 0.5, f"Vs\nRs {fl.eng(R, 'ohm')}", **text)
for b in branches:
    if b["place"] == "series":
        ax.text(b["n"], 1, label(b), **text)
    else:
        ax.plot([b["n"]] * 2, [0, 1], "k", lw=1.2, zorder=0)
        ax.text(b["n"], 0.42, label(b), **text)
ax.text(end, 0.5, f"RL\n{fl.eng(R_load, 'ohm')}", **text)
ax.set(xlim=(-0.5, end + 0.5), ylim=(-0.08, 1.35))
ax.axis("off")
with st.container(key="circuit"):
    show(fig, st)

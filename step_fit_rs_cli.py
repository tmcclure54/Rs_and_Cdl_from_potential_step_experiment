#!/usr/bin/env python3
"""
step_fit_rs_gui.py

Interactive script to estimate Rs (solution resistance), Rct, and Cdl
from a potentiostatic step transient stored in a CSV file.

- Opens a file dialog to choose your .csv file (expects columns: Time, Current, Voltage).
- Detects the step automatically from the potential trace.
- Fits the early transient with a single-exponential model.
- Saves a plot and text summary in the same folder as the data.

Author: (adapted for your dataset)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
import textwrap

# ------------------- Model functions -------------------
def exp_model(trel, A, tau, B):
    return A * np.exp(-np.maximum(trel, 0.0) / tau) + B

def r2_score(y, yfit):
    ss_res = np.sum((y - yfit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

def compute_params(A, B, tau, deltaE):
    Rs = deltaE / (A + B)
    Rct = deltaE / B - Rs
    Cdl = np.nan
    if Rs > 0 and Rct > 0:
        Req = (Rs * Rct) / (Rs + Rct)
        Cdl = tau / Req
    return Rs, Rct, Cdl

def robust_deltaE(t, E, t0):
    """Estimate step size from median potentials before and after t0."""
    pre_mask  = (t <= t0 - 0.05)
    post_mask = (t >= t0 + 0.0005) & (t <= t0 + 0.02)
    if pre_mask.sum() < 3 or post_mask.sum() < 3:
        return None
    return float(np.nanmedian(E[post_mask]) - np.nanmedian(E[pre_mask]))

# ------------------- Main workflow -------------------
def main():
    # file dialog
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select CSV file",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    if not file_path:
        print("No file selected.")
        return
    path = Path(file_path)
    print(f"Reading: {path}")

    # load data
    df = pd.read_csv(path, engine="python")
    # assume your format: Time, Current, Voltage
    t = pd.to_numeric(df["Time"], errors="coerce").to_numpy()
    i = pd.to_numeric(df["Current"], errors="coerce").to_numpy()
    E = pd.to_numeric(df["Voltage"], errors="coerce").to_numpy()

    # clean and sort
    mask = np.isfinite(t) & np.isfinite(i) & np.isfinite(E)
    t, i, E = t[mask], i[mask], E[mask]
    order = np.argsort(t)
    t, i, E = t[order], i[order], E[order]

    # detect step from potential derivative
    dx = np.diff(E)
    idx = int(np.argmax(np.abs(dx)))
    t0 = t[idx+1]
    print(f"Detected step at t0 = {t0:.6f} s")

    # ΔE
    deltaE = robust_deltaE(t, E, t0)
    if deltaE is None:
        deltaE = 0.025
        dE_src = "assumed 25 mV"
    else:
        dE_src = "estimated from potential"
    print(f"ΔE = {deltaE:.6g} V ({dE_src})")

    # choose window (default 0–10 ms)
    win_mask = (t >= t0) & (t <= t0 + 0.010)
    tw, iw = t[win_mask], i[win_mask]
    trel = tw - t0

    # initial guesses
    tail = max(5, len(trel)//5)
    B0 = float(np.nanmean(iw[-tail:]))
    A0 = float(iw[0] - B0)
    dt = np.median(np.diff(trel)) if len(trel) > 1 else 1e-5
    tau0 = max(1e-6, 10*dt)
    p0 = [A0, tau0, B0]

    # fit
    popt, pcov = curve_fit(exp_model, trel, iw, p0=p0,
                           bounds=([-np.inf, 1e-7, -np.inf],
                                   [np.inf, np.inf, np.inf]),
                           maxfev=50000)
    A, tau, B = [float(v) for v in popt]
    i_fit = exp_model(trel, A, tau, B)
    score = r2_score(iw, i_fit)

    Rs, Rct, Cdl = compute_params(A, B, tau, deltaE)
    # polarity correction if Rs negative
    if Rs < 0:
        deltaE = -deltaE
        Rs, Rct, Cdl = compute_params(A, B, tau, deltaE)
        dE_src += " (polarity auto-corrected)"

    # report
    report = textwrap.dedent(f"""
    File: {path.name}
    Step detected at t0 = {t0:.6f} s
    Fit window: 0–10 ms after step

    Fit parameters:
      A (A)   = {A: .6g}
      B (A)   = {B: .6g}
      tau (s) = {tau: .6g}
      R^2     = {score: .5f}

    ΔE (V): {deltaE: .6g}  ({dE_src})

    Derived:
      Rs (Ω)  = {Rs: .6g}
      Rct (Ω) = {Rct: .6g}
      Cdl (F) = {Cdl: .6g}
    """).strip()

    print(report)

    # save outputs alongside data
    outdir = path.parent / (path.stem + "_fit")
    outdir.mkdir(exist_ok=True)
    (outdir / "report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame([{
        "file": path.name, "t0 (s)": t0, "window (s)": 0.010,
        "A (A)": A, "B (A)": B, "tau (s)": tau, "R2": score,
        "DeltaE (V)": deltaE, "DeltaE source": dE_src,
        "Rs (ohm)": Rs, "Rct (ohm)": Rct, "Cdl (F)": Cdl
    }]).to_csv(outdir / "summary.csv", index=False)

    # plot
    fig, ax = plt.subplots()
    ax.plot(trel, iw, '.', ms=2, label="data")
    ax.plot(trel, i_fit, '-', lw=2, label="fit")
    ax.set_xlabel("Time since step (s)")
    ax.set_ylabel("Current (A)")
    ax.set_title(f"Step fit — 0–10 ms window, R²={score:.3f}")
    ax.legend()
    fig.savefig(outdir / "fit.png", dpi=200, bbox_inches="tight")
    plt.show()

    print(f"\nSaved outputs in: {outdir}")

if __name__ == "__main__":
    main()

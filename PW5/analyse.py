"""PW5 step 9: the whole system. Runs analyse() on both seismograms -> results/events.csv"""
import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

VP, VS = 6.2, 3.6     # km/s, P- and S-wave speeds in this region
A_HZ, B_HZ = 0.5, 10.0  # band-pass cut-offs
WIN_S = 0.5            # envelope window [s]


def bandpass(x, fs, a, b):
    """Keep only the a..b Hz band: zero the rest of the FFT and transform back."""
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, fs, win_s):
    """Moving average of |x| over win_s seconds."""
    w = max(1, int(round(win_s * fs)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z, N, E = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
    fs = 1 / (t[1] - t[0])

    # step 3: filter
    Zf, Nf, Ef = (bandpass(x, fs, A_HZ, B_HZ) for x in (Z, N, E))
    # step 4: envelopes
    envZ = envelope(Zf, fs, WIN_S)
    envH = envelope(np.sqrt(Nf**2 + Ef**2), fs, WIN_S)
    # step 5: arrivals
    tP = t[np.argmax(envZ > 0.05 * envZ.max())]
    tS = t[np.argmax((t > tP + 2) & (envH > 0.10 * envH.max()))]
    peaks, _ = find_peaks(envH)
    t_maxH = t[peaks[np.argmax(envH[peaks])]]
    # step 6: distance and origin time
    R = (tS - tP) / (1 / VS - 1 / VP)
    t0 = tP - R / VP
    # step 8: magnitude from the raw horizontal motion
    PGV = np.sqrt(N**2 + E**2).max() * 100  # m/s -> cm/s
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return {"record": os.path.basename(csv_file), "tP_s": round(tP, 2), "tS_s": round(tS, 2),
            "t_maxH_s": round(t_maxH, 2), "R_km": round(R, 1), "t0_s": round(t0, 2),
            "PGV_cm_s": round(PGV, 4), "M": round(M, 2)}


if __name__ == "__main__":
    files = ["data/seismogram_A.csv", "data/seismogram_B.csv"]
    table = pd.DataFrame([analyse(f) for f in files])
    os.makedirs("results", exist_ok=True)
    table.to_csv("results/events.csv", index=False)
    print(table.to_string(index=False))

"""PW5 steps 1-8 on seismogram A: figures + numbers printed for the README."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram

VP, VS = 6.2, 3.6  # km/s

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z, N, E = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
fs = 1 / (t[1] - t[0])
print(f"fs = {fs:.1f} Hz, N = {len(t)}, duration = {t[-1]:.2f} s")

# ---------- 1. Look at the record ----------
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Z, N, E], ["Z", "N", "E"]):
    a.plot(t, x * 1e3, lw=0.5)
    a.set_ylabel(f"{name} [mm/s]")
ax[-1].set_xlabel("time [s]")
fig.suptitle("Seismogram A: raw record")
fig.tight_layout(); fig.savefig("figures/1_record.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
q = t < 60
for a, x, name in zip(ax, [Z, N, E], ["Z", "N", "E"]):
    a.plot(t[q], x[q] * 1e3, lw=0.5)
    a.set_ylabel(f"{name} [mm/s]")
ax[-1].set_xlabel("time [s]")
fig.suptitle("Seismogram A: first 60 s (before the earthquake)")
fig.tight_layout(); fig.savefig("figures/1_zoom60.png", dpi=120); plt.close(fig)
for name, x in zip("ZNE", [Z, N, E]):
    print(f"{name}: max|x| = {np.abs(x).max()*1e3:.4f} mm/s, std first 60 s = {x[q].std()*1e3:.5f} mm/s")

# ---------- 2. Spectrum ----------
Nn = len(Z)
X = np.fft.fft(Z)
f = np.fft.fftfreq(Nn, d=1 / fs)
amp = np.abs(X) / Nn * 2

fig, ax = plt.subplots(2, 1, figsize=(10, 7))
ax[0].plot(amp, lw=0.5); ax[0].set_xlabel("array index"); ax[0].set_ylabel("amplitude [m/s]")
ax[0].set_title("|FFT(Z)| against index")
ax[1].plot(f, amp, lw=0.5); ax[1].set_xlabel("frequency [Hz]"); ax[1].set_ylabel("amplitude [m/s]")
ax[1].set_title("|FFT(Z)| against fftfreq")
fig.tight_layout(); fig.savefig("figures/2a_fft_index_vs_freq.png", dpi=120); plt.close(fig)

def spectrum(x):
    n = len(x)
    ff = np.fft.fftfreq(n, d=1 / fs)
    a = np.abs(np.fft.fft(x)) / n * 2
    p = ff > 0
    return ff[p], a[p]

fq, aq = spectrum(Z[q])
fw, aw = spectrum(Z)
fig = plt.figure(figsize=(9, 5))
plt.loglog(fw, aw, lw=0.5, label="whole record (300 s)")
plt.loglog(fq, aq, lw=0.5, label="quiet part (first 60 s)")
plt.axvspan(0.5, 10, color="grey", alpha=0.15, label="0.5-10 Hz pass band")
plt.xlabel("frequency [Hz]"); plt.ylabel("amplitude [m/s]"); plt.legend()
plt.title("Spectrum of Z: noise vs earthquake")
fig.tight_layout(); fig.savefig("figures/2b_spectrum_loglog.png", dpi=120); plt.close(fig)

def band_peak(ff, a, lo, hi):
    m = (ff >= lo) & (ff <= hi)
    return ff[m][np.argmax(a[m])]
print(f"quiet: strongest frequency = {fq[np.argmax(aq)]:.3f} Hz")
print(f"quiet: peak in 0.05-1 Hz = {band_peak(fq, aq, 0.05, 1):.3f} Hz")
# ratio whole/quiet on a common grid (interpolate quiet onto whole grid)
aq_i = np.interp(fw, fq, aq)
# smooth both a bit for a robust ratio
k = np.ones(51) / 51
ratio = np.convolve(aw, k, "same") / np.convolve(aq_i, k, "same")
for lo, hi in [(0.01, 0.1), (0.1, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50)]:
    m = (fw >= lo) & (fw < hi)
    print(f"  band {lo:>5}-{hi:<4} Hz: mean amp whole = {aw[m].mean():.2e}, quiet = {aq_i[m].mean():.2e}, ratio = {ratio[m].mean():.1f}")

# ---------- 3. Inverse transform and band-pass ----------
print("allclose(ifft(fft(Z)).real, Z):", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
print("max |imag| after ifft:", np.abs(np.fft.ifft(np.fft.fft(Z)).imag).max())

def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real

A, B = 0.5, 10.0
Zf, Nf, Ef = (bandpass(x, fs, A, B) for x in (Z, N, E))

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, xf, name in zip(ax, [Z, N, E], [Zf, Nf, Ef], "ZNE"):
    a.plot(t, x * 1e3, lw=0.5, color="lightgrey", label="raw")
    a.plot(t, xf * 1e3, lw=0.5, label="0.5-10 Hz")
    a.set_ylabel(f"{name} [mm/s]")
ax[0].legend(loc="upper right"); ax[-1].set_xlabel("time [s]")
fig.suptitle("Band-pass 0.5-10 Hz (manual FFT filter)")
fig.tight_layout(); fig.savefig("figures/3b_filtered.png", dpi=120); plt.close(fig)

removed = Z - Zf
fig, ax = plt.subplots(2, 1, figsize=(10, 6))
ax[0].plot(t, removed * 1e3, lw=0.5); ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("Z - clean [mm/s]")
ax[0].set_title("What the filter removed from Z (whole record)")
ax[1].plot(t[q], removed[q] * 1e3, lw=0.5); ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("Z - clean [mm/s]")
ax[1].set_title("Zoom on the first 60 s")
fig.tight_layout(); fig.savefig("figures/3c_removed.png", dpi=120); plt.close(fig)
fr, ar = spectrum(removed)
print(f"removed part: dominant frequency = {fr[np.argmax(ar)]:.3f} Hz; period = {1/fr[np.argmax(ar)]:.1f} s")
print(f"removed part: std = {removed.std()*1e3:.5f} mm/s, std of quiet raw = {Z[q].std()*1e3:.5f}")
print(f"filtered quiet std = {Zf[q].std()*1e3:.6f} mm/s")

# ---------- 4. Envelopes ----------
def envelope(x, fs, win_s):
    w = max(1, int(round(win_s * fs)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

H = np.sqrt(Nf**2 + Ef**2)
envZ = envelope(Zf, fs, 0.5)
envH = envelope(H, fs, 0.5)

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
ax[0].plot(t, envZ * 1e3); ax[0].set_ylabel("env Z [mm/s]")
ax[1].plot(t, envH * 1e3, color="C1"); ax[1].set_ylabel("env H [mm/s]")
ax[1].set_xlabel("time [s]"); fig.suptitle("Envelopes (0.5 s window) of filtered Z and horizontal motion")
fig.tight_layout(); fig.savefig("figures/4_envelopes.png", dpi=120); plt.close(fig)

fig = plt.figure(figsize=(10, 5))
for w, lw in [(0.05, 0.4), (0.5, 1.0), (5, 1.8)]:
    plt.plot(t, envelope(Zf, fs, w) * 1e3, lw=lw, label=f"window {w} s")
plt.xlabel("time [s]"); plt.ylabel("envelope of filtered Z [mm/s]"); plt.legend()
plt.title("Effect of the envelope window")
fig.tight_layout(); fig.savefig("figures/4_windows.png", dpi=120); plt.close(fig)

# ---------- 5. Arrival times ----------
iP = np.argmax(envZ > 0.05 * envZ.max())
tP = t[iP]
after = t > tP + 2
iS = np.argmax(after & (envH > 0.10 * envH.max()))
tS = t[iS]
peaks, _ = find_peaks(envH, height=0.5 * envH.max())
ipk = peaks[np.argmax(envH[peaks])]
tmax = t[ipk]
print(f"tP = {tP:.2f} s, tS = {tS:.2f} s, time of max horizontal envelope = {tmax:.2f} s")
print(f"envZ max = {envZ.max()*1e3:.4f} mm/s at t = {t[np.argmax(envZ)]:.2f}; envH max = {envH.max()*1e3:.4f} mm/s")

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Zf, Nf, Ef], "ZNE"):
    a.plot(t, x * 1e3, lw=0.5)
    a.axvline(tP, color="C2", ls="--", label=f"tP = {tP:.2f} s")
    a.axvline(tS, color="C3", ls="--", label=f"tS = {tS:.2f} s")
    a.axvline(tmax, color="k", ls=":", label=f"max of env H = {tmax:.2f} s")
    a.set_ylabel(f"{name} [mm/s]")
ax[0].legend(loc="upper right", fontsize=8); ax[-1].set_xlabel("time [s]")
fig.suptitle("Filtered channels with P and S arrivals")
fig.tight_layout(); fig.savefig("figures/5_arrivals.png", dpi=120); plt.close(fig)

fig = plt.figure(figsize=(10, 4))
m = (t > tP - 10) & (t < tmax + 20)
plt.plot(t[m], envZ[m] * 1e3, label="env Z")
plt.plot(t[m], envH[m] * 1e3, label="env H")
plt.axhline(0.05 * envZ.max() * 1e3, color="C0", ls=":", lw=0.8)
plt.axhline(0.10 * envH.max() * 1e3, color="C1", ls=":", lw=0.8)
plt.axvline(tP, color="C2", ls="--", label="tP"); plt.axvline(tS, color="C3", ls="--", label="tS")
plt.axvline(tmax, color="k", ls=":", label="max env H")
plt.xlabel("time [s]"); plt.ylabel("envelope [mm/s]"); plt.legend()
plt.title("Thresholds: start of shaking vs maximum")
fig.tight_layout(); fig.savefig("figures/5_thresholds.png", dpi=120); plt.close(fig)

# ---------- 6. Distance ----------
slow = 1 / VS - 1 / VP
R = (tS - tP) / slow
dR = 1 / slow
t0 = tP - R / VP
Rmax = (tmax - tP) / slow
print(f"R = {R:.1f} km; dR per 1 s of tS = {dR:.2f} km; origin time t0 = {t0:.2f} s")
print(f"R if maximum used as tS: {Rmax:.1f} km")

# ---------- 7. Spectrogram ----------
fsg, tsg, S = spectrogram(Z, fs=fs, nperseg=256)
fig = plt.figure(figsize=(10, 5))
mm = fsg <= 10
plt.pcolormesh(tsg, fsg[mm], 10 * np.log10(S[mm]), shading="auto", cmap="viridis")
plt.colorbar(label="power [dB]")
plt.axvline(tP, color="w", ls="--", lw=0.8); plt.axvline(tS, color="r", ls="--", lw=0.8)
plt.xlabel("time [s]"); plt.ylabel("frequency [Hz]"); plt.title("Spectrogram of raw Z (nperseg = 256)")
fig.tight_layout(); fig.savefig("figures/7_spectrogram.png", dpi=120); plt.close(fig)
# mean frequency (power weighted, 0.3-10 Hz) in windows after P, after S, late
band = (fsg > 0.3) & (fsg <= 10)
def fmean(t1, t2):
    c = (tsg >= t1) & (tsg < t2)
    P = S[band][:, c].mean(axis=1)
    return (fsg[band] * P).sum() / P.sum(), fsg[band][np.argmax(P)]
for lab, (t1, t2) in {"P window": (tP, tS), "S window": (tS, tS + 10),
                     "late window": (tS + 25, tS + 70)}.items():
    fm, fpk = fmean(t1, t2)
    print(f"{lab} {t1:.0f}-{t2:.0f} s: mean freq = {fm:.2f} Hz, peak freq = {fpk:.2f} Hz")

# ---------- 8. Magnitude ----------
Hraw = np.sqrt(N**2 + E**2)
PGV = Hraw.max() * 100  # cm/s
M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55
print(f"PGV = {PGV:.4f} cm/s at t = {t[np.argmax(Hraw)]:.2f} s; M = {M:.2f}")
print(f"ignore log10R and record at 2R: M changes by {-np.log10(2)/0.55:.2f}")
print(f"one magnitude unit larger: PGV x {10**0.55:.2f} = {PGV*10**0.55:.4f} cm/s")

# ---------- 9. check: record B with the same system ----------
from analyse import analyse, bandpass as bp
rB = analyse("data/seismogram_B.csv")
dB = pd.read_csv("data/seismogram_B.csv")
tB = dB["time_s"].to_numpy()
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, name in zip(ax, "ZNE"):
    a.plot(tB, bp(dB[name].to_numpy(), fs, 0.5, 10) * 1e3, lw=0.5)
    a.axvline(rB["tP_s"], color="C2", ls="--", label=f"tP = {rB['tP_s']} s")
    a.axvline(rB["tS_s"], color="C3", ls="--", label=f"tS = {rB['tS_s']} s")
    a.set_ylabel(f"{name} [mm/s]")
ax[0].legend(loc="upper right", fontsize=8); ax[-1].set_xlabel("time [s]")
fig.suptitle("Seismogram B (filtered 0.5-10 Hz) with the arrivals found by analyse()")
fig.tight_layout(); fig.savefig("figures/9_record_B.png", dpi=120); plt.close(fig)

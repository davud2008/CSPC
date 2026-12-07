# PW5 – Signal Processing: Where Was the Earthquake, and How Strong?

Everything is reproducible with:

```bash
conda activate cspc
python explore.py        # steps 1-8 on seismogram A + all figures in figures/
snakemake --cores 1      # steps 9-10: results/events.csv and results/report.txt
```

| file | what it does |
|---|---|
| `explore.py` | steps 1–8 on seismogram A, saves every figure in `figures/` |
| `analyse.py` | one function `analyse(csv_file)` (filter → envelopes → tP, tS → R → PGV, M), run on both records → `results/events.csv` |
| `report.py` | reads `results/events.csv`, writes `results/report.txt` |
| `Snakefile` | rules `all`, `analyse`, `report` |

Data: `data/seismogram_A.csv`, `data/seismogram_B.csv` (Moodle), 3 channels Z, N, E in m/s, fs = 100 Hz, 300 s (30 000 samples).
Wave speeds: vP = 6.2 km/s, vS = 3.6 km/s.

## Final result: table of both earthquakes

| record | tP [s] | tS [s] | tS − tP [s] | R [km] | origin time [s] | PGV [cm/s] | M |
|---|---|---|---|---|---|---|---|
| A | 108.42 | 144.08 | 35.66 | **306.1** | 59.04 | 1.511 | **6.66** |
| B | 84.25 | 102.43 | 18.18 | **156.1** | 59.08 | 0.571 | **5.36** |

**Earthquake B was closer (156 km vs 306 km); earthquake A was stronger (M 6.7 vs M 5.4).**
Note that B has the smaller PGV only partly because it is weaker: at half the distance it would
even look bigger, so you cannot compare earthquakes by PGV alone, the distance correction matters (see step 8).

---

## 1. Look at the record

![raw record](figures/1_record.png)

- Nothing happens for the first ~108 s. Then a first, weaker shaking starts at about 108 s and dies down,
  and a second, much stronger shaking starts at about 144 s and slowly decays until ~250 s.
- The **first, weaker shaking (P-wave)** is clearest on **Z** (up to ~4 mm/s on Z, below 1 mm/s on N and E).
  This makes sense: the P-wave is a compression wave that arrives from below, so it pushes the ground mostly up and down.
- The **later, stronger shaking (S-wave)** is largest on the horizontals **N and E** (up to ~14–15 mm/s,
  vs ~5.7 mm/s on Z). The S-wave is a shear wave: it shakes the ground perpendicular to its travel direction,
  so for a wave coming from below that is mostly sideways.

![first 60 s](figures/1_zoom60.png)

**Is the station really still before the earthquake?** No. Zoomed in, all three channels move all the
time with ~0.005 mm/s (1000 times smaller than the earthquake): a slow oscillation with a period of
a few seconds, plus a fast "fuzz" on top. The ground is never completely still – this is the background noise.

## 2. The spectrum

![fft index vs freq](figures/2a_fft_index_vs_freq.png)

**(a)** Against the index the x-axis is just 0…29 999 and means nothing physically; the plot looks like two
peaks at both ends of the array. `fftfreq` tells us the frequency in Hz of every element:
element k is k·fs/N Hz for the first half, and the second half contains the **negative** frequencies
(−50 Hz … −0.003 Hz). With `fftfreq` the plot becomes a spectrum in Hz from −50 to +50 Hz (fs/2 = 50 Hz is the
Nyquist frequency, the highest frequency we can see with 100 samples/s).

**Why mirrored around 0 Hz?** The signal is real. A real cosine is the sum of two complex exponentials,
`cos(2πft) = (e^{i2πft} + e^{−i2πft})/2`, one at +f and one at −f with the same amplitude
(X(−f) is the complex conjugate of X(f)). So the negative half carries no new information – this is also
why the amplitude is multiplied by 2: half the energy of each frequency sits on the negative side.

![loglog spectrum](figures/2b_spectrum_loglog.png)

**(b)** The quiet part (first 60 s, orange) is strongest at **≈ 0.1–0.3 Hz** (maximum at 0.15 Hz, period ~6 s):
this is the **microseism**, ocean waves hitting the coasts. Above ~1 Hz the noise is flat and tiny (~10⁻⁸ m/s).

The earthquake (blue) adds energy everywhere, but compared with the noise the biggest gain is between
**~0.5 and ~10 Hz** (ratio earthquake/noise ≈ 1000 in 0.5–5 Hz, but only ~100 in 0.1–0.5 Hz where the
microseism is, and it drops again above 10 Hz):

| band [Hz] | 0.1–0.5 | 0.5–1 | 1–2 | 2–5 | 5–10 | 10–20 | 20–50 |
|---|---|---|---|---|---|---|---|
| whole / quiet amplitude | 108 | 963 | 1379 | 1130 | 527 | 205 | 44 |

## 3. Inverse transform and manual band-pass filter

**(a)** `np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)` → **True** (the imaginary part left over is ~10⁻¹⁸,
only rounding). The FFT loses no information: we can go to frequencies and come back exactly. Filtering in the
frequency domain relies on this: if we change nothing we get the same signal back, so whatever differs after
the round trip is *only* what we deliberately deleted (the frequencies we set to zero). Without a perfect inverse
we could not tell filtering effects from errors of the transform.

**(b)** `bandpass(x, fs, a, b)` (in `analyse.py`) does exactly the three lines of the handout.
Cut-offs justified by step 2:
- **a = 0.5 Hz**: below 0.5 Hz is the microseism (peak 0.15 Hz) – the strongest noise. Cutting it removes the slow
  background wave, and the earthquake/noise ratio there is 10 times worse than above 0.5 Hz.
- **b = 10 Hz**: above ~10 Hz the earthquake signal falls quickly to the flat instrument noise level
  (ratio drops from ~1000 to ~40), so these frequencies carry mostly noise.

![filtered](figures/3b_filtered.png)

**(c)** What was removed (`Z - clean`):

![removed](figures/3c_removed.png)

- Before the earthquake: a regular oscillation with a period of ~4–6 s → the **microseism** (dominant frequency
  of the removed part 0.157 Hz), plus fine high-frequency "fuzz" (> 10 Hz noise).
- During the earthquake: big, slow swings at 145–200 s (up to 3 mm/s). These are the low-frequency **surface waves**
  of the earthquake itself – the filter also removed part of the real signal. That is fine for picking arrivals
  (we only need the start of the shaking), but it is the reason PGV in step 8 is computed on the *raw* record.
- Side effect: cutting the spectrum with a "brick wall" makes the filtered signal ring a little everywhere
  (small oscillations before the arrivals in fig. 3b, filtered quiet std 0.0048 mm/s). This is still ~400 times
  below the earthquake, so it doesn't disturb the picks.

## 4. Envelopes

Envelope = moving average of |x| with `np.convolve(np.abs(x), np.ones(w)/w, mode="same")`;
horizontal motion = `np.sqrt(Nf**2 + Ef**2)`; window 0.5 s = 50 samples.

![envelopes](figures/4_envelopes.png)

![windows](figures/4_windows.png)

- **Too short (0.05 s = 5 samples):** the envelope still follows every single oscillation of the wave; it jumps up
  and down between zero crossings and peaks, so it is very noisy. A threshold would be crossed by single spikes,
  and the maximum is exaggerated (3.2 mm/s instead of 1.9).
- **Too long (5 s):** everything is smeared. The rise at the arrival is spread over several seconds and
  (because `mode="same"` centres the window) starts ~2.5 s **before** the real arrival – the arrival time
  would be biased early. The P peak is flattened (0.9 instead of 1.9 mm/s), short events would be averaged away.
- **0.5 s** is a compromise: smooth enough to show "how strong the shaking is now", short enough to keep the
  onset sharp (to ~0.25 s).

## 5. Arrival times

- tP = first time the Z envelope > 5 % of its max → **tP = 108.42 s**
- tS = first time after tP + 2 s the horizontal envelope > 10 % of its max → **tS = 144.08 s**
- maximum of the horizontal envelope (`find_peaks`) → **152.03 s**, 8 s after tS.

![arrivals](figures/5_arrivals.png)

![thresholds](figures/5_thresholds.png)

(The `tP + 2 s` condition is needed because the horizontals also move a little during the P-wave.)

**Why would the maximum give a wrong distance?** Both waves leave the source at the same moment, so the distance is
in the delay between the **first arrivals** – the moment each wave front reaches us. The maximum of the
shaking is not a wave front: it comes later and its position depends on how long the source ruptured, on
interference of the reflected waves, on the local ground – not on the distance. Here the maximum is 8 s after tS,
which would give R = 374 km instead of 306 km (+22 %). It would also be inconsistent between stations and
earthquakes (a big earthquake shakes longer, so its maximum comes later).

## 6. Distance and origin time

R = (tS − tP) / (1/vS − 1/vP) = 35.66 s / (0.2778 − 0.1613 s/km) = 35.66 / 0.1165 = **306.1 km**

- **Uncertainty:** dR/dtS = 1/(1/vS − 1/vP) = **8.58 km per second**. So ±1 s on tS gives **±8.6 km** (≈ 3 %).
  Since the S-P delay grows only 0.1165 s per km, a small timing error turns into a large distance error,
  which is why picking the start precisely matters.
- **Origin time:** t0 = tP − R/vP = 108.42 − 306.1/6.2 = **59.04 s** after the start of the file.
  (Check: t0 + R/vS = 59.04 + 85.03 = 144.07 s = tS ✓.) For record B we get t0 = 59.08 s – both files start ~59 s
  before their earthquake.

## 7. Spectrogram

![spectrogram](figures/7_spectrogram.png)

(White dashed line = tP, red = tS; nperseg = 256 → 2.56 s pieces, frequency step 0.39 Hz.)

- **P-wave** (108–144 s): the brightest part reaches up to the top of the plot (10 Hz) – it arrives with the
  **highest frequencies** (power-weighted mean frequency ≈ 3.0 Hz).
- **S-wave** (from 144 s): the strongest power, but concentrated lower, below ~4 Hz (mean ≈ 1.5 Hz).
- **Surface waves** (≈ 160–200 s): energy only in the lowest bins (< 1 Hz), dominant ≈ 0.1 Hz – the **lowest
  frequencies**; they are the slow swings seen in "Z − clean" in step 3c. The lowest row (0–0.4 Hz) is also
  coloured before the earthquake: that is the microseism.
- High frequencies are lost fastest along the path (absorbed by the rock), which is why the later, slower waves
  look lower in frequency.

**What the spectrogram shows that the single spectrum cannot:** *when* each frequency is present. The FFT of step
2 sums the whole 300 s – it tells us that 0.5–10 Hz is energetic but not that the high frequencies come with P and
the low ones later. The spectrogram is a spectrum per 2.56 s piece, so we see time and frequency together
(the price is a poorer frequency resolution, 0.39 Hz instead of 0.003 Hz).

## 8. Magnitude

PGV = max of √(N² + E²) over the raw record = 0.015105 m/s = **1.511 cm/s** (at t = 152.2 s)

M = (log10 1.511 + log10 306.1 + 1.0) / 0.55 = (0.179 + 2.486 + 1.0) / 0.55 = **6.66**

- **Why log10 R?** Ground motion decreases with distance (the energy spreads out over a bigger wavefront and is absorbed).
  The same earthquake recorded farther away has a smaller PGV. The `log10 R` term adds back what was lost, so that
  M describes the **earthquake**, not the station. If we ignored it, at twice the distance PGV would be roughly
  half (in this formula the R-term compensates exactly 1/R), log10 PGV drops by log10 2 = 0.30, and M would drop by
  0.30/0.55 = **0.55 units** – the same earthquake would look like an M 6.1 instead of M 6.7.
- **One magnitude unit larger at the same distance:** M+1 needs log10 PGV to increase by 0.55, so
  PGV × 10^0.55 = × **3.55** → 1.511 × 3.55 = **5.36 cm/s**. (With this regional calibration it is 3.5× the
  velocity, not exactly 10×; "about 10×" is for the original Richter amplitude scale.)

## 9. The whole system

`analyse.py` contains one function `analyse(csv_file)` that does steps 3–8 with fixed parameters
(a = 0.5 Hz, b = 10 Hz, window 0.5 s, thresholds 5 % / 10 %) and returns tP, tS, R, origin time, PGV and M.
It is run *unchanged* on both files, and saves `results/events.csv`:

```
record,tP_s,tS_s,t_maxH_s,R_km,t0_s,PGV_cm_s,M
seismogram_A.csv,108.42,144.08,152.03,306.1,59.04,1.5105,6.66
seismogram_B.csv,84.25,102.43,104.96,156.1,59.08,0.5711,5.36
```

![record B](figures/9_record_B.png)

The function picks the arrivals of B correctly with the same parameters (figure above).
`report.py` writes `results/report.txt`:

```
seismogram_A.csv: P-wave arrived at 108.42 s and S-wave at 144.08 s (S-P = 35.66 s). The earthquake was 306 km away and happened at t = 59.0 s. PGV = 1.510 cm/s, magnitude M = 6.7.
seismogram_B.csv: P-wave arrived at 84.25 s and S-wave at 102.43 s (S-P = 18.18 s). The earthquake was 156 km away and happened at t = 59.1 s. PGV = 0.571 cm/s, magnitude M = 5.4.

Closest earthquake: seismogram_B.csv. Strongest earthquake: seismogram_A.csv.
```

**B was closer (156 km), A was stronger (M 6.7 vs 5.4).** A is 2× farther and still has 2.6× larger PGV,
so it is clearly the bigger earthquake (1.3 magnitude units).

## 10. Snakemake

DAG: `analyse` (data/seismogram_A.csv, data/seismogram_B.csv, analyse.py → results/events.csv)
→ `report` (results/events.csv, report.py → results/report.txt) → `all`.

**(a)** `rm -rf results && snakemake --cores 1` → runs 3 jobs: `analyse`, `report`, `all`
(reason: *Missing output files*).

**(b)** Run again → `Nothing to be done (all requested files are present and up to date).`
All outputs exist and are newer than their inputs, nothing changed, so there is no reason to recompute.

**(c)** Changed only the wording in `report.py` → only **`report`** (and `all`) rerun.
`analyse` is skipped: `report.py` is not one of its inputs, so `events.csv` is still valid.

**(d)** Changed the cut-off `b` (10 → 8 Hz) in `analyse.py` → **`analyse`, `report` and `all`** rerun
(reason: *Updated input files: analyse.py*, then *Input files updated by another job: results/events.csv*).
With b = 8 Hz the results hardly changed (A: tP 108.36 s, R 306.6 km, M 6.67), which shows the method is robust.
Afterwards b was set back to 10 Hz.

**Why the difference with (c) is what we want:** Snakemake reruns exactly the steps whose inputs changed and
everything *downstream* of them, nothing more. A cosmetic change in the report does not redo the (expensive)
analysis; a change in the science (the filter) recomputes the numbers *and* the report, so the report can never
show results from an old version of the analysis. (Side note: just `touch`-ing a file without changing its content
does not trigger a rerun in Snakemake 9 – it checks that the content really changed.)

## Bonus: phone seismometer

Not done (requires a recording with the phyphox app on a phone).

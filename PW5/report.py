"""PW5 step 9: read results/events.csv and write results/report.txt"""
import pandas as pd

ev = pd.read_csv("results/events.csv")
lines = []
for _, r in ev.iterrows():
    lines.append(
        f"{r['record']}: P-wave arrived at {r['tP_s']:.2f} s and S-wave at {r['tS_s']:.2f} s "
        f"(S-P = {r['tS_s'] - r['tP_s']:.2f} s). The earthquake was {r['R_km']:.0f} km away "
        f"and happened at t = {r['t0_s']:.1f} s. PGV = {r['PGV_cm_s']:.3f} cm/s, magnitude M = {r['M']:.1f}."
    )
closest = ev.loc[ev["R_km"].idxmin(), "record"]
strongest = ev.loc[ev["M"].idxmax(), "record"]
lines.append("")
lines.append(f"Closest earthquake: {closest}. Strongest earthquake: {strongest}.")

with open("results/report.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))

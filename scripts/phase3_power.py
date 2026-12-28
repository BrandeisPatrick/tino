"""How often the claim rule of plan/design.md would find a true gap. Simulation only: no data, no model.

    uv run --no-project --with numpy --with scipy python scripts/phase3_power.py

Main study: a gap counts if its interval, corrected over 15 tests, is clear of zero and all four repeats agree in sign.
`spread` is the run-to-run standard deviation in points; 1.72 is what Tino's full runs showed on new sources. Rerun this
with the pilot's spread before step 3. The two numbers per cell use a question noise of 0.35 and 0.6 points.
Locked test: ten runs a side, seven tests, unpaired and paired by draw.
"""
import numpy as np
from scipy import stats

rng, N = np.random.default_rng(1), 40000


def main_study(gap, spread, per_repeat, noise, tests=15, df=96):
    d = rng.normal(gap, spread * np.sqrt(2 / per_repeat), (N, 4)) + rng.normal(0, noise, (N, 1))
    s = spread * np.sqrt(rng.chisquare(df, N) / df)
    clear = np.abs(d.mean(1)) > stats.t.ppf(1 - .05 / 2 / tests, df) * np.sqrt(s**2 * 2 / (4 * per_repeat) + noise**2)
    return (clear & (np.abs(np.sign(d).sum(1)) == 4)).mean()


def locked_test(gap, spread, noise, runs=10, tests=7, df=9):
    s = spread * np.sqrt(rng.chisquare(df, N) / df)
    est = gap + rng.normal(0, spread / np.sqrt(runs), N) + rng.normal(0, noise, N)
    return (np.abs(est) > stats.t.ppf(1 - .05 / 2 / tests, df) * np.sqrt(s**2 / runs + noise**2)).mean()


for name, per_repeat in (("route, or head against letters (32 runs a side)", 8), ("tuning, targets or data (64 a side)", 16)):
    for spread in (1.72, 2.5, 3.0):
        print(f"{name}, spread {spread}:", {g: "/".join(f"{main_study(g, spread, per_repeat, q):.2f}" for q in (.35, .6)) for g in (0, 2, 3, 4)})
for spread in (1.72, 2.5):
    print(f"locked test, spread {spread}:", {g: f"{locked_test(g, spread * 2**.5, .45):.2f}/{locked_test(g, spread, .65):.2f}" for g in (2, 3, 4, 5)})

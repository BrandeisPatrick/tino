"""The chances quoted on the checkpoint pages. Simulation only: no data, no model.

    uv run --no-project --with numpy --with scipy python scripts/phase3_checkpoint_sims.py

`spread` is the run-to-run standard deviation in points: 1.72 in Tino's finished runs on new sources, wider in case.
scripts/phase3_power.py holds the chances for the main study and the locked test.
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261228)
N = 40000


def repeats(gap, spread, q, n_rep, per=8, tests=15):
    """Main study with n_rep repeats of `per` pairs: corrected interval clear of zero and every repeat agrees in sign."""
    rep = rng.normal(gap, spread * np.sqrt(2 / per), (N, n_rep)) + rng.normal(0, q, (N, 1))
    n = per * n_rep
    est, se = rep.mean(1), np.sqrt(spread**2 * 2 / n + q**2)
    clear = np.abs(est) > stats.t.ppf(1 - .05 / 2 / tests, 2 * n - 2) * se
    return (clear & (np.sign(rep) == np.sign(est)[:, None]).all(1)).mean()


def sources(gap, vary, spread=1.72, q=1.3, n=32, tests=15, fixed=True):
    """The whole claim rule when the true gap differs by source (8 sources, sd `vary`). fixed: these eight average exactly to `gap`."""
    true = gap + rng.normal(0, vary, (N, 8))
    if fixed:
        true += gap - true.mean(1, keepdims=True)
    common, own = min(1.2, spread), np.sqrt(8 * max(spread**2 - 1.2**2, 0))
    noise = rng.normal(0, common * np.sqrt(2 / (n / 4)), (4, N, 1)) + rng.normal(0, own * np.sqrt(2 / (n / 4)), (4, N, 8))
    reps = true + noise + rng.normal(0, q, (N, 8))
    d, by_rep = reps.mean(0), reps.mean(2)
    est = d.mean(1); s = np.sign(est)
    clear = np.abs(est) > stats.t.ppf(1 - .05 / 2 / tests, 96) * np.sqrt(spread**2 * 2 / n + q**2 / 8)
    loo = (np.sign((d.sum(1, keepdims=True) - d) / 7) == s[:, None]).all(1)
    halves = (np.sign(d[:, :4].mean(1)) == s) & (np.sign(d[:, 4:].mean(1)) == s)
    first = clear & (np.sign(by_rep) == s).all(0)
    return (first & loo & halves).mean()


if __name__ == "__main__":
    print("Page 4. 12 clean runs in a row if 1 run in 10 collapses:", round(.9**12, 2))
    for true in (2.5, 3.0, 3.5):
        print(f"Page 4. A true spread of {true} measured as 2.5 or less with 9 degrees of freedom:", round(stats.chi2.cdf(9 * (2.5 / true) ** 2, 9), 2))
    for spread in (2.5, 3.0, 3.5):
        print(f"Page 4. 3-point gap found at spread {spread}, question noise 0.35/0.6:",
              {f"{r} repeats": "/".join(f"{repeats(3, spread, q, r):.2f}" for q in (.35, .6)) for r in (4, 6)})
    print("Page 5. 3-point gap claimed when it varies by 0/3/5/8 points between sources:", [round(sources(3, v), 2) for v in (0, 3, 5, 8)])
    print("Page 5. A winner named when there is no gap over all sources, only between these eight:", [round(sources(0, v, fixed=False), 2) for v in (0, 3, 5, 8)])
    for spread in (1.72, 2.5):
        se = np.sqrt(spread**2 * 2 / 5 + .45**2)
        print(f"Page 6. Full-size pair, 5 against 5, spread {spread}: wrong sign at a true gap of 1/2/3:", [round(stats.norm.cdf(-g / se), 2) for g in (1, 2, 3)])
    keep = stats.binom.sf(5, 8, .5)
    print("Page 7. A useless fix kept by '6 of 8':", round(keep, 3), "at least one of three:", round(1 - (1 - keep) ** 3, 2))
    for spread in (1.72, 2.5):
        a, q = rng.normal(0, spread / np.sqrt(3), (N, 2, 2)), rng.normal(0, .45, (N, 2, 2))  # 2 routes, 2 candidates, 3 runs each
        i = (a + q).argmax(2)[..., None]
        a, q = np.take_along_axis(a, i, 2)[..., 0], np.take_along_axis(q, i, 2)[..., 0]
        lead = ((3 * a + 7 * rng.normal(0, spread / np.sqrt(7), (N, 2))) / 10 + q).max(1) - rng.normal(0, spread / np.sqrt(10), N)
        print(f"Page 7. Lead of 2 points on the open test with no real gain, spread {spread}:", round((lead >= 2).mean(), 2))
    print("Page 8. Three pairs of three agree by luck:", .5**3)

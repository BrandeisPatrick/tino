"""Single predeclared synthetic sensitivity check, independent of calibration.

No real scores, blind interim look, training, dataset access or model. The
assumptions follow scripts/phase3_checkpoint_sims.py::sources, not a full
inference method. Keep fixed-eight and population interpretations separate.
"""
import json
import math
from statistics import fmean, NormalDist

import numpy as np
from scipy.stats import t

from tino.phase1_measurement import allocation, static_resources


SEED, N = 20270102, 1000
SPREAD, COMMON, QUESTION = 1.72, 1.2, 1.3
CRITICAL = float(t.ppf(1 - 0.05 / (2*15), 96))
HALF_WIDTH = CRITICAL * math.sqrt(2*SPREAD**2/32 + QUESTION**2/8)


def decisions(repeated):
    """Signs passing the directional criteria for one contrast per artificial study."""
    if (repeated.ndim != 3 or repeated.shape[::2] != (4, 8) or repeated.shape[1] < 1
            or repeated.dtype.kind not in "iuf" or not np.isfinite(repeated).all()):
        raise ValueError("expected four by N by eight finite point differences")
    sources = repeated.mean(axis=0)
    point = sources.mean(axis=1)
    sign = np.sign(point)
    clear = abs(point) > HALF_WIDTH
    repeats = (repeated.mean(axis=2)*sign > 0).all(axis=0)
    omitted = (sign[:, None] * (sources.sum(axis=1, keepdims=True)-sources) > 0).all(axis=1)
    groups = (sign*sources[:, :4].mean(axis=1) > 0) & (sign*sources[:, 4:].mean(axis=1) > 0)
    return np.where(clear & repeats & omitted & groups, sign, 0).astype(int)


def scalar(repeats):
    """Independently compute one result from the 32 constructed values."""
    overall = fmean(x for row in repeats for x in row)
    if abs(overall) <= HALF_WIDTH:
        return 0
    direction = 1 if overall > 0 else -1
    if any(fmean(row)*direction <= 0 for row in repeats):
        return 0
    for drop in range(8):
        if direction*fmean(x for row in repeats for j, x in enumerate(row) if j != drop) <= 0:
            return 0
    for start in (0, 4):
        if direction*fmean(x for row in repeats for x in row[start:start+4]) <= 0:
            return 0
    return direction


def wilson(count, n):
    if type(count) is not int or type(n) is not int or not 0 <= count <= n or n == 0:
        raise ValueError("invalid binomial count")
    z, p = NormalDist().inv_cdf(0.975), count/n
    scale = 1 + z*z/n
    mid = (p + z*z/(2*n)) / scale
    half = z * math.sqrt((p*(1-p) + z*z/(4*n))/n) / scale
    return dict(count=count, interval95=[round(max(0, mid-half), 6), round(min(1, mid+half), 6)])


def tally(out):
    return {name: wilson(int(np.count_nonzero(mask)), len(out))
            for name, mask in (("positive", out > 0), ("negative", out < 0), ("either", out != 0))}


def sensitivity():
    rng = np.random.Generator(np.random.PCG64(SEED))
    deviations = rng.standard_normal((N, 8))
    shared = rng.standard_normal((4, N, 1))
    own = rng.standard_normal((4, N, 8))
    question = rng.standard_normal((N, 8))
    noise = (shared*COMMON + own*math.sqrt(8*(SPREAD**2-COMMON**2))) * math.sqrt(2/8) + QUESTION*question
    cells = []
    for gap in (0, 3):
        for sd in (0, 3, 8):
            outcomes = {}
            for scenario in ("fixed_eight", "population"):
                true = gap + sd*deviations
                if scenario == "fixed_eight":
                    true = true - true.mean(axis=1, keepdims=True) + gap
                y = true + noise
                result = decisions(y)
                check = [scalar(study) for study in y.transpose(1, 0, 2).tolist()]
                if not np.array_equal(result, check):
                    raise ValueError("per-study scalar mismatch")
                outcomes[scenario] = result
            if sd == 0 and not np.array_equal(*outcomes.values()):
                raise ValueError("zero-heterogeneity controls differ")
            cells.append(dict(gap=gap, between_source_sd=sd, **{k: tally(v) for k, v in outcomes.items()}))
    return dict(seed=SEED, trials_per_condition=N, generator="PCG64", unit="percentage points",
                shared_draws=True, spread=SPREAD, shared_component=COMMON, question_sd=QUESTION,
                critical_t=CRITICAL, assumed_half_width=HALF_WIDTH, scalar_decisions_checked=len(cells)*2*N,
                scenarios=cells)


if __name__ == "__main__":
    print(json.dumps(dict(scope="synthetic single-contrast sensitivity only",
                          allocation=allocation(), resources=static_resources(), diagnostic=sensitivity()),
                     sort_keys=True, indent=2, allow_nan=False))

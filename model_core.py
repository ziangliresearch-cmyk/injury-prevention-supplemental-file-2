"""School swimming and drowning prevention in China. Cohort model.

The cohort enters at age 9 and advances through 14 annual cycles. Deaths
precede end-of-cycle acquisition and loss of skills. All amounts are per
enrolled pupil unless indicated otherwise. Model inputs and equations are
documented in Table 1 and the electronic supplementary material.
"""

from functools import lru_cache

import numpy as np

GDP = 99665.0
# China Death Surveillance Datasets 2021, Tables 7-2-1 to 7-2-4 and 7-2-7, row U154.
# Drowning deaths per 100,000 at ages 5-9, 10-14, 15-19 and 20-24.
RATES = {
    "National": (2.21, 3.95, 3.95, 2.05),
    "Urban": (1.53, 2.33, 2.54, 1.52),
    "Rural": (2.49, 4.65, 4.56, 2.32),
    "Boys": (2.93, 5.65, 5.99, 3.19),
    "Girls": (1.35, 1.92, 1.55, 0.74),
}
# Alternative Chinese drowning mortality. GBD 2021, You et al., Table S1.
GBD_RATES = (5.16, 4.87, 3.85, 3.41)
GBD_BY_SEX = {
    "Boys": (7.32, 7.30, 6.02, 5.47),
    "Girls": (2.70, 2.09, 1.35, 1.07),
}

# WHO life tables for China (2021). Deaths by age band from 100,000 births.
AGE_START = [0, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85]
NDX = {
    "both": [
        511.282,
        189.681,
        90.437,
        90.962,
        249.851,
        466.937,
        354.643,
        352.283,
        616.318,
        843.763,
        1313.143,
        1228.152,
        3597.026,
        3739.378,
        5582.605,
        9336.789,
        15272.380,
        17169.767,
        38994.603,
    ],
    "male": [
        536.532,
        198.375,
        106.887,
        110.152,
        324.575,
        638.751,
        505.484,
        488.596,
        807.365,
        1080.080,
        1735.511,
        1589.366,
        4551.260,
        4903.044,
        7125.712,
        11083.701,
        16735.648,
        17335.401,
        30143.562,
    ],
    "female": [
        483.305,
        179.809,
        71.405,
        68.461,
        162.060,
        266.677,
        182.446,
        201.338,
        409.972,
        591.606,
        866.327,
        850.256,
        2604.456,
        2540.352,
        4030.863,
        7545.811,
        13674.004,
        16914.331,
        48356.524,
    ],
}
# Weighted Chinese EQ-5D-Y-3L means at ages 8–11 and 12–15. The model starts at 9.
# Chen et al. (2026), Table 2 and Tables S2–S5, doi:10.1186/s12955-025-02470-z.
CHILD_UTILITY = {
    "National": (0.959, 0.948),
    "Urban": (0.969, 0.950),
    "Rural": (0.947, 0.945),
    "Boys": (0.955, 0.954),
    "Girls": (0.964, 0.941),
}
# Urban EQ-5D-5L norms from age 16 (Yang et al., 2018). Each tuple gives the
# exclusive age ceiling, male utility and female utility.
U_AGE = [
    (20, 0.968, 0.945),
    (30, 0.963, 0.959),
    (40, 0.961, 0.971),
    (50, 0.959, 0.962),
    (60, 0.956, 0.954),
    (70, 0.943, 0.957),
    (200, 0.932, 0.912),
]
LT_SEX = {"National": "both", "Urban": "both", "Rural": "both", "Boys": "male", "Girls": "female"}


def annual_p(sex):
    """Interpolate annual survival with constant hazards. Mortality from age 85 is 0.16."""
    ndx = NDX[sex]
    survivors = [1e5]
    for v in ndx[:-1]:
        survivors.append(survivors[-1] - v)
    p = np.empty(120)
    for i, a in enumerate(AGE_START[:-1]):
        b = AGE_START[i + 1]
        s = (survivors[i + 1] / survivors[i]) ** (1 / (b - a))
        p[a:b] = s
    p[85:] = 0.84
    return p


def util(age, sex, group=None, child_norms=True):
    """Use the reported child means, then average adult norms in mixed-sex analyses."""
    if child_norms and age < 16:
        if group is None:
            group = {"male": "Boys", "female": "Girls", "both": "National"}[sex]
        return CHILD_UTILITY[group][0 if age < 12 else 1]
    for ub, m, f in U_AGE:
        if age < ub:
            return m if sex == "male" else f if sex == "female" else (m + f) / 2
    return U_AGE[-1][1]


_PCACHE = {s: annual_p(s) for s in NDX}


def qale_lt(age, d, sex, umul=1.0, group=None, child_norms=True):
    """Utility scales linearly throughout the sampled range (0.95 to 1.02)."""
    return umul * _qale_lt(round(age, 6), d, sex, group, child_norms)


@lru_cache(maxsize=None)
def _qale_lt(age, d, sex, group, child_norms):
    """Survival-weight and discount remaining QALYs to the time of the averted death."""
    p = _PCACHE[sex]
    s = 1.0
    tot = 0.0
    a0 = int(age)
    frac = age - a0
    for t in range(120 - a0 - 1):
        y = a0 + t  # Whole years of age
        pm = p[y] ** 0.5  # Survival to the midpoint of this year
        tot += s * pm * util(y + frac, sex, group, child_norms) / (1 + d) ** (t + 0.5)
        s *= p[y]
        if s < 1e-6:
            break
    return tot



# Annual falls in drowning mortality, 2013-2021, at ages 5-9, 10-14 and 15-19 with
# 95% confidence limits (Li et al., China CDC Weekly 2023, Table 2). No estimate covers
# ages 20-22, which take the 15-19 value.
APC = (0.1140, 0.0870, 0.0315, 0.0315)
APC_CI = ((0.0833, 0.1427), (0.0592, 0.1140), (-0.0171, 0.0769))
# All-age decline implied by the GBD-based forecast for 2021-2031 (You et al., 2025).
FORECAST = 1 - (3.33 / 4.12) ** 0.1

BASE = dict(
    RR=0.348,  # Prior swimmers and those who learn outside school
    pas=0.75,  # Pass probability among pupils unable to swim at entry
    p0=None,  # Able to swim before the course. None takes the value for the residence group
    Cpass=497.0,  # Price per pass, CNY
    Cenr=None,  # Fixed price per enrolled pupil, replacing payment per pass
    Ccap=0.0,  # Additional pool cost per enrolled pupil
    bill="all",  # "all" bills every pass, "nonswim" bills new swimmers only
    R10=0.884,  # Able to swim 25 m ten years after training, SwimSafe graduates
    h_ref=0.03,  # Later learning assumed among those graduates
    ret=None,  # Optional explicit retention curve
    d=0.045,
    H=14,
    age0=9,
    group="National",
    rates=None,  # Optional replacement for the 2021 surveillance rates
    w_gbd=0.0,  # Weight on the GBD 2021 rates
    mscale=1.0,  # Overall multiplier on mortality
    apc=APC,
    entry=2026,  # Calendar year in which the cohort enters grade 4
    flat=2026,  # Last year in which the 2013-2021 falls continue
    post=FORECAST,  # Annual fall after that year, all ages
    path=None,  # Optional function (age, year) giving the multiplier on 2021 rates
    h=None,  # Annual probability of learning outside school. None takes the group value
    eS=1.0,  # School protection relative to learning elsewhere
    k=1.0,  # Risk multiplier while school skills persist
    Rsch=None,  # Risk ratio while school skills persist, if it differs from RR before eS and k
    late=1.0,  # Share of school protection kept from late_age
    late_age=15,
    c=0.0,  # Crowding-out of later learning while school skills persist
    T=None,  # Years after which protection ends
    child_norms=True,
    umul=1.0,
    nf=0.0,  # Extra QALYs from severe non-fatal sequelae
)

# Able to swim before the course, and annual probability of learning outside school.
# Rural: 200 of 7,325 pupils in grades 4-5 and 333 of 7,725 in grades 7-8 could swim 25 m and
# tread water for 30 s in three rural counties (Zhao et al., 2026, Table 3).
# Urban: 14% of 2,948 pupils in Taizhou, and later learning implied by a survey in Ningbo.
RURAL_P0 = 200 / 7325
RURAL_H = 1 - ((1 - 333 / 7725) / (1 - RURAL_P0)) ** (1 / 3)
SURVEILLANCE_URBAN = 0.30  # Urban share of the surveillance population, all relevant ages
_mix = lambda r, u, w=SURVEILLANCE_URBAN: w * u + (1 - w) * r
ABILITY = {
    "Rural": (RURAL_P0, RURAL_H),
    "Urban": (0.14, 0.013),
    "National": (_mix(RURAL_P0, 0.14), _mix(RURAL_H, 0.013)),
}

LAST = {}


def full(**kw):
    """Complete parameter set, with ability and later learning taken from the group if not given."""
    p = {**BASE, **kw}
    p0, h = ABILITY.get(p["group"], ABILITY["National"])
    if p["p0"] is None:
        p["p0"] = p0
    if p["h"] is None:
        p["h"] = h
    return p


def band(age):
    """Index of the published five-year age band."""
    return 0 if age <= 9 else 1 if age <= 14 else 2 if age <= 19 else 3


def gbd_endpoint(group):
    """GBD rates, with national rate ratios as proxies by residence."""
    if group in ("Urban", "Rural"):
        ratio = np.array(GBD_RATES) / np.array(RATES["National"])
        return np.array(RATES[group]) * ratio
    return np.array(GBD_BY_SEX.get(group, GBD_RATES))


def trend(p, age, year):
    """Multiplier on the 2021 mortality rate at a given age and calendar year."""
    if p["path"] is not None:
        return p["path"](age, year)
    a = p["apc"][band(age)]
    return (1 - a) ** (min(year, p["flat"]) - 2021) * (1 - p["post"]) ** max(0, year - p["flat"])


def retention(p):
    """Conditional school-skill retention r(t), t = 0 to H, before learning elsewhere."""
    H = p["H"]
    if p["ret"] is not None:
        r = list(p["ret"]) + [p["ret"][-1]] * (H + 1 - len(p["ret"]))
        return np.array(r[: H + 1], float)
    R = p["R10"]
    if R < 1:
        # Share unable to swim at year 10 = (1 - h_ref)^10 * (1 - R_c)
        R = max(1 - (1 - R) / (1 - p["h_ref"]) ** 10, 0.01)
    return R ** (np.arange(H + 1) / 10.0)


def paid_frac(p):
    """Fraction of enrolled pupils billed under payment per pass."""
    new = (1 - p["p0"]) * p["pas"]
    return new if p["bill"] == "nonswim" else p["p0"] + new


def cost_of(p):
    """Education payment per enrolled pupil."""
    course = p["Cenr"] if p["Cenr"] is not None else p["Cpass"] * paid_frac(p)
    return course + p["Ccap"]


def run(**kw):
    """Return incremental cost, incremental QALYs and deaths averted per enrolled pupil."""
    unknown = kw.keys() - BASE.keys()
    if unknown:
        raise TypeError(f"Unknown parameter(s): {sorted(unknown)}")
    p = full(**kw)
    g = p["group"]
    w = p["w_gbd"]
    base = np.array(p["rates"] or RATES[g], float)
    rates = (1 - w) * base + w * gbd_endpoint(g) if w else base
    sex = LT_SEX.get(g, "both")
    R = p["RR"]
    Rs0 = min((1 - (1 - (R if p["Rsch"] is None else p["Rsch"])) * p["eS"]) * p["k"], 10.0)
    r = retention(p)
    H, h, d = p["H"], p["h"], p["d"]
    new = (1 - p["p0"]) * p["pas"]
    # Order: never learned, school skill lost, school skill retained, learned elsewhere
    arms = {
        "ctl": np.array([1 - p["p0"], 0.0, 0.0, p["p0"]]),
        "int": np.array([(1 - p["p0"]) * (1 - p["pas"]), new * (1 - r[0]), new * r[0], p["p0"]]),
    }
    deaths = {a: np.zeros(H) for a in arms}
    trace = {a: [] for a in arms}
    for t in range(H):
        age = p["age0"] + t
        m = rates[band(age)] / 1e5 * p["mscale"] * trend(p, age, p["entry"] + t)
        c = arms["ctl"]
        S = (c[2] + c[3]) / c.sum()
        m_ns = m / (1 - S + S * R)
        Rs = 1 - (1 - Rs0) * p["late"] if age >= p["late_age"] else Rs0
        risk = m_ns * np.array([1.0, 1.0, Rs, R])
        keep = r[t + 1] / r[t] if r[t] > 0 else 0.0
        if p["T"] is not None and t + 1 >= p["T"]:
            keep = 0.0
        for a, s in arms.items():
            dead = s * risk
            deaths[a][t] = dead.sum()
            s = s - dead
            ln, ll, lr = s[0] * h, s[1] * h, s[2] * h * (1 - p["c"])
            lost = (s[2] - lr) * (1 - keep)
            arms[a] = np.array([s[0] - ln, s[1] - ll + lost, s[2] - lr - lost, s[3] + ln + ll + lr])
            trace[a].append(arms[a].sum() + deaths[a][: t + 1].sum())
    da = deaths["ctl"] - deaths["int"]
    if R == Rs0 == 1.0 and np.max(np.abs(da)) < 1e-15:
        da = np.zeros(H)
    LAST.update(deaths=deaths, trace=trace)
    q = sum(
        da[t] * qale_lt(p["age0"] + t + 0.5, d, sex, p["umul"], g, p["child_norms"]) / (1 + d) ** (t + 0.5)
        for t in range(H)
    )
    return cost_of(p), q * (1 + p["nf"]), da.sum()


def icer(**kw):
    """Infinity marks an undefined or dominated ratio internally."""
    c, q, _ = run(**kw)
    return c / q if q > 0 else float("inf")


def detail(**kw):
    """Cumulative deaths by arm and the mass balance of the last run."""
    c, q, dd = run(**kw)
    return dict(
        cost=c, qalys=q, averted=dd,
        control_deaths=LAST["deaths"]["ctl"].sum(), course_deaths=LAST["deaths"]["int"].sum(),
        mass_balance=LAST["trace"],
    )

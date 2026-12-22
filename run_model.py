"""Reproduce the numerical analyses for the school swimming study.

Run python run_model.py from a writable directory. The default output directory
is the folder containing this file. Use --output to change it.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from model_core import (
    ABILITY, APC, APC_CI, BASE, FORECAST, GDP, RATES, cost_of, detail, full, icer, paid_frac, retention, run,
)

BENCH = 2 * GDP
# Pupils entering grade 1 in 2023, who reach grade 4 in 2026, by school location (Ministry of Education):
# 9,473,624 of 18,778,830 were in urban districts. The rest were in towns and villages.
URBAN_SHARE = 9473624 / 18778830
URBAN_POPULATION = 0.679  # All-age urban share, 2025
SURVEILLANCE_SHARE = 0.30  # Urban share of the surveillance population
WHO_NONFATAL_RATIO = 548912 / 238643  # WHO web annex, Table W.5

# Wenshan prefecture built 107 township pools for CNY 28.27 million by the end of 2024.
POOL_COST = 28.27e6 / 107
POOL_LIFE = 8
POOL_PUPILS = 200
POOL_ANNUAL = POOL_COST * BASE["d"] / (1 - (1 + BASE["d"]) ** -POOL_LIFE)
POOL_PER_PUPIL = 200.0  # Annual cost divided by 200 pupils, rounded

# Reported falls: child drowning rate 2021-2022, then pupil deaths in 2023 and 2024.
OFFICIAL = (3.04 / 3.29) * (1 - 0.26) * (1 - 0.09)


def official_path(age, year):
    """Reported falls to 2024 at school ages, then the forecast fall. From 18, the reference path."""
    if age <= 17:
        return OFFICIAL * (1 - FORECAST) ** max(0, year - 2024)
    return (1 - APC[2]) ** 5 * (1 - FORECAST) ** max(0, year - 2026)


def shaanxi_path(age, year):
    """Pupil drowning deaths 61.3% lower in 2025 than in 2021, as reported in Shaanxi, then the forecast fall."""
    return (1 - 0.613) * (1 - FORECAST) ** max(0, year - 2025)


def case_control(p0, OR, k=2):
    """Cases needed for an unmatched study with k controls per case, 80% power and a two-sided 5% test."""
    p1 = p0 * OR / (1 - p0 + p0 * OR)
    pb = (p1 + k * p0) / (1 + k)
    a = 1.959964 * math.sqrt((1 + 1 / k) * pb * (1 - pb))
    b = 0.841621 * math.sqrt(p1 * (1 - p1) + p0 * (1 - p0) / k)
    return (a + b) ** 2 / (p1 - p0) ** 2


PATHS = {
    "held_2021": dict(apc=(0.0,) * 4, post=0.0),
    "constant": dict(post=0.0),
    "reference": {},
    "official": dict(path=official_path),
    "continued": dict(flat=2100),
}
GROUPS = {
    "Rural": dict(group="Rural"),
    "Urban": dict(group="Urban"),
    "Boys": dict(group="Boys", R10=0.944),
    "Girls": dict(group="Girls", R10=0.823),
}


def combined(w, **kw):
    """Cost, QALYs, deaths averted and control deaths per pupil when a share w of pupils is urban."""
    u, r = detail(group="Urban", **kw), detail(group="Rural", **kw)
    return tuple(w * u[k] + (1 - w) * r[k] for k in ("cost", "qalys", "averted", "control_deaths"))


def combined_icer(w, **kw):
    c, q, _, _ = combined(w, **kw)
    return c / q if q > 0 else math.inf


def combined_summary(w, **kw):
    c, q, d, cd = combined(w, **kw)
    pf = w * paid_frac(full(group="Urban", **kw)) + (1 - w) * paid_frac(full(group="Rural", **kw))
    return dict(
        ICER=c / q, cost=c, QALYs=q, deaths_averted_per_100000=d * 1e5, control_deaths_per_100000=cd * 1e5,
        max_RR=solve(lambda x: BENCH - combined_icer(w, RR=x, **kw), 0.001, 0.98),
        max_price_per_pass={f"{m}x": m * GDP * q / pf for m in (1, 2, 3)},
    )


def summ(**kw):
    c, q, d = run(**kw)
    p = full(**kw)
    x = detail(**kw)
    pf = paid_frac(p)
    return dict(
        ICER=c / q if q > 0 else None,
        GDP_multiple=c / q / GDP if q > 0 else None,
        cost=c,
        QALYs=q,
        deaths_averted_per_100000=d * 1e5,
        control_deaths_per_100000=x["control_deaths"] * 1e5,
        course_deaths_per_100000=x["course_deaths"] * 1e5,
        NMB=BENCH * q - c,
        max_price_per_pass={
            f"{m}x": (m * GDP * q - p["Ccap"]) / pf if p["Cenr"] is None else None for m in (1, 2, 3)
        },
        max_extra_cost_per_pupil={f"{m}x": m * GDP * q - c for m in (1, 2, 3)},
    )


def solve(f, lo, hi):
    """Root of a monotone function on [lo, hi]. None if the sign does not change."""
    a, b = f(lo), f(hi)
    if a == 0:
        return lo
    if a * b > 0:
        return None
    for _ in range(70):
        mid = (lo + hi) / 2
        if f(mid) * a > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def nmb(m=2, **kw):
    c, q, _ = run(**kw)
    return m * GDP * q - c


def conditions(m=2, **kw):
    """Largest or smallest value of each input at which net benefit is zero, others fixed."""
    ref = nmb(m, **kw)
    q_ok = ref >= 0
    out = dict(met_at_reference=q_ok, NMB=ref)
    out["max_RR"] = solve(lambda r: nmb(m, RR=r, **kw), 0.001, 0.999)
    out["max_school_RR"] = solve(lambda x: nmb(m, Rsch=x, **kw), 0.0, 0.999)
    out["min_late_protection"] = solve(lambda x: nmb(m, late=x, **kw), 0.0, 1.0)
    c, q, _ = run(**kw)
    p = full(**kw)
    out["max_price_per_pass"] = (m * GDP * q - p["Ccap"]) / paid_frac(p)
    out["max_payment_per_pupil"] = m * GDP * q - p["Ccap"]
    out["max_extra_cost"] = m * GDP * q - c
    s = solve(lambda x: nmb(m, mscale=x, **kw), 0.05, 20.0)
    out["min_mortality_multiplier"] = s
    out["min_control_deaths_per_100000"] = (
        detail(mscale=s, **kw)["control_deaths"] * 1e5 if s else None
    )
    out["max_prior_swimmers"] = solve(lambda x: nmb(m, p0=x, **kw), 0.0, 0.99)
    out["min_beginner_pass"] = solve(lambda x: nmb(m, pas=x, **kw), 0.01, 1.0)
    out["max_annual_decline_after_2026"] = solve(lambda x: nmb(m, post=x, **kw), 0.0, 0.5)
    out["min_year10_ability"] = solve(lambda x: nmb(m, R10=x, **kw), 0.27, 0.999)
    out["max_risk_multiplier"] = solve(lambda x: nmb(m, k=x, **kw), 1.0, 5.0)
    return out


def beta(rng, mean, sd, n):
    v = mean * (1 - mean) / sd**2 - 1
    return rng.beta(mean * v, (1 - mean) * v, n)


LN_SD = (math.log(0.862) - math.log(0.141)) / (2 * 1.96)


# Standard deviation of the share able to swim before the course.
P0_SD = {"Rural": 0.02, "Urban": 0.06}
# Annual fall after 2026: centred on the forecast, or up to the 2013-2021 fall at ages 10-14.
POST_MAX = {False: 2 * FORECAST, True: APC[1]}


# Structural uncertainties added in the extended analysis.
EXTRA = ("risk_ratio", "school_protection", "after_15", "compensation", "crowding_out", "decline")


def psa(kw, extra=(), seed=20261222, N=10000, p0_sd=None):
    """Monte Carlo analysis. Each input has its own random stream, so groups and analyses share draws."""
    st = [np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(13)]
    mu = math.log(BASE["RR"])
    z = st[0].normal(0, 1, N)
    sd = (math.log(1.3) - mu) / 1.96 if "risk_ratio" in extra else LN_SD
    g0 = full(**kw)
    dr = dict(
        RR=np.exp(mu + sd * z),
        pas=beta(st[1], 0.75, 0.10, N),
        p0=beta(st[2], g0["p0"], p0_sd or P0_SD.get(g0["group"], 0.03), N),
        R10=beta(st[3], g0["R10"], 0.05, N),
        umul=st[4].uniform(0.95, 1.02, N),
        h=beta(st[5], g0["h"], g0["h"] / 2, N),
        Cpass=st[6].gamma((497 / 150) ** 2, 150**2 / 497, N),
        post=st[7].uniform(0.0, 1.0, N) * POST_MAX["decline" in extra],
    )
    apc = np.column_stack(
        [st[8].normal(APC[i], (APC_CI[i][1] - APC_CI[i][0]) / 3.92, N) for i in range(3)]
    )
    structural = dict(
        eS=st[9].uniform(0.5, 1.0, N), k=st[10].uniform(1.0, 1.5, N),
        c=st[11].uniform(0.0, 1.0, N), late=st[12].uniform(0.5, 1.0, N),
    )
    for name, key in (("school_protection", "eS"), ("compensation", "k"), ("crowding_out", "c"), ("after_15", "late")):
        if name in extra:
            dr[key] = structural[key]
    cost, qal = np.empty(N), np.empty(N)
    for i in range(N):
        a = apc[i]
        x = {k: float(v[i]) for k, v in dr.items()}
        cost[i], qal[i], _ = run(**{**kw, **x, "apc": (a[0], a[1], a[2], a[2])})
    dr["trend_10_14"] = apc[:, 1]
    dr["school_RR"] = np.minimum((1 - (1 - dr["RR"]) * dr.get("eS", 1.0)) * dr.get("k", 1.0), 10)
    return summarise(cost, qal, dr), cost, qal, dr


def summarise(cost, qal, dr):
    """Net benefit, probability and value of information from simulated costs and QALYs."""
    res = dict(
        share_nonpositive_QALYs=float((qal <= 0).mean()),
        mean_cost=float(cost.mean()),
        mean_QALYs=float(qal.mean()),
        mean_cost_over_mean_QALYs=float(cost.mean() / qal.mean()),
        benefit={},
    )
    for name, key in (("RR_interval", "RR"), ("price_interval", "Cpass"), ("p0_interval", "p0"), ("R10_interval", "R10")):
        res[name] = [float(np.percentile(dr[key], q)) for q in (2.5, 97.5)]

    def evppi(x, nb):
        edges = np.quantile(x, np.linspace(0, 1, 51))
        idx = np.clip(np.digitize(x, edges[1:-1]), 0, 49)
        cm = np.array([nb[idx == j].mean() for j in range(50)])
        return max(0.0, float(np.maximum(cm[idx], 0).mean() - max(nb.mean(), 0)))

    for m in (1, 2, 3):
        nb = qal * m * GDP - cost
        res["benefit"][f"{m}x"] = dict(
            mean=float(nb.mean()),
            interval=[float(np.percentile(nb, q)) for q in (2.5, 97.5)],
            probability=float((nb > 0).mean()),
            EVPI=float(np.maximum(nb, 0).mean() - max(nb.mean(), 0)),
            EVPPI={k: evppi(dr[k], nb) for k in ("school_RR", "Cpass", "post")},
        )
    return res


def margins(years, growth=0.0):
    """Net benefit per rural pupil for cohorts entering in 2026 and later, at the benchmark."""
    out = []
    for i in range(years):
        c, q, _ = run(group="Rural", entry=2026 + i)
        out.append(BENCH * (1 + growth) ** i * q - c)
    return out


def min_pupils(cost, life, fixed=0.0, growth=0.0, surplus=0.0):
    """Pupils a year at which the discounted net benefits of successive cohorts repay a pool.

    Teaching stops once a year's net benefit no longer covers the fixed running cost.
    The surplus is the yearly income from other users of the pool after their own costs."""
    m = margins(life, growth)
    cost = cost - sum(surplus / 1.045 ** (i + 1) for i in range(life))
    if cost <= 0:
        return 0.0
    f = lambda n: sum(max(n * x - fixed, 0.0) / 1.045 ** (i + 1) for i, x in enumerate(m)) - cost
    return solve(f, 1.0, 1e6)


def analyse():
    OUT = {"parameters": dict(
        trend_multiplier_2026=[(1 - a) ** 5 for a in APC], forecast_decline=FORECAST,
        official_multiplier=OFFICIAL, pool_cost=POOL_COST, pool_annual_cost=POOL_ANNUAL,
        pool_cost_per_pupil_at_200=POOL_ANNUAL / POOL_PUPILS, conditional_retention=float(retention(BASE)[10]),
        class_pass={g: paid_frac(full(group=g)) for g in ABILITY},
        cost_per_pupil={g: cost_of(full(group=g)) for g in ABILITY},
        able_before={g: v[0] for g, v in ABILITY.items()}, outside_learning={g: v[1] for g, v in ABILITY.items()},
        outside_learning_calibration=1 - (0.8015 / 0.86) ** (1 / 5.54),
        urban_share=URBAN_SHARE, urban_population=URBAN_POPULATION,
    )}
    # 1. Settings by mortality trajectory
    OUT["trajectories"] = {
        g: {n: {**summ(**kw, **x), "max_RR": solve(lambda r: nmb(2, RR=r, **kw, **x), 0.001, 0.999)}
            for n, x in PATHS.items()}
        for g, kw in GROUPS.items()
    }
    # Combined results by urban share of pupils, and the share at which the benchmark is just met
    SHARES = {"30": SURVEILLANCE_SHARE, "50": URBAN_SHARE, "68": URBAN_POPULATION}
    OUT["combined"] = {k: {n: combined_summary(w, **x) for n, x in PATHS.items()} for k, w in SHARES.items()}
    OUT["combined_break_even_share"] = {
        n: solve(lambda w: BENCH - combined_icer(w, **x), 0.0, 1.0) for n, x in PATHS.items()}
    # 2. Break-even conditions
    SET = {
        "Rural, existing pool": GROUPS["Rural"],
        "Rural, new pool": {**GROUPS["Rural"], "Ccap": POOL_PER_PUPIL},
        "Urban, existing pool": GROUPS["Urban"],
    }
    OUT["conditions"] = {f"{m}x": {n: conditions(m, **kw) for n, kw in SET.items()} for m in (1, 2, 3)}
    OUT["conditions_continued_trend"] = {n: conditions(2, **{**kw, "flat": 2100}) for n, kw in SET.items()}
    r = OUT["conditions"]["2x"]["Rural, existing pool"]["max_extra_cost"]
    # Drowning risk and risk ratio that together meet the benchmark, rural inputs
    ref = OUT["trajectories"]["Rural"]["reference"]
    OUT["joint"] = {}
    for d_ in (25, 29, 32, ref["control_deaths_per_100000"], 40, 45, 50, 60):
        s_ = solve(lambda x: detail(group="Rural", mscale=x)["control_deaths"] * 1e5 - d_, 0.05, 20.0)
        OUT["joint"][f"{d_:.1f}"] = {
            str(pay): solve(lambda x: nmb(2, group="Rural", mscale=s_, RR=x, Cenr=float(pay)), 0.001, 0.999)
            for pay in (300, ref["cost"], 500)}
        OUT["joint"][f"{d_:.1f}"]["ICER at 0.45"] = icer(group="Rural", mscale=s_, RR=0.45)
    # Who gains when: share of the rural benefit at ages 15-22
    y = run(group="Rural")
    short = run(group="Rural", H=6)
    OUT["benefit_from_15"] = dict(deaths=1 - short[2] / y[2], QALYs=1 - short[1] / y[1])
    OUT["cost_per_death_averted"] = {g_: run(group=g_)[0] / run(group=g_)[2] for g_ in ("Rural", "Urban")}

    POOLS = [
        ("Madong township, 25 village pools", 1.64e6 / 25),
        ("Dawan township, 17 village pools", (1.5307e6 + 0.43e6 + 0.40e6) / 17),
        ("Wenshan prefecture, 107 township pools", POOL_COST),
        ("Lianjiang, 21 township pools, lower bound", 20e6 / 21),
        ("Hainan, 350 school pools", 1.3e9 / 350),
        ("Frame pool, midpoint of CNY 75,000 to 120,000", 97500.0),
        ("Steel-panel pool, midpoint of CNY 650,000 to 800,000", 725000.0),
    ]
    LIVES = (8, 15)
    OUT["pool_types"] = [
        dict(name=n_, investment=c_, by_life={str(l_): min_pupils(c_, l_) for l_ in LIVES}) for n_, c_ in POOLS
    ]
    m15 = margins(15)
    OUT["pool"] = dict(
        rural_max_extra_cost=r, margins=m15, years_with_positive_margin=int(sum(x > 0 for x in m15)),
        min_pupils={str(l_): min_pupils(POOL_COST, l_) for l_ in LIVES},
        with_running_costs={str(l_): min_pupils(POOL_COST, l_, fixed=50000.0) for l_ in LIVES},
        benchmark_rising_2pc={str(l_): min_pupils(POOL_COST, l_, growth=0.02) for l_ in LIVES},
        with_other_users={str(y_): {str(l_): min_pupils(POOL_COST, l_, surplus=float(y_)) for l_ in LIVES}
                          for y_ in (10000, 20000, 30000)},
        steel_with_running_costs=min_pupils(725000.0, 15, fixed=75000.0),
        first_cohort_only={str(l_): POOL_COST * 0.045 / (1 - 1.045**-l_) / r for l_ in LIVES},
    )
    coh = [run(group="Rural", entry=2026 + i)[:2] for i in range(8)]
    disc = [1.045 ** -(i + 1) for i in range(8)]
    OUT["pool"]["programme_ICER"] = {
        str(n): (POOL_COST + n * sum(c_ * v for (c_, _), v in zip(coh, disc))) / (n * sum(q_ * v for (_, q_), v in zip(coh, disc)))
        for n in (200, 400, 600, 800)}
    OUT["pool_lease"] = dict(name="Baisha school, lease", annual=60000.0, min_pupils=60000.0 / r)
    # Full classes needed for the minimum number of pupils: 20 lessons each, 40 pupils per class.
    OUT["pool_lessons"] = dict(life_8=OUT["pool"]["min_pupils"]["8"] * 20 / 40, Puzhehei_places_per_semester=74 * 40 / 20)
    # The rural risk condition as a 2026 mortality rate at ages 10-14, for comparison with local data.
    rate26 = {g: RATES[g][1] * (1 - APC[1]) ** 5 for g in ("Rural", "Urban")}
    rc = OUT["conditions"]["2x"]["Rural, existing pool"]["min_control_deaths_per_100000"]
    scale = rc / OUT["trajectories"]["Rural"]["reference"]["control_deaths_per_100000"]
    OUT["rate_10_14_in_2026"] = dict(projected=rate26, rural_threshold=rate26["Rural"] * scale)
    OUT["case_control"] = {
        f"{p_:.2f}": {f"{o}": {str(k_): case_control(p_, o, k_) for k_ in (2, 4)} for o in (0.348, 0.5)}
        for p_ in (0.04, 0.14, 0.20, 0.30)
    }
    # Share of comparable children able to swim that a given risk ratio would imply, if the
    # 26.9% of children who drowned in Zhejiang and were not recorded as unable to swim all could.
    able = 1 - 0.7309
    odds = able / (1 - able)
    OUT["zhejiang"] = dict(
        implied_ability={str(x): (odds / x) / (1 + odds / x) for x in (0.348, 0.5, 1.0)},
        implied_RR={str(x): odds / (x / (1 - x)) for x in (0.14, 0.20)},
    )
    # The same comparison for other series, by definition of ability among children who drowned.
    def implied(p_):
        return {str(x): (p_ / (1 - p_)) / (x / (1 - x)) for x in (0.14, 0.20)}

    OUT["ability_screen"] = {
        "Xiamen, some ability, 13 of 54": implied(13 / 54),
        "Chongqing, skilled, 4.26%": implied(0.0426),
        "Guangxi, 25 m or more, 2 of 133": implied(2 / 133),
        "Xiamen, proficient, 0 of 54, exact upper limit": implied(1 - 0.025 ** (1 / 54)),
    }
    # Xinyu: every grade-4 cohort since 2020, CNY 500 per rural and 400 per urban pupil,
    # and 91.16% of trained pupils passing a 15 m test in 2022.
    OUT["xinyu"] = {}
    for g_, pay in (("Rural", 500.0), ("Urban", 400.0)):
        p0_ = ABILITY[g_][0]
        ps = (0.9116 - p0_) / (1 - p0_)
        OUT["xinyu"][g_] = dict(
            beginner_pass=ps,
            ICER_payment=icer(group=g_, Cenr=pay),
            ICER_payment_and_pass=icer(group=g_, Cenr=pay, pas=ps),
            max_payment=2 * GDP * run(group=g_, Cenr=pay, pas=ps)[1],
            max_RR=solve(lambda x: nmb(2, group=g_, Cenr=pay, pas=ps, RR=x), 0.001, 0.999),
        )
    # A consistent 25 m definition: ability, later learning and risk ratio all refer to 25 m.
    OUT["definition_25m"] = {"Rural": icer(group="Rural", RR=1 / 2.7)}
    # Lowest pass rate that meets the benchmark, by basis of payment
    OUT["payment_design"] = {
        "per_pass_497": solve(lambda x: nmb(2, group="Rural", pas=x), 0.01, 1.0),
        "per_enrolled_same_payment": solve(lambda x: nmb(2, group="Rural", pas=x, Cenr=ref["cost"]), 0.01, 1.0),
        "per_enrolled_500": solve(lambda x: nmb(2, group="Rural", pas=x, Cenr=500.0), 0.01, 1.0),
    }
    # 3. Threshold map: largest risk ratio by baseline risk and payment per pupil
    grid = np.linspace(0.2, 2.6, 49)
    OUT["map"] = dict(
        control_deaths=[detail(group="Rural", mscale=float(s))["control_deaths"] * 1e5 for s in grid],
        curves={
            str(c): [solve(lambda x: nmb(2, group="Rural", RR=x, mscale=float(s), Cenr=float(c)), 0.001, 0.999) for s in grid]
            for c in (300, 376, 576)
        },
        settings={g: detail(**kw)["control_deaths"] * 1e5 for g, kw in GROUPS.items() if g in ("Rural", "Urban")},
    )
    # 4. Scenarios, for rural pupils with existing pools and nationally
    DUTCH = [1.0, 0.56**0.5, 0.56]
    SC = [
        ("Reference case", {}),
        ("Risk ratio 0.365, non-fatal drowning, Guangdong", dict(RR=1 / 2.74)),
        ("Risk ratio 0.370, three-country estimate", dict(RR=1 / 2.7)),
        ("Risk ratio 0.141, lower Guangxi limit", dict(RR=0.141)),
        ("Risk ratio 0.862, upper Guangxi limit", dict(RR=0.862)),
        ("Risk ratio 0.072, SwimSafe cohort", dict(RR=0.072)),
        ("No protection (risk ratio 1.0)", dict(RR=1.0)),
        ("Swimmers at higher risk (risk ratio 1.2)", dict(RR=1.2)),
        ("School protection 75% of outside learning", dict(eS=0.75)),
        ("School protection 50% of outside learning", dict(eS=0.50)),
        ("75% of school protection kept from age 15", dict(late=0.75)),
        ("50% of school protection kept from age 15", dict(late=0.50)),
        ("No school protection from age 15", dict(late=0.0)),
        ("No school protection from age 18", dict(late=0.0, late_age=18)),
        ("Risk multiplier after passing 1.2", dict(k=1.2)),
        ("Risk multiplier after passing 1.5", dict(k=1.5)),
        ("Full crowding-out of later learning", dict(c=1.0)),
        ("Protection lasts 5 years", dict(T=5)),
        ("Rapid skill decay, 56% from year 2", dict(ret=DUTCH)),
        ("Prior swimmers 14%, outside learning 1.3% a year", dict(p0=0.14, h=0.013)),
        ("Prior swimmers 20%, outside learning 3% a year", dict(p0=0.20, h=0.03)),
        ("Prior swimmers 30%, outside learning 3% a year", dict(p0=0.30, h=0.03)),
        ("Prior swimmers 37%, outside learning 3% a year", dict(p0=0.37, h=0.03)),
        ("Prior swimmers 14%, outside learning 1.3% a year, risk ratio 0.5", dict(p0=0.14, h=0.013, RR=0.5)),
        ("Prior swimmers 30%, outside learning 3% a year, risk ratio 0.5", dict(p0=0.30, h=0.03, RR=0.5)),
        ("Able to swim and float at year 10, 84.2%", dict(R10=0.842)),
        ("Beginner pass rate 16%, Kerala pilot", dict(pas=0.159)),
        ("Beginner pass rate 24%, Croatia", dict(pas=0.24)),
        ("Beginner pass rate 60%", dict(pas=0.60)),
        ("Beginner pass rate 79%, Hainan", dict(pas=0.79)),
        ("Beginner pass rate 94%", dict(pas=0.94)),
        ("CNY 295 per enrolled pupil, Yichun", dict(Cenr=295.0)),
        ("CNY 300 per enrolled pupil, Lianjiang, 10 lessons", dict(Cenr=300.0)),
        ("CNY 350 per enrolled pupil, Yanshan", dict(Cenr=350.0)),
        ("CNY 420 per enrolled pupil, Huichang", dict(Cenr=420.0)),
        ("CNY 488 per enrolled pupil, Haikou school", dict(Cenr=488.0)),
        ("CNY 500 per enrolled pupil, Xinyu rural and Ganyu", dict(Cenr=500.0)),
        ("CNY 600 per enrolled pupil, Lianjiang cost, 20 lessons", dict(Cenr=600.0)),
        ("CNY 613 per enrolled pupil, Shanghai", dict(Cenr=613.0)),
        ("CNY 730 per enrolled pupil, Lianjiang fee, 2021", dict(Cenr=730.0)),
        ("CNY 1,000 per enrolled pupil, Shaoxing, public share", dict(Cenr=1000.0)),
        ("CNY 1,400 per enrolled pupil, Shaoxing", dict(Cenr=1400.0)),
        ("Prior swimmers tested but not billed", dict(bill="nonswim")),
        ("GBD 2021 mortality rates", dict(w_gbd=1.0)),
        ("2021 mortality held constant", PATHS["held_2021"]),
        ("Mortality constant after 2026", PATHS["constant"]),
        ("Reported falls to 2024, then 2.1% a year", PATHS["official"]),
        ("61% fall by 2025 (Shaanxi), then 2.1% a year", dict(path=shaanxi_path)),
        ("2013–2021 falls continued throughout", PATHS["continued"]),
        ("Severe non-fatal sequelae included", dict(nf=WHO_NONFATAL_RATIO * 0.18 * 0.247)),
        ("Follow-up through age 18", dict(H=10)),
        ("Follow-up through age 29", dict(H=21)),
        ("Discount rate 0%", dict(d=0.0)),
        ("Discount rate 3%", dict(d=0.03)),
        ("Discount rate 5%", dict(d=0.05)),
    ]
    finite = lambda v: None if v == math.inf else v
    OUT["scenarios"] = {
        n: {**{g: dict(ICER=finite(icer(**GROUPS[g], **kw)), deaths_averted_per_100000=run(**GROUPS[g], **kw)[2] * 1e5)
               for g in ("Rural", "Urban")},
            "Combined": dict(ICER=finite(combined_icer(URBAN_SHARE, **kw)),
                             deaths_averted_per_100000=combined(URBAN_SHARE, **kw)[2] * 1e5)}
        for n, kw in SC
    }
    OUT["version_13_inputs"] = icer(RR=1 / 2.74, p0=0.2, h=0.03, apc=(0.0,) * 4, post=0.0)
    # 5. One-way ranges, rural pupils with existing pools
    OW = [
        ("Risk ratio, swimmers v non-swimmers (0.141–0.862)", "RR", 0.141, 0.862),
        ("Payment per enrolled pupil (CNY 295–1,400)", "Cenr", 295.0, 1400.0),
        ("School protection relative to outside (1.0–0.5)", "eS", 1.0, 0.5),
        ("School protection kept from age 15 (100–0%)", "late", 1.0, 0.0),
        ("Extra pool cost per pupil (CNY 0–400)", "Ccap", 0.0, 400.0),
        ("Discount rate (0–5%)", "d", 0.0, 0.05),
        ("Beginner pass rate (94–16%)", "pas", 0.94, 0.159),
        ("Mortality path (2021 rates to continued falls)", None, None, None),
        ("Mortality source (GBD to 0.85 × surveillance)", "src", None, None),
        ("Risk multiplier after passing (1.0–1.5)", "k", 1.0, 1.5),
        ("Able to swim 25 m at year 10 (94.4–60.6%)", "R10", 0.944, 0.606),
        ("Able to swim before the course (0–40%)", "p0", 0.0, 0.40),
        ("Outside learning (0–6% a year)", "h", 0.0, 0.06),
        ("Crowding-out of later learning (0–1)", "c", 0.0, 1.0),
    ]
    ow = {}
    R = dict(group="Rural")
    for name, key, lo, hi in OW:
        if key is None:
            a, b = icer(**R, **PATHS["held_2021"]), icer(**R, **PATHS["continued"])
        elif key == "src":
            a, b = icer(**R, w_gbd=1.0), icer(**R, mscale=0.85)
        else:
            a, b = icer(**R, **{key: lo}), icer(**R, **{key: hi})
        ow[name] = dict(low=min(a, b), high=max(a, b))
    OUT["one_way_rural"] = ow
    # 6. Probabilistic analyses
    ARR = {}
    lams = np.arange(0, 600001, 5000)
    ARR["lams"] = lams
    OUT["psa"] = {}
    sim = {}
    for g, ext in (("Rural", False), ("Rural", True), ("Urban", False), ("Urban", True), ("Boys", False), ("Girls", False)):
        key = f"{g}_{'extended' if ext else 'primary'}"
        OUT["psa"][key], c, q, dr = psa(GROUPS[g], EXTRA if ext else ())
        sim[key] = (c, q, dr)
    for ext in ("primary", "extended"):  # Same draws in both groups, so results can be combined pupil by pupil
        (cu, qu, _), (cr, qr, dr) = sim[f"Urban_{ext}"], sim[f"Rural_{ext}"]
        c, q = URBAN_SHARE * cu + (1 - URBAN_SHARE) * cr, URBAN_SHARE * qu + (1 - URBAN_SHARE) * qr
        OUT["psa"][f"Combined_{ext}"] = summarise(c, q, dr)
        sim[f"Combined_{ext}"] = (c, q, dr)
    for key, (c, q, _) in sim.items():
        ARR[key + "_cost"], ARR[key + "_qaly"] = c, q
        ARR[key + "_ceac"] = np.array([(q * L - c > 0).mean() for L in lams])
    c, q = psa({**GROUPS["Rural"], "Ccap": POOL_PER_PUPIL})[1:3]
    OUT["psa_rural_new_pool_probability_2x"] = float((q * BENCH - c > 0).mean())
    # Structural uncertainties added one at a time, rural pupils
    OUT["psa_steps"] = {}
    for name in EXTRA:
        x = psa(GROUPS["Rural"], (name,))[0]["benefit"]["2x"]
        OUT["psa_steps"][name] = dict(probability=x["probability"], mean=x["mean"])
    # Rural pupils with the urban values for prior ability and later learning
    OUT["psa_rural_urban_ability_probability_2x"] = {}
    for ext in (False, True):
        c, q = psa({**GROUPS["Rural"], "p0": 0.14, "h": 0.013}, EXTRA if ext else (), p0_sd=0.06)[1:3]
        OUT["psa_rural_urban_ability_probability_2x"]["extended" if ext else "primary"] = float((q * BENCH - c > 0).mean())
    # 7. Budget, 2026-2030. Grade-4 cohorts in units of 10,000 pupils.
    COH = {2026: 1877.88, 2027: 1616.63, 2028: 1461.74,
           2029: 1465 / 3 + 1200 * 2 / 3, 2030: 1200 / 3 + 1062 * 2 / 3}
    n = np.array(list(COH.values())) * 1e4
    ramp = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    unit_r, unit_u = cost_of(full(group="Rural")), cost_of(full(group="Urban"))
    rs = 1 - URBAN_SHARE
    # Deaths averted per pupil fall from one cohort to the next, because mortality falls
    dr, du = (np.array([run(group=g, entry=y)[2] for y in COH]) for g in ("Rural", "Urban"))
    unit = rs * unit_r + (1 - rs) * unit_u
    cr, cu = unit_r + POOL_PER_PUPIL, unit_u
    places = n * ramp
    rnd_r = places * rs
    caps = rnd_r * cr + (places - rnd_r) * cu
    first = np.minimum(n * rs, places)
    cap_r = np.minimum(n * rs, caps / cr)
    cap_u = np.clip((caps - cr * cap_r) / cu, 0, None)

    def s(r_, u_):
        return dict(pupils=float((r_ + u_).sum()), deaths=float((r_ * dr + u_ * du).sum()),
                    spend_bn=float((r_ * cr + u_ * cu).sum() / 1e9))

    A, B, C = s(rnd_r, places - rnd_r), s(first, places - first), s(cap_r, cap_u)
    OUT["budget"] = dict(
        cohorts={str(y): v * 1e4 for y, v in COH.items()},
        pupils=float(n.sum()), full_bn=float(n.sum() * unit / 1e9),
        annual_full_bn={str(y): float(v * unit / 1e9) for y, v in zip(COH, n)},
        full_not_billing_prior_bn=float(n.sum() * (rs * cost_of(full(group="Rural", bill="nonswim"))
                                                   + (1 - rs) * cost_of(full(group="Urban", bill="nonswim"))) / 1e9),
        rural_only_bn=float(n.sum() * rs * unit_r / 1e9),
        rural_only_with_pool_bn=float(n.sum() * rs * cr / 1e9),
        rural_deaths_averted=float((n * rs * dr).sum()), urban_deaths_averted=float((n * (1 - rs) * du).sum()),
        phased=dict(random=A, rural_first_same_places=B, rural_first_same_spend=C,
                    gain_same_places=B["deaths"] / A["deaths"] - 1, gain_same_spend=C["deaths"] / A["deaths"] - 1),
        break_even_extra_rural_cost=float(unit_u * (n * dr).sum() / (n * du).sum() - unit_r),
        cost_per_death_averted_million=float((n.sum() * unit) / (n * (rs * dr + (1 - rs) * du)).sum() / 1e6),
    )
    # 8. WHO investment-case inputs, applied to all pupils (combined result)
    W = 16.66 * 6.8974 * 1.009 * 1.020 * 1.002 * 1.002 * 1.000
    steps = [("Reference case", {}), (f"WHO unit cost (CNY {W:.0f})", dict(Cenr=W)),
             ("+ WHO relative risk (0.072)", dict(Cenr=W, RR=0.072)),
             ("+ no prior swimmers, failures, decay or outside learning",
              dict(Cenr=W, RR=0.072, p0=0.0, pas=1.0, R10=1.0, h=0.0)),
             ("+ 2021 mortality held constant",
              dict(Cenr=W, RR=0.072, p0=0.0, pas=1.0, R10=1.0, h=0.0, **PATHS["held_2021"])),
             ("+ 3% discount rate",
              dict(Cenr=W, RR=0.072, p0=0.0, pas=1.0, R10=1.0, h=0.0, d=0.03, **PATHS["held_2021"]))]
    OUT["WHO_steps"] = [dict(step=a, ICER=combined_icer(URBAN_SHARE, **b)) for a, b in steps]
    # 9. Study size for a cohort of rural children aged 10-14
    p1 = 5 * RATES["Rural"][1] * (1 - APC[1]) ** 5 / 1e5
    p2 = p1 / 2
    OUT["cohort_per_arm"] = (1.959964 + 0.841621) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2
    OUT["cohort_five_year_risk_per_100000"] = p1 * 1e5
    return OUT, ARR


def exportable(x):
    if isinstance(x, dict):
        return {str(k): exportable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [exportable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return None if math.isinf(x) else float(x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    out = ap.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    res, arr = analyse()
    (out / "results.json").write_text(json.dumps(exportable(res), indent=1, allow_nan=False), encoding="utf-8")
    np.savez_compressed(out / "psa.npz", **arr)
    print(f"Rural reference ICER: CNY {res['trajectories']['Rural']['reference']['ICER']:,.2f} per QALY")
    print(f"Wrote results.json and psa.npz in {out}")


if __name__ == "__main__":
    main()

"""Verification of the school swimming model. Run python tests.py."""

import math

import numpy as np

import run_model as rm
from model_core import APC, BASE, FORECAST, GDP, RATES, cost_of, detail, full, icer, qale_lt, retention, run, trend, util

n_checks = 0


def check(name, ok):
    global n_checks
    if not ok:
        raise AssertionError(name)
    n_checks += 1
    print("PASS  " + name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


# 1. Cohort accounting
for kw in ({}, dict(group="Rural"), dict(RR=0.072, R10=0.606), dict(H=16), dict(c=0.5, eS=0.6, k=1.3),
           dict(T=5), dict(ret=[1.0, 0.75, 0.56]), dict(post=0.05, group="Urban")):
    d = detail(**kw)
    check(f"mass conserved under {kw}", max(abs(x - 1) for a in d["mass_balance"].values() for x in a) < 1e-12)
    check(f"deaths averted equal the arm difference under {kw}",
          close(d["control_deaths"] - d["course_deaths"], d["averted"], 1e-12))
# 2. Limiting cases
check("no benefit when swimmers and non-swimmers share the same risk", abs(run(RR=1.0)[1]) < 1e-15)
check("excess deaths when swimmers are at higher risk", run(RR=1.2)[2] < 0)
for kw in ({}, dict(group="Rural"), dict(T=5), dict(ret=[1.0, 0.75, 0.56])):
    check(f"no benefit without school protection under {kw}", abs(run(eS=0.0, **kw)[1]) < 1e-15)
check("no benefit when no beginner passes", abs(run(pas=0.0)[1]) < 1e-15)
# 3. Payments
check("urban reference payment is 497 x 0.785", close(cost_of(full(group="Urban")), 497 * 0.785))
check("rural payment uses the rural share able to swim",
      close(cost_of(full(group="Rural")), 497 * (200 / 7325 + (1 - 200 / 7325) * 0.75)))
check("rural later learning links grades 4-5 to grades 7-8",
      close(1 - (1 - 200 / 7325) * (1 - full(group="Rural")["h"]) ** 3, 333 / 7725))
check("national ability lies between rural and urban",
      full(group="Rural")["p0"] < full()["p0"] < full(group="Urban")["p0"])
check("given values replace the group values", full(group="Rural", p0=0.3, h=0.02)["p0"] == 0.3)
check("ICER does not depend on the pass rate when prior swimmers are not billed",
      close(icer(bill="nonswim", pas=0.6), icer(bill="nonswim", pas=0.95)))
check("pool cost adds to the payment", close(cost_of(full(Ccap=200.0)) - cost_of(full()), 200.0))
# 4. Mortality paths
check("rates unchanged in 2021", all(trend(BASE, a, 2021) == 1 for a in (9, 12, 17, 21)))
check("2026 multiplier at ages 10-14", close(trend(BASE, 12, 2026), (1 - APC[1]) ** 5))
check("no change after 2026 on the constant path", trend({**BASE, "post": 0.0}, 12, 2040) == trend(BASE, 12, 2026))
check("forecast fall after 2026", close(trend(BASE, 12, 2028) / trend(BASE, 12, 2026), (1 - FORECAST) ** 2))
check("reported path follows the forecast after 2024", close(rm.official_path(12, 2030) / rm.OFFICIAL, (1 - FORECAST) ** 6))
check("control mortality reproduces the surveillance rate",
      close(detail(apc=(0,) * 4, post=0.0, H=1)["control_deaths"], RATES["National"][0] / 1e5, 1e-12))
v = [icer(group="Rural", **rm.PATHS[p]) for p in ("held_2021", "constant", "reference", "official", "continued")]
check("ICER rises as mortality falls faster", all(a < b for a, b in zip(v, v[1:])))
# 5. Direction of effect
check("ICER rises with the risk ratio", icer(RR=0.2) < icer(RR=0.4) < icer(RR=0.6))
check("ICER falls with longer follow-up", icer(H=10) > icer(H=14))
check("ICER rises with crowding-out at partial protection", icer(eS=0.75, c=1.0) > icer(eS=0.75))
check("ICER rises with prior swimming", icer(p0=0.05) < icer(p0=0.4))
# 6. Retention and utilities
r = retention(BASE)[10]
check("year-10 ability equals 88.4%", close(1 - (1 - r) * 0.97**10, 0.884))
check("child and adult utilities", util(9, "both") == 0.959 and util(13, "both", "Rural") == 0.945 and close(util(16, "both"), 0.9565))
check("discounted QALYs per death within bounds", 15 < qale_lt(15.5, 0.045, "both") < 22)
# 7. Benchmark parameter sets reproduce published reference checkpoints
V = dict(RR=1 / 2.74, p0=0.20, h=0.03, apc=(0.0,) * 4, post=0.0)
check("benchmark set A national ICER", close(icer(**V), 146704.7574034777, 1e-10))
check("benchmark set A rural ICER", close(icer(group="Rural", **{**V, "h": 0.02}), 123283.91354838554, 1e-10))
check("benchmark set A calendar decline", close(
    icer(**{**V, "apc": (FORECAST,) * 4, "flat": 2100}, entry=2026), 
    icer(**{**V, "post": FORECAST}, mscale=(1 - FORECAST) ** 5, flat=2026), 1e-10))
W = dict(post=0.0, p0=0.14, h=0.013)
check("benchmark set B rural ICER", close(icer(group="Rural", **W), 155021.88908, 1e-6))
check("benchmark set B national ICER", close(icer(**W), 179845.58, 1e-6))
W = dict(p0=0.14, h=0.013)
check("benchmark set C rural ICER", close(icer(group="Rural", **W), 174315, 1e-5))
check("benchmark set C urban ICER", close(icer(group="Urban"), 321202, 1e-5))
check("benchmark set C national ICER", close(icer(**W), 202341, 1e-5))
check("benchmark set D rural ICER", close(icer(group="Rural"), 157843.15, 1e-6))
# School protection by age and by source of learning
check("no change when all protection is kept from age 15", icer(group="Rural", late=1.0) == icer(group="Rural"))
check("ICER rises as protection from age 15 falls",
      icer(group="Rural", late=0.75) < icer(group="Rural", late=0.5) < icer(group="Rural", late=0.0))
check("losing protection after the last cycle has no effect", close(icer(group="Rural", late=0.0, late_age=23), icer(group="Rural")))
check("losing protection from entry equals no school protection", abs(run(group="Rural", late=0.0, late_age=9)[1]) < 1e-15)
check("a school risk ratio equal to the common one changes nothing", close(icer(group="Rural", Rsch=BASE["RR"]), icer(group="Rural")))
check("control deaths do not depend on the school risk ratio",
      close(detail(group="Rural", Rsch=0.9)["control_deaths"], detail(group="Rural")["control_deaths"]))
# 8. Break-even values return zero net benefit
c = rm.conditions(2, group="Rural")
for key, arg in (("max_RR", "RR"), ("max_prior_swimmers", "p0"), ("min_beginner_pass", "pas"),
                 ("max_annual_decline_after_2026", "post"), ("min_year10_ability", "R10"),
                 ("max_risk_multiplier", "k"), ("min_mortality_multiplier", "mscale"), ("max_price_per_pass", "Cpass"),
                 ("max_payment_per_pupil", "Cenr"), ("max_extra_cost", "Ccap"), ("max_school_RR", "Rsch"),
                 ("min_late_protection", "late")):
    check(f"rural break-even {key}", close(icer(group="Rural", **{arg: c[key]}), 2 * GDP, 1e-8))
# 9. Full analysis
res, arr = rm.analyse()
b = res["budget"]["phased"]
check("rural priority spends the same budget", close(b["random"]["spend_bn"], b["rural_first_same_spend"]["spend_bn"]))
check("rural priority uses the same places", close(b["random"]["pupils"], b["rural_first_same_places"]["pupils"]))
_n = res["pool"]["min_pupils"]["8"]
_pv = sum((2 * GDP * run(group="Rural", entry=2026 + i)[1] - run(group="Rural", entry=2026 + i)[0]) * _n / 1.045 ** (i + 1) for i in range(8))
check("discounted net benefits over 8 years repay the pool", close(_pv, rm.POOL_COST, 1e-8))
check("later cohorts gain less", all(a > b for a, b in zip(res["pool"]["margins"], res["pool"]["margins"][1:])))
check("a longer life never raises the pupils needed", res["pool"]["min_pupils"]["15"] <= res["pool"]["min_pupils"]["8"])
check("programme cost per QALY meets the benchmark at the minimum use",
      res["pool"]["programme_ICER"]["400"] > 2 * GDP > res["pool"]["programme_ICER"]["600"])
_y = [run(group="Rural", entry=y)[2] for y in range(2026, 2031)]
_c = [res["budget"]["cohorts"][str(y)] for y in range(2026, 2031)]
check("budget deaths use each cohort's own mortality",
      close(res["budget"]["rural_deaths_averted"], sum(a * b for a, b in zip(_y, _c)) * (1 - rm.URBAN_SHARE)) and _y[0] > _y[-1])
check("combined result lies between rural and urban",
      icer(group="Rural") < res["combined"]["50"]["reference"]["ICER"] < icer(group="Urban"))
check("break-even urban share", close(rm.combined_icer(res["combined_break_even_share"]["reference"]), 2 * GDP, 1e-8))
for _d, _v in res["joint"].items():
    _s = rm.solve(lambda x: detail(group="Rural", mscale=x)["control_deaths"] * 1e5 - float(_d), 0.05, 20)
    if _d in ("29.0", "45.0"):
        check(f"joint condition at {_d} deaths", close(icer(group="Rural", mscale=_s, RR=_v[str(cost_of(full(group='Rural')))]), 2 * GDP, 1e-6))
for _k, _pay in (("per_pass_497", None), ("per_enrolled_same_payment", cost_of(full(group="Rural"))), ("per_enrolled_500", 500.0)):
    check(f"lowest pass rate, {_k}", close(icer(group="Rural", pas=res["payment_design"][_k], Cenr=_pay), 2 * GDP, 1e-8))
for key in ("Rural_primary", "Rural_extended", "Combined_primary", "Combined_extended"):
    nb = arr[key + "_qaly"] * 2 * GDP - arr[key + "_cost"]
    s = res["psa"][key]["benefit"]["2x"]
    check(f"net benefit and probability in {key}", close(nb.mean(), s["mean"]) and close((nb > 0).mean(), s["probability"]))
check("ability implied by the reference risk ratio", close(res["zhejiang"]["implied_ability"]["0.348"], 0.514086, 1e-5))
check("study size with 30% of controls exposed", round(rm.case_control(0.30, 0.5)) == 142)
_scale = res["rate_10_14_in_2026"]["rural_threshold"] / res["rate_10_14_in_2026"]["projected"]["Rural"]
# Cumulative deaths are not exactly proportional to the rate, hence the wider tolerance.
check("rural risk condition restated as a rate at ages 10-14", close(icer(group="Rural", mscale=_scale), 2 * GDP, 1e-4))
check("implied risk ratios for other drowning series", close(res["ability_screen"]["Chongqing, skilled, 4.26%"]["0.14"], 0.273332, 1e-4))
x = res["xinyu"]["Rural"]
check("Xinyu payment limit", close(icer(group="Rural", Cenr=x["max_payment"], pas=x["beginner_pass"]), 2 * GDP, 1e-8))
check("Xinyu pass rate includes prior swimmers",
      close(full(group="Rural")["p0"] + (1 - full(group="Rural")["p0"]) * x["beginner_pass"], 0.9116))
check("running costs raise the pupils needed", res["pool"]["with_running_costs"]["8"] > _n)
_grid = np.linspace(0.2, 2.6, 49)
check("threshold map values return zero net benefit", all(
    close(icer(group="Rural", mscale=float(_grid[i]), Cenr=float(cc), RR=v[i]), 2 * GDP, 1e-8)
    for cc, v in res["map"]["curves"].items() for i in (20, 30, 40) if v[i] is not None))
_p = res["psa_rural_urban_ability_probability_2x"]
check("benchmark set C rural probability, new random streams", abs(_p["primary"] - 0.5964) < 0.015)
_a, _b = rm.psa(rm.GROUPS["Rural"], N=50)[3], rm.psa(rm.GROUPS["Urban"], N=50)[3]
check("groups share draws", all(np.array_equal(_a[k], _b[k]) for k in ("RR", "pas", "Cpass", "post", "umul", "R10")))
print(f"All {n_checks} checks passed.")

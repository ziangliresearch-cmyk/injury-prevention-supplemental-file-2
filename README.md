# Under what conditions is school swimming education cost-effective for preventing drowning in China? A modelling study

Online supplemental file 2. Reproduction code.

Ziang Li, University of Liverpool Management School, University of Liverpool, Liverpool, United Kingdom

## Run the analysis

The supplied results used Python 3.13, NumPy 2.4.4 and Matplotlib 3. All inputs are published aggregate estimates or stated assumptions and are contained in the scripts. No data download is needed.

```sh
python -m pip install -r requirements.txt
python tests.py
python run_model.py
python make_figures.py
```

- `tests.py` runs 99 checks, including a full analysis in memory. It leaves the supplied results unchanged.
- `run_model.py` writes `results.json` and `psa.npz` beside the scripts. Use `python run_model.py --output rerun` for a separate copy.
- `make_figures.py` reads those files and writes the figures to `figures/` in black and white.

Reference-case values to expect: CNY 376.14 per enrolled rural pupil and CNY 390.15 per urban pupil, and CNY 157,843.15 per quality-adjusted life year (QALY) for rural pupils with existing pools.

## Files

| File | Content |
| --- | --- |
| `model_core.py` | Inputs, life tables, utilities, mortality trends and the cohort model. `run()` returns cost, QALYs and deaths averted per enrolled pupil |
| `run_model.py` | Settings, mortality paths, break-even conditions, scenarios, probabilistic analyses and budgets |
| `results.json` | All results at full precision |
| `psa.npz` | Simulated costs, QALYs and acceptability curves |

## Entries in `results.json`

| Entry | Used in |
| --- | --- |
| `trajectories` | Tables 2 and S4, figure S1 |
| `combined`, `combined_break_even_share` | Results for all pupils, tables 2 and S4 |
| `conditions`, `conditions_continued_trend` | Tables 3 and S5 |
| `joint` | Limits that hold together, results and table S5 |
| `benefit_from_15`, `cost_per_death_averted` | Results |
| `pool`, `pool_types`, `pool_lease`, `pool_lessons` | Table S3, text on pool use |
| `payment_design` | Results, appendix S4 |
| `map` | Figure 2 |
| `one_way_rural`, `psa` | Figure 3, tables S7 and S8 |
| `psa_steps` | Table S8 |
| `scenarios` | Tables S2 and S6 |
| `budget` | Table S9 |
| `WHO_steps` | Table S10 |
| `rate_10_14_in_2026` | Results, conditions for cost-effectiveness |
| `psa_rural_new_pool_probability_2x`, `psa_rural_urban_ability_probability_2x` | Results, uncertainty; table S8 |
| `zhejiang`, `ability_screen` | Appendix S2, limitations |
| `xinyu` | Results; appendix S4 |
| `definition_25m` | Limitations |
| `case_control`, `cohort_per_arm` | Appendix S5, conclusions |

`null` marks an undefined ratio or a condition that cannot be met by changing one input. The keys `1x`, `2x` and `3x` are multiples of 2025 gross domestic product per capita (CNY 99,665) per QALY. Mortality paths are `held_2021` (2021 rates), `constant` (2013–2021 falls to 2026, then constant), `reference` (the same falls to 2026, then 2.1% a year), `official` (falls reported for 2022–2024, then 2.1% a year) and `continued` (2013–2021 falls throughout). Combined results are for shares of urban pupils of 30%, 50.4% and 67.9% (keys `30`, `50` and `68`). Money is in Chinese yuan (CNY), not adjusted for inflation.

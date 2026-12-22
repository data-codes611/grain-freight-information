# Can public capacity information reduce transport costs for grain merchants? Evidence from spot and forward freight markets

This repository contains the data and Python code for evaluating whether public counts of empty barges improve freight procurement decisions. The analysis compares buying forward with waiting for the spot market for the same shipment. Costs are evaluated at published rates. The data contain no firm transactions or individual fleet records.

[Download the complete package](https://github.com/data-codes611/grain-freight-information/archive/refs/heads/main.zip) or clone this repository. To reproduce the 1,776 displayed values in the six main tables and eleven supporting tables, run the following command from the repository root using Python 3.11. It requires only the standard library.

    python code/30_submission_tables.py

The output is [submission/tables.csv](submission/tables.csv). The [study design](ae/DESIGN.md) records the sequence of analyses. Earlier tests and sensitivity results are retained for audit. Results for fleet dispatch in the historical files are separate from the quoted procurement costs.

## Data sources

The [USDA Grain Transportation Report](https://www.ams.usda.gov/services/transportation-analysis/gtr-datasets) uses the following Open Ag Transport datasets. Each ID identifies a CSV file and its metadata in [data/raw](data/raw).

| USDA dataset | Dataset ID |
| --- | --- |
| [Spot grain barge rates](https://agtransport.usda.gov/d/deqi-uken) | deqi-uken |
| [One-month forward rates](https://agtransport.usda.gov/d/svms-9yya) | svms-9yya |
| [Three-month forward rates](https://agtransport.usda.gov/d/uuhv-5etw) | uuhv-5etw |
| [Loaded and empty barge movements](https://agtransport.usda.gov/d/w6ip-grsn) | w6ip-grsn |
| [Grain tonnage by lock and commodity](https://agtransport.usda.gov/d/n4pw-9ygw) | n4pw-9ygw |
| [Weekly on-highway diesel fuel prices](https://agtransport.usda.gov/d/x88w-atzp) | x88w-atzp |

Daily river observations come from the USGS National Water Information System at [St. Louis, 07010000](https://waterdata.usgs.gov/monitoring-location/USGS-07010000/) and [Memphis, 07032000](https://waterdata.usgs.gov/monitoring-location/USGS-07032000/). The maps use [Natural Earth](https://www.naturalearthdata.com/downloads/) and US Army Corps of Engineers records from the [National Inventory of Dams](https://nid.sec.usace.army.mil/) and the [Pool 27 master plan](https://www.mvs.usace.army.mil/Portals/54/docs/recreation/rivers/MasterPlan/2015MasterPlan/Rivers%20Project%20Master%20Plan%202015%20-%20Pool%2027%20Maps.pdf).

[Source queries and checksums](data/manifest.json) identify the snapshots used for estimation. The [weekly reports](revision/weekly/issues.json) and [archived checks](outputs/tables/archive_check_manifest.json) document the eight USDA bulletins used to check the quotations. Map inputs are listed in the [base layer manifest](data/visual/manifest.json) and [geographical source list](data/visual/gis_sources.json).

## Replicating the analysis

Use a fresh copy for reruns. To recreate the Python environment, install the packages in [requirements.txt](requirements.txt) and set one thread each for OpenBLAS, MKL and OpenMP. Keep assertions enabled. The figure scripts use Times New Roman installed on Windows. The ten colours in [palette.json](data/visual/palette.json) are the complete palette used by the plotting code. Fonts and the original colour reference image are excluded.

The following commands regenerate the extension from the archived panel and policy forecasts. Run them in order.

    python code/18_verify_quotes.py
    python code/25_price_tests.py
    python code/26_information.py
    python code/27_economics_exhibits.py
    python code/28_check_ae.py
    python code/29_allocation_checks.py
    python code/30_submission_tables.py

For a new fit from the original snapshots, first run code/02_build.py, code/18_verify_quotes.py, code/17_market_transfer.py, code/19_policy_results.py, code/20_settlement.py and code/23_legacy_check.py, in that order. Then run 25 to 29. Code 17 also checks agreement with the archived forecasts. Use code/21_revision_figures.py and code/24_retained_figures.py for the seven earlier figures. The [earlier replication guide](revision/REPLICATION.md) gives the separate slow runs for the older sensitivity analyses. Reruns overwrite their corresponding results in the extraction, so keep the original archive file intact.

## Word submission

The four Word documents contain six main tables, eleven supporting tables and eight figures. The last command above uses the Python standard library to read the existing output CSVs and write submission/tables.csv. It can also run on its own. The row and column numbers start at one within each panel. The file includes the formatted values used in the Word tables. Decimal numbers have three places. To calculate differences before rounding, use the research files.

| Supporting table | Source file | Selection |
| --- | --- | --- |
| A1 | revision/published_quotes.csv | All eight weekly issues grouped by publication date |
| A2 | ae/price_tests.csv | Evaluation period, three release assumptions, two series and two lag lengths |
| A3 | ae/effects.csv | Fits in Table 3, including forecast error levels and cost intervals |
| A4 | ae/allocation.csv | Primary models, frequency and date choice under two block lengths |
| A5 | revision/comparison.csv | Primary models by horizon and origin |
| A6 | revision/settlement.csv | Common delivery prices for the primary models |
| A7 | revision/spec.csv | All twelve specifications |
| A8 | revision/checks.csv | All eleven comparisons at both horizons |
| A9 | revision/market_definition.csv | Common six origins and St. Louis |
| A10 | ae/risk.csv | Primary models at all five risk settings |
| A11 | ae/risk.csv | Three-month ridge fitted to the relative spread with selection by cost |

Figure 4 uses code/24_retained_figures.py and code/12_geographic_figures.py. The new map places the horizon headings above the river lines and clarifies the units in the two keys. All 12 market and horizon combinations agree with the stored source rows. The same observations, predictions and decision rules support all estimates.

## Where to find the numbers

* ae/DESIGN.md records the sequence of analyses. The primary markets and exclusions are documented in revision/DESIGN.md. Source queries and checks are in data/manifest.json, outputs/tables/archive_check_manifest.json and revision/weekly/issues.json.
* Table 1 uses ae/coverage, Table 2 ae/price and Table 3 ae/loss. Tables 4 to 6 use revision/costs, switch and match. The TeX tables preserve the numbering of the earlier manuscript. Its Tables 7 and 8 now appear in the Word appendix as Tables A7 and A8. The coverage column K counts distinct delivery months. M in Table 3 is a cost component.
* Tables 2 and 3 can be traced to ae/price_tests.csv, coefficients.csv, linear.parquet and effects.csv. Rolling OLS is a new benchmark. The other models use revision/decisions.parquet. The pre period is defined by quote dates through 2019. The later sample starts in 2020. The additional pricing equations are descriptive. The training cuts for predictions use label maturity. The partial R squared is a fraction in price_tests and a percentage in the table.
* In effects.csv, xbase and xfull measure excess cost over booking forward. delta is xfull minus xbase. mae and mse are changes in mean absolute and squared errors on the price scale. mix and placement sum to delta. Alternative frequency comparisons are mix_origin and mix_year. The remaining placement term is delta minus the selected frequency comparison. See direction.csv for changes grouped by initial action, with contributions divided by all opportunities at that horizon.
* Figures 1 to 7 use the original output prefixes 02, 18, 05, 20, 09, 22 and 23, respectively. Figure 8 uses ae/24_risk_premiums.pdf and ae/curves.csv. The monetary unit is USD per US short ton. Figure 8 multiplies dollar amounts by 100 to display cents. Its horizontal coordinate is 1000 times absolute risk aversion per dollar. The excess cost is relative to the quoted forward price for each opportunity. This is a valuation of existing decisions under illustrative preferences. It does not re-optimise the decisions. A zero in basecut or fullcut means the sample mean excess cost is already nonnegative at zero risk aversion. Nonzero cutoffs are break-even roots.
* ae/risk.csv reports certainty equivalents and 95 percent pointwise intervals for the complete evaluation and for the omission of October 2022 deliveries. The 3 and 6 suffixes identify circular block lengths in delivery months. Inference conditions on fitted instructions. Code 28 independently evaluates the primary regression coefficients and covariance matrices by partial regression, the eligibility-cell accounting identity and risk valuations.
* ae/allocation.csv contains the stability ranges for the booking frequency and selection terms. Code 29 reconstructs group means for every calendar draw and omission.
* Historical data definitions and previous versions are included for audit. Some historical file names reflect earlier terminology. The archived diagnostics are research files and do not substitute for observed purchases. manifest.json contains a SHA-256 checksum for every other file as packaged.

OpenAI Codex (GPT-6) assisted with design, derivations, code, numerical checking, visualisation, interpretation and text preparation to compare decisions on shared data.

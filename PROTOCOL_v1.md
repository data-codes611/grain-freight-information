# Frozen exploratory protocol v1 — 2026-12-12

Default deterministic seed: 20261212. No prior local outputs or protocols are overwritten.

## Original question preserved
Does empty-barge return information add operational value to grain shipment/booking decisions beyond current freight rates and seasonality? Counts at locks are flow observations, not an identified company inventory or a guaranteed quantity offered for sale.

## Evidence-based design amendment, before model results
Public USDA one-month (svms-9yya) and three-month (uuhv-5etw) quotes include the actual delivery month. Use observed forward quotes and delivery-month mean spot indications, rather than invent an advance-booking premium. This is a quoted-rate procurement benchmark, not a backtest of executed contracts. Preserve original selected topic in reports/00_original_scope.md. A stylized conserved-asset DP explores the physical mechanism separately; do not calibrate unobserved fleet inventories by treating lock flows as stocks.

## Primary and supporting questions
C1: After the contemporaneous spot/forward curve, seasonal terms, diesel, river conditions where available, and grain-flow controls, do lagged empty returns improve genuinely out-of-sample delivery-month spot forecasts and procurement decisions?
C2: Under explicit stock and capacity assumptions, what is the value and the limitation of return information? Does its sign remain identifiable when forward prices also respond?
Anti-claims: derived tariff locations are independent observations; flow counts identify stocks; an exogenous low quote guarantees physical capacity; historical revised data certify a true real-time deployment; a latest-conference method itself is domain novelty.

## Data and observation units
Download immutable full public snapshots, cap at 2026-12-12, retain metadata, exact query URLs, hashes, dates and missing values. Use primary seven quoted origin markets, not the 26 tariff-scaled derived locations. Primary reporting market is St. Louis; report all eligible markets.
Sources: deqi-uken spot; svms-9yya one-month quotes; uuhv-5etw three-month quotes; w6ip-grsn directional empty/loaded counts; n4pw-9ygw grain tonnage; x88w-atzp US diesel. Seek official USGS stages/discharge at St. Louis and Memphis; if unavailable, retain the failed request and use a documented official alternative rather than impute an invented river series.
Reconcile only explicitly named matching locks. Never sum a barge repeatedly through serial locks or add Loaded totals to their component categories.

## Target and time split, fixed before fitting
Align each quote to its actual rate_month; derive year by the next occurrence of that month and audit delivery-month distances. Outcome: mean spot quote for that market in that delivery month, with at least two observed weekly quotes. Do not fill missing spot observations with future information.
Rows before 2006 are history/feature warm-up. Training: 2006–2015. Validation: 2016–2019. Main test: quote dates 2020–2026 with fully observed delivery months. Primary horizon: one-month quotes; three-month quotes are a prespecified secondary horizon. Report all test years, including adverse years. Recent years remain in the test.
Main analysis uses all weekly opportunities; report a mid-month-only check. Dependence is clustered by delivery month and jointly across markets; use paired moving blocks of 3 months and a 6-month sensitivity, 1000 bootstrap replicates. Do not treat rows/markets with a common delivery month as independent.
A training label is eligible only after the delivery month ends plus 7 days. Models are refit quarterly. Hyperparameters selected on validation only. Also compare a fixed rolling training window where feasible.

## Information timing
Decision timestamp = quote observation date + 3 days, a published-quote convention. Flow data availability = observed week ending + 5 days; sensitivity +12 and +19 days. Diesel availability = date +3 days. USGS daily data +3 days. Every joined observation must satisfy available_at <= decision_at. Price history features use past observations only.
Historical release vintages are not available: all exercises are retrospective pseudo-real-time evaluations with conservative assumed lags, not certified first-release backtests.

## Models and comparisons
Use three families: (1) market/fixed procurement rules, including always spot, always forward, equal split, and a validation-selected fixed fraction; (2) ridge and small histogram gradient boosting on strong common controls; (3) identical families augmented by empty returns. Fix the same feature transformation and search budget.
Forecast normalized delivery basis: target_spot / current_forward - 1. Score errors in percent and St. Louis dollars per short ton. Report primary market, pooled markets, year and route variation. Include chronological lags rather than random data splits.
Core feature controls: current spot and forward curve, past price changes, calendar and time-to-delivery, diesel, available river conditions, and lagged grain/non-grain movement controls. Incremental return features are explicitly distinguished from controls.
A low-dimensional online quantile-calibration comparator may borrow the online optimization idea of ICML 2025 Areces et al.; do not describe it as a full replication or transfer its guarantees without the required assumptions.

## Decision benchmark
For one normalized known unit, q in [0,1] is advance procurement. Observed quote benchmark C=qF+(1-q)S. Report mean, empirical CVaR90, regret to the hindsight minimum min(F,S), hedge fraction, turnover and performance by year.
Primary risk-neutral choice q=1{predicted S>F}, with validation-chosen fixed policies included. Supporting risk-sensitive decisions use residual scenarios matured before the decision; report a fixed lambda grid and convex reservation friction kappa/F in {0,0.05,0.2}. Slippage sensitivity: 0,0.25,0.50 dollars/short ton on forward quantity. These friction assumptions are scenarios, not observed fees.
More information does not guarantee a fitted policy will improve. Report all negative paired comparisons. Avoid tuning risk weights or cost thresholds to force gains.

## Theory and finite verification
Derive conserved-asset dynamics and explicit stock non-identifiability examples; the Blackwell/information-option inequality and equality condition; risk-neutral and mean-CVaR reserve thresholds; ambiguity of the empty-flow comparative static when forward prices respond. Mark standard results as standard.
Validate closed-form minimizers against grid search and empirical CVaR identities; test information inequalities on finite examples; enumerate small fleet DP cases with conservation asserts and a separately brute-forced toy instance. Search for, rather than assume, an advantage over grain-first rules.

## Experiment blocks
B0 source/timing/schema/coverage audit and leakage asserts.
B1 theory proofs, counterexamples, numerical self-checks and conserved-fleet DP.
B2 chronological incremental prediction on validation and test; no test selection.
B3 observed-quote procurement outcomes and online calibration.
B4 feature/lag/window/route/year/fee/target-alignment robustness, temporally valid placebos, failure analysis.
Final report must separate proved model statements, computationally checked examples, observed predictive results, and unobserved execution outcomes. Publication readiness depends on the results and novelty evidence; no positive outcome is promised.


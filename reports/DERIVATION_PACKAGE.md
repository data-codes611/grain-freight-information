# Derivation Package — Empty-barge information and grain procurement

Status: COHERENT AFTER REFRAMING / EXPLICIT EXTRA ASSUMPTIONS.
Original question retained. Physical fleet dynamics are a stylized mechanism model. The public-data experiment is a quoted-price procurement benchmark. Neither observes a firm's complete fleet stock or actual fulfilled contracts.

## Target and invariant object

The invariant object is the logistics cost of meeting known shipment requirements when reusable transport assets and future rates are uncertain. Two compatible views are kept distinct:
1. a conserved-asset finite-horizon dispatch system explains why returning empty assets can be valuable;
2. a normalized one-unit procurement problem measures the value of information in selecting observed advance versus later spot indications.

The mapping from an aggregate lock crossing count to a firm's physical stock is not identified. No step assumes that one crossing equals a newly offered unit of purchasable capacity.

## Notation and assumptions

Periods t=0,...,H-1. E_t and D_t are available empty barges upstream and downstream immediately after arrivals, before the action. Loaded transit requires M>=1 periods; empty return transit requires L>=1. The pipeline vectors retain departures not yet arrived. B is the total number of homogeneous reusable barges. A_t is known demand arriving at t; b_t is unserved demand. x_t is newly loaded dispatch and v_t is empty repositioning. The common passage capacity is c_t, expressed in this model's equal barge-equivalent slots.

Actions are nonnegative integers with x_t<=min(E_t,b_t+A_t), v_t<=D_t, x_t+v_t<=c_t. Capacity, return travel time, stock and initial fleet are assumed in the mechanism experiments, not estimated by re-labeling public counts. This shared directional-capacity abstraction is not a calibrated operating rule for every real lock.

For procurement, one known normalized shipment unit is a price-taking requirement. F is a known advance quote; S is its delivery-month spot indication. q in [0,1] is advance purchase. Information I contains the baseline market variables; J additionally contains a return signal, with I a subset of J. Both have the same feasible decisions. Quotes are not guarantees of execution or available quantity.

## Derivation map

Conserved fleet -> Bellman actions -> priority-reversal witness.
Observed flow versus hidden stock -> non-identification counterexample.
Known forward quote and random spot -> reserve threshold.
Information refinement -> option value and its equality condition.
Prediction error -> decision regret bound.
Endogenous forward-price response -> ambiguous comparative static.

## 1. Conservation and exact dynamic program

With pipeline entries recording all in-transit assets, the identity is

E + D + sum(loaded_pipeline) + sum(empty_pipeline) = B.

At the start of a period, the oldest loaded entry arrives downstream and becomes an empty barge, and the oldest empty entry arrives upstream. Appending x to the loaded pipeline and v to the empty pipeline after subtracting them from E and D preserves the identity exactly.

Let x_t count service at dispatch, not at delivery. The model's objective is

J = sum_t [h_t (b_t + A_t - x_t) + r_t v_t] + P b_H,

where h_t,r_t,P>=0. Loaded delivery times could be modeled separately, but are not silently substituted for dispatch service here.

The Bellman recursion is

V_t(z) = min_(x,v feasible) { h_t(b+A_t-x) + r_t v + E[V_(t+1)(T(z,x,v))] },

with V_H=P b_H and the pipeline shift T described above. The experiments use deterministic capacity/demand scenarios; the expectation then reduces to evaluation. Backward induction proves optimality for the finite state/action set.

If K=L+M+2 asset bins are retained, there are at most binom(B+K-1,K-1) nonnegative asset compositions. With total demand A, the state upper bound is (H+1)(A+1)binom(B+L+M+1,L+M+1); the action upper bound is (Cmax+1)(Cmax+2)/2. This is an exact small-system algorithm, not a claim of a general polynomial-time method with unrestricted transit lags.

### Exact two-action comparison

Compare one grain dispatch (x,v)=(1,0) with one empty return (0,1) at the same feasible state. Their immediate backlog cost differs by h_t, and empty repositioning costs r_t. Therefore empty-first has lower Bellman cost precisely when

E[V_(t+1)(next_grain) - V_(t+1)(next_empty)] > h_t + r_t.

This is an identity obtained by subtracting two Bellman action values, not a continuous marginal approximation.

### Proposition 1: a sufficient and necessary priority reversal in a two-period slice

Suppose there are two barges, one empty at each end, backlog b>=2 and no new demand. Current shared capacity is 1, next-period capacity is at least 2, and empty transit lag is 1. No later loading opportunity remains. Let w0 and w1 be backlog costs after the current and next decisions, P>=0 terminal unmet cost, and r>=0 the cost of one current empty return.

Grain-first dispatches one now, leaves no upstream asset next period, and has cost
Cg=(w0+w1+P)(b-1).

Empty-first postpones current loading but makes two upstream barges available next period:
Ce=w0*b+(w1+P)(b-2)+r.

Hence Cg-Ce=w1+P-w0-r. Empty-first is strictly better iff w1+P>w0+r, equal at equality, and worse otherwise. Doing nothing is weakly dominated by grain-first when w0>=0. Thus the comparison characterizes the optimum of this slice. It demonstrates that a work-conserving grain-first priority need not be optimal.

This is a stylized existence/threshold proposition. Its assumptions must not be inferred from a weekly aggregate lock series. The broader grain/empty scheduling literature must be checked before calling this mathematical observation a new theorem in the literature.

## 2. Public flow does not identify private stock

Even with a known one-period lag,
E_(t+1)=E_t-x_t+R_t.
The same observed return R_t=2 is consistent with E_t=1,x_t=1 giving E_(t+1)=2, and E_t=8,x_t=0 giving E_(t+1)=10. Unknown ownership, intermediate fleet entry, service and multiple crossings create further ambiguity. No estimate of R_t alone resolves this.

Identification requires stocks and outflows, or explicit credible bounds/initial conditions. The physical model is therefore scenario-based; predictive return features are observed covariates, not an invented inventory reconstruction.

## 3. Reserve threshold for fixed F

Assume E|S|<infinity. Risk-neutral conditional cost is

E[C(q,S)|I] = qF+(1-q)mu_I,  mu_I=E[S|I].

It is minimized by q*=1 when mu_I>F, q*=0 when mu_I<F, and any q at equality.

Add a transparent convex reservation-friction scenario kappa*q^2/2 with kappa>0. Differentiation of the strictly convex scalar objective and projection onto [0,1] give

q* = clip((mu_I-F)/kappa,0,1).

Kappa is not estimated as an observed contract fee in this project.

For rho_lambda(S)=(1-lambda)E[S]+lambda*CVaR_alpha(S), lambda in [0,1], translation equivariance and nonnegative homogeneity imply, because 1-q>=0,

rho_lambda(qF+(1-q)S) = qF+(1-q)rho_lambda(S).

The identical threshold holds with mu replaced by rho. Since CVaR_alpha(S)>=E[S], q* is nondecreasing in lambda when F,kappa and the distribution are fixed. This comparative static does not say that every fitted risk-sensitive policy will improve empirical mean cost.

## 4. Value of return information: standard information-option result

For fixed F measurable under baseline I, let mu_J=E[S|J]. The tower property gives E[mu_J|I]=mu_I. Using min(F,x)=x-(x-F)_+,

Delta(I)
= min(F,mu_I)-E[min(F,mu_J)|I]
= E[(mu_J-F)_+|I]-(mu_I-F)_+ >= 0

by conditional Jensen.

For the binary fixed-price problem, equality holds iff mu_J does not take positive-probability values strictly on both sides of F, conditional on I. Values exactly at F cause no additional strictness. Thus improved prediction away from the booking threshold may have zero procurement value.

The upper bound is the value of perfect spot information:

0 <= Delta(I) <= min(F,mu_I)-E[min(F,S)|I].

This is a population result for optimal policies and nested information. Finite-sample estimation, model misspecification, transaction costs of acquiring information, and a changed feasible set can eliminate or reverse measured gains. The inequality is standard decision theory; it is not claimed as novel mathematics.

## 5. Prediction-error-to-decision-regret bound

Let q_hat choose the binary threshold using estimated mu_hat. Conditional expected excess cost is zero if q_hat=q*. Otherwise mu and mu_hat lie on opposite sides of F, so

Regret = |mu-F| <= |mu_hat-mu|.

Consequently a point model should be evaluated at the decision threshold as well as globally. Lower unconditional MAE is not a proof of lower booking cost.

With kappa>0, strong convexity of the estimated quadratic objective gives, writing d=q_hat-q* and e=mu_hat-mu,

Regret <= -kappa*d^2/2 + e*d <= e^2/(2*kappa).

This also remains a model-based conditional statement, not an observed execution-profit guarantee.

## 6. More empty returns need not reduce advance procurement when F responds

Within an interior differentiable region,

dq*/de = [d rho(S|e)/de - dF(e)/de] / kappa.

Assuming a larger empty state reduces future spot costs alone is insufficient. The advance quote can respond more strongly. For example rho(S|e)=12-e, F(e)=10-2e, kappa=5, e in [0,1] yields q*=(2+e)/5, which increases from 0.4 to 0.6 although both prices decrease.

The comparative static is ambiguous until the relative response of the two prices is specified or tested. The experiment therefore includes the current forward curve in the baseline.

## Verification and interpretation

code/03_theory.py checks empirical CVaR arithmetic, closed-form minimizers against dense scalar grids, finite information inequalities, asset conservation at every DP state, a separate brute-force toy, and a prespecified 720-configuration mechanism grid. The generated theory_checks.json and fleet_dp_grid.csv contain all results, including configurations where grain-first ties the optimum.

The grid establishes computational examples, not an estimated frequency of real operating regimes. It does not replace the analytical proofs above.

## Boundaries and open risks

- Empty-return flow is not uniquely identified private inventory.
- Quotes do not reveal guaranteed quantities, execution, cancellation, missed shipments or actual delivered service.
- Spot averaging and unit demand define a replicable procurement benchmark, not a particular company's contract.
- Current historical data revisions do not certify historical information availability.
- Rivers, fuel and grain movements can jointly explain apparent return signals; the main experiment controls them.
- These standard threshold and information arguments do not themselves establish sufficient novelty for TR-E.
- The principal open empirical question is whether lagged return observations add value beyond the already informative forward curve in recent years.


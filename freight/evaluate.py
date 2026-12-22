import pandas as pd

from .decisions.costs import costs
from .decisions.information import information
from .decisions.purchasing import decisions
from .decisions.settlement import settlement
from .inference.allocation import allocation
from .inference.prices import prices
from .inference.sensitivity import market_definition, sensitivity
from .inputs.verification import evaluate_quotes
from .models.sample import EXTENDED, SENSITIVITY


def evaluate(forecasts):
    market_definition(forecasts)
    sensitivity(forecasts)
    main = forecasts[~forecasts["mode"].isin((*EXTENDED, *SENSITIVITY))]
    p = decisions(main, evaluate_quotes())
    comparison = costs(p)
    settlement(p)
    linear = prices()
    effects = information(p, linear, comparison)
    allocation(pd.concat([p, linear], ignore_index=True), effects)

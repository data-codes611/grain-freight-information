import pandas as pd

from freight import DATA


def read(series):
    return pd.read_csv(DATA / (series + ".csv"), parse_dates=["date"])

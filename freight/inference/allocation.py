import numpy as np
import pandas as pd

from freight import RESULTS

from .bootstrap import draws


def allocation(all_rows, effects):
    effects = effects.set_index(["mode", "family", "h"])
    result = []
    for key, z in all_rows.groupby(["mode", "family", "horizon"]):
        y = z.forward - z.target
        group = [z.period, z.location, z.qbase, z.period.astype(str).str[-2:]]
        totals = (
            pd.DataFrame(dict(n=np.ones(len(z)), d=z.change, y=y, dy=z.change * y))
            .groupby(group)
            .sum()
        )
        a = totals.unstack([1, 2, 3], fill_value=0)
        n = len(a)

        def recompute(weights):
            v, counts, changes, spreads = [weights @ a[k].to_numpy() for k in ["dy", "n", "d", "y"]]
            m = (changes * spreads / np.maximum(counts, 1)).sum(axis=1) / counts.sum(axis=1)
            delta = v.sum(axis=1) / counts.sum(axis=1)
            return np.column_stack([delta, m, delta - m])

        obs = recompute(np.ones((1, n)))[0]
        np.testing.assert_allclose(
            obs, effects.loc[key, ["delta", "mix", "placement"]].to_numpy(float), atol=1e-10
        )
        omitted = recompute(1.0 - np.eye(n))
        for b in [3, 6]:
            ix = draws(n, b)
            weights = np.zeros((1000, n))
            np.add.at(weights, (np.arange(1000)[:, None], ix), 1)
            assert np.all(weights.sum(1) == n)
            lo, hi = np.quantile(recompute(weights), [0.025, 0.975], axis=0)
            np.testing.assert_allclose(
                [lo[0], hi[0]],
                effects.loc[key, [f"delta_{b}_lo", f"delta_{b}_hi"]].to_numpy(float),
                atol=1e-10,
            )
            for j, label in enumerate(["delta", "mix", "placement"]):
                result.append(
                    [
                        *key,
                        b,
                        label,
                        obs[j],
                        lo[j],
                        hi[j],
                        omitted[:, j].min(),
                        omitted[:, j].max(),
                        omitted[a.index.astype(str) == "2022-10", j].item(),
                    ]
                )
    r = pd.DataFrame(
        result,
        columns=[
            "mode",
            "family",
            "h",
            "block",
            "part",
            "observed",
            "lo",
            "hi",
            "omit_min",
            "omit_max",
            "dropOct",
        ],
    )
    r.to_csv(RESULTS / "allocation.csv", index=False)

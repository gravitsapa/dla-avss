from typing import Iterable, SupportsFloat

import pandas as pd

from src.metrics.utils import refined_division


class MetricTracker:
    def __init__(
        self,
        mean_keys: Iterable[str],
        sum_keys: Iterable[str],
    ):
        self._mean_data = pd.DataFrame(
            index=pd.Index(mean_keys),
            columns=["numerator", "denominator", "average"],
            dtype=float,
        )

        self._sum_data = pd.DataFrame(
            index=pd.Index(sum_keys), columns=["sum"], dtype=float
        )
        self.reset()

    def reset(self):
        self._mean_data.loc[:, :] = 0.0
        self._sum_data.loc[:, :] = 0.0

    def update_mean(
        self, key: str, numerator: SupportsFloat, denominator: SupportsFloat = 1
    ):
        self._mean_data.loc[key, "numerator"] += numerator
        self._mean_data.loc[key, "denominator"] += denominator
        self._mean_data.loc[key, "average"] = refined_division(
            self._mean_data.numerator[key],
            self._mean_data.denominator[key],
        )

    def update_sum(
        self,
        key: str,
        value: SupportsFloat,
    ):
        self._sum_data.loc[key, "sum"] += value

    def update_by_type(
        self,
        avg_type: str,
        key: str,
        *args,
        **kwargs,
    ):
        if avg_type == "mean":
            self.update_mean(key, *args, **kwargs)
        elif avg_type == "sum":
            self.update_sum(key, *args, **kwargs)
        else:
            raise ValueError(f"Unknown metric avg type: {avg_type}")

    def result(self) -> dict:
        return dict(self._mean_data.average) | dict(self._sum_data["sum"])

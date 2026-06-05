import numpy as np
import pandas as pd
import shap

from src.allocator import MarketViewAllocator
from src.common import NAME
from src.constraints import Constraints
from src.ticker import Ticker


class OptimExplainer:
    def __init__(self, assets: list[Ticker], num_dates: int = 10000):
        self.assets = assets
        self.num_dates = num_dates

        self.betas = np.ones(len(assets))
        self.constraints = Constraints(len(assets))
        self.compiled = False

    def compile(self, allocator: MarketViewAllocator) -> None:
        num_assets = len(self.assets)

        self.allocator = allocator
        self.background_data = np.hstack(
            [
                np.ones((num_assets,), dtype=np.float32),
                self.constraints.generate_background_thresholds(),
            ]
        ).reshape(1, -1)

        self.compiled = True

    def clear(self) -> None:
        self.betas = np.ones(len(self.assets))
        self.constraints.clear()
        self.compiled = False

    def add_tilt(self, ticker_name: str, tilt: float) -> None:
        indices = self._convert_quality_to_indices(NAME, ticker_name)
        for i in indices:
            self.betas[i] += tilt

    def add_constraint(
        self, quality_name: str, quality_value: str, relation: str, threshold: float
    ) -> None:
        indices = self._convert_quality_to_indices(quality_name, quality_value)
        self.constraints.add_constraint(indices, relation, threshold)

    def get_weights(self) -> np.ndarray:
        if not self.compiled:
            raise RuntimeError("Model was not compiled")
        return self.allocator.allocate(self.betas, self.constraints.get_thresholds())

    def explain(self) -> pd.DataFrame:
        if not self.compiled:
            raise RuntimeError("Model was not compiled")
        explainer = shap.KernelExplainer(self.allocator, self.background_data)
        test_series = self.allocator.pack_input(
            self.betas, self.constraints.get_thresholds()
        )
        shap_values = explainer.shap_values(test_series)
        return self._gen_df(explainer.expected_value, shap_values)

    def _gen_df(
        self, expectations: np.ndarray, shap_values: np.ndarray
    ) -> pd.DataFrame:
        cols = [f"{asset.name[:-6]}" for asset in self.assets]

        base_shap_df = pd.DataFrame(
            np.vstack((expectations, shap_values[: len(self.betas)])),
            index=["exp"] + [f"beta{i}" for i in range(len(self.betas))],
            columns=cols,
        )

        merged_shap_values = []
        constraint_shap_values = iter(shap_values[len(self.betas) :])
        for _, rel, _ in self.constraints.constraints_list:
            # TODO find a clean way to not expose Relation dataclass
            if rel.value == "=":
                shap = next(constraint_shap_values)
                shap += next(constraint_shap_values)
            else:
                shap = next(constraint_shap_values)

            merged_shap_values.append(shap)

        constraint_df = pd.DataFrame(
            merged_shap_values,
            index=[
                f"{constraint[1].value} {constraint[2]}"  # TODO print which weights are constrained
                for constraint in self.constraints.constraints_list
            ],
            columns=cols,
        )

        contrib_df = pd.concat([base_shap_df, constraint_df], axis="index")
        return contrib_df[contrib_df.any(axis="columns")]

    def _convert_quality_to_indices(
        self, quality_name: str, quality_value: str
    ) -> list[int]:
        return [
            i
            for i, asset in enumerate(self.assets)
            if asset.is_quality_match(quality_name, quality_value)
        ]

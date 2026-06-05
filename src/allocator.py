import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal


class MarketViewAllocator:
    def __init__(self, R_risk: np.ndarray, R_assets: np.ndarray, G: np.ndarray):
        self.R_risk = R_risk
        self.R_assets = R_assets
        self.G = G
        self.n_risk = R_risk.shape[1]
        self.n_assets = R_assets.shape[1]

    def pack_input(self, beta: np.ndarray, h: np.ndarray) -> np.ndarray:
        return np.concatenate([beta, h])

    def unpack_input(self, input_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert input_array.shape == (self.n_risk + self.G.shape[0],)
        beta = input_array[: self.n_risk]
        h = input_array[self.n_risk :]
        return beta, h

    def __call__(self, input_array: np.ndarray) -> np.ndarray:
        result = []
        for example in input_array:
            beta, h = self.unpack_input(example)
            w = self.allocate(beta, h)
            result.append(w)
        return np.array(result)

    def allocate(self, beta: np.ndarray, h: np.ndarray) -> np.ndarray:
        w = cp.Variable((self.n_assets,))
        constraints = [cp.sum(w) == 1.0, w >= 0.0]
        if self.G.shape[0] != 0:
            constraints.append(self.G @ w <= h)

        problem = cp.Problem(
            objective=cp.Minimize(
                cp.sum_squares(self.R_assets @ w - self.R_risk @ beta)
            ),
            constraints=constraints,
        )
        problem.solve()
        return w.value


class GaussianMarketData:
    def __init__(self, seed: int):
        self.seed = seed

    def get_returns_matrix(self, cov: np.ndarray, n_dates: int) -> np.ndarray:
        rng = np.random.RandomState(self.seed)
        R = multivariate_normal.rvs(cov=cov, size=n_dates, random_state=rng)
        R = R - R.mean(axis=0)
        R = R / R.std(axis=0)
        R = R * np.sqrt(np.diag(cov))
        return R


class HistoricalMarketData:
    def __init__(self, returns_csv: str, weekends: bool = True):
        df = pd.read_csv(returns_csv, index_col=0)
        df.index = pd.to_datetime(df.index, format="%Y%m%d")

        last_nan = df[df.isna().any(axis=1)].index.max()
        df = df[df.index > last_nan]

        if not weekends:
            df = df[df.index.dayofweek < 5]

        self.returns = df.values

    def get_returns_matrix(self) -> np.ndarray:
        return self.returns

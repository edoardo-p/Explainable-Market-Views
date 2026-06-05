import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from IPython.display import Markdown, display
from scipy.stats import multivariate_normal
from shap import KernelExplainer


class MarketViewAllocator:
    def __init__(self, R_risk, R_assets, G):
        self.R_risk = R_risk
        self.R_assets = R_assets
        self.G = G
        self.n_risk = R_risk.shape[1]
        self.n_assets = R_assets.shape[1]

    def pack_input(self, beta, h):
        return np.concatenate([beta, h])

    def unpack_input(self, input_array):
        assert input_array.shape == (self.n_risk + self.G.shape[0],)
        beta = input_array[: self.n_risk]
        h = input_array[self.n_risk :]
        return beta, h

    def __call__(self, input_array):
        result = []
        for example in input_array:
            beta, h = self.unpack_input(example)
            w = self.allocate(beta, h)
            result.append(w)
        return np.array(result)

    def allocate(self, beta, h):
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
    def __init__(self, seed):
        self.seed = seed

    def simulate_return_history(self, cov, n_dates):
        rng = np.random.RandomState(self.seed)
        R = multivariate_normal.rvs(cov=cov, size=n_dates, random_state=rng)
        R = R - R.mean(axis=0)[None, :]
        R = R / R.std(axis=0)[None, :]
        R = R * np.sqrt(np.diag(cov))[None, :]
        return R


class Experiment:
    def __init__(self):
        self.n_dates = 10000
        self.n_assets = 5
        self.gaussian_market_data = GaussianMarketData(seed=42)

        tilt_values = [1 / 1.2, 1.2]
        tiltable_assets_indices = list(range(self.n_assets))

        cov = np.eye(self.n_assets)
        R = self.gaussian_market_data.simulate_return_history(cov, self.n_dates)
        self.mva = MarketViewAllocator(R, R, np.zeros((0, self.n_assets)))

        self.tilted_beta_df = self.generate_tilt_dataset(
            tiltable_assets_indices, tilt_values
        )
        self.label_cols = [f"w {i + 1}" for i in range(self.n_assets)]
        self.labels_df = self.compute_labels(
            self.tilted_beta_df, label_cols=self.label_cols
        )

    def compute_labels(self, tilted_beta_df, label_cols):
        result = []
        for _, tilted_beta in tilted_beta_df.iterrows():
            w = self.mva.allocate(beta=tilted_beta.values, h=np.zeros((0,)))
            result.append(w)
        return pd.DataFrame(result, columns=label_cols)

    def generate_tilt_dataset(self, tiltable_assets_indices, tilt_values):
        tilted_beta_list = []
        tilted_beta_list.append(np.ones((self.n_assets,)))
        for tilt_index in tiltable_assets_indices:
            for tilt_value in tilt_values:
                tilted_beta = np.ones((self.n_assets,))
                tilted_beta[tilt_index] = tilt_value
                tilted_beta_list.append(tilted_beta)
        return pd.DataFrame(
            tilted_beta_list, columns=[f"beta {i+1}" for i in range(self.n_assets)]
        )

    def test_var_covar(self):
        display(Markdown("# Check the covariance of the simulated returns"))

        cov_true = np.eye(self.n_assets)
        R = self.gaussian_market_data.simulate_return_history(cov_true, self.n_dates)
        cov_sampled = np.cov(R.T)
        display(Markdown("## True covariance"))
        sns.heatmap(cov_true, annot=True, fmt=".2f")
        plt.show()
        display(Markdown("## Sample covariance"))
        sns.heatmap(cov_sampled, annot=True, fmt=".2f")
        plt.show()

    def test_tilts(self):
        display(Markdown("# Tilted betas and allocation weights"))

        n_train_examples, _ = self.tilted_beta_df.shape
        for i in range(n_train_examples):
            hist_df = pd.concat(
                [
                    self.tilted_beta_df.iloc[i, :]
                    .to_frame(name="value")
                    .assign(type="tilted beta"),
                    self.labels_df.iloc[i, :]
                    .to_frame(name="value")
                    .assign(type="weights"),
                ],
                axis=0,
            )
            hue_order = ["tilted beta", "weights"]
            hist_df.reset_index(inplace=True)
            hist_df.rename(columns={"index": "key"}, inplace=True)
            sns.barplot(hist_df, x="key", y="value", hue="type", hue_order=hue_order)
            plt.show()

    def test_kernel_explainer(self):
        display(
            Markdown(
                "Check the link https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/model_agnostic/Multioutput%20Regression%20SHAP.html"
            )
        )
        cov = np.eye(self.n_assets)
        R = self.gaussian_market_data.simulate_return_history(cov, self.n_dates)
        mva = MarketViewAllocator(R, R, np.zeros((0, self.n_assets)))

        train_df = self.tilted_beta_df
        explainer = KernelExplainer(mva, train_df, link="identity")

        display(Markdown("# SHAP values on the second train example"))
        test_series = self.tilted_beta_df.iloc[1, :]

        shap_values = explainer.shap_values(test_series)
        # shap.force_plot(explainer.expected_value[0], shap_values[0], test_series)
        for label_idx, label in enumerate(self.label_cols):
            print(f"weight {label}")
            shap.force_plot(
                base_value=explainer.expected_value[label_idx],
                shap_values=shap_values[label_idx],
                features=test_series,
                matplotlib=True,
                show=True,
            )


def main():
    experiment = Experiment()
    experiment.test_var_covar()
    experiment.test_tilts()
    experiment.test_kernel_explainer()


if __name__ == "__main__":
    main()

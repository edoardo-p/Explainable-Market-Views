import csv

from src.allocator import HistoricalMarketData, MarketViewAllocator
from src.common import (
    MACRO_ASSET_CLASS,
    MACRO_GEOGRAPHY,
    MICRO_ASSET_CLASS,
    MICRO_GEOGRAPHY,
    NAME,
)
from src.ticker import Ticker
from src.xai import OptimExplainer


def get_tickers(data_path: str) -> list[Ticker]:
    tickers = []
    with open(data_path) as f:
        reader = csv.DictReader(f)
        for line in reader:
            tickers.append(
                Ticker(
                    int(line["_id"]),
                    line[NAME],
                    line[MACRO_ASSET_CLASS],
                    line[MACRO_GEOGRAPHY],
                    line[MICRO_ASSET_CLASS],
                    line[MICRO_GEOGRAPHY],
                )
            )
    return tickers


def main():
    assets = get_tickers("data/qualities.csv")
    market_data = HistoricalMarketData("data/daily_return_mat.csv", weekends=False)
    R = market_data.get_returns_matrix()

    num_dates = R.shape[0]
    experiment = OptimExplainer(assets, num_dates)

    print("Experiment 1: Relative Constraints")
    experiment.add_constraint(MACRO_GEOGRAPHY, "Europe", ">", 0.1)
    experiment.add_constraint(MACRO_GEOGRAPHY, "Europe", "<", 0.1)
    G = experiment.constraints.generate_constraint_matrix()
    mva = MarketViewAllocator(R, R, G)
    experiment.compile(mva)
    print(experiment.explain())

    print("\nExperiment 2: Equality Constraint")
    experiment.clear()
    experiment.add_constraint(MACRO_GEOGRAPHY, "Europe", "=", 0.1)
    G = experiment.constraints.generate_constraint_matrix()
    mva = MarketViewAllocator(R, R, G)
    experiment.compile(mva)
    print(experiment.explain())


if __name__ == "__main__":
    main()

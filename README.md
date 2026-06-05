# Market View Allocator with XAI

This repository implements a portfolio allocation system that incorporates market views and constraints, with a specific focus on **Explainable AI (XAI)**. It uses SHAP (SHapley Additive exPlanations) to decompose the final portfolio weights and attribute them to specific market views (tilts) or portfolio constraints.

## Overview

The core goal of this project is to move beyond "black-box" optimization. When a portfolio allocator changes the weights of assets based on a set of constraints or market views, it can be difficult to pinpoint exactly *why* a specific asset's weight increased or decreased. 

By integrating `shap.KernelExplainer`, this system treats the allocation process as a model and explains the contribution of each input (asset betas and constraint thresholds) to the resulting allocation.

## Key Features

- **Market View Allocation**: Allocates assets based on simulated or historical return data and specified market views.
- **Flexible Constraint System**: Supports various constraint types (e.g., geographic or asset-class limits) using relational operators (`>`, `<`, `=`).
- **XAI Integration**: 
    - Uses `OptimExplainer` to wrap the allocation logic.
    - Generates SHAP values to attribute weight changes to specific inputs.
    - Provides a DataFrame representation of "contributions," showing how much each constraint or beta tilt influenced each asset's final weight.
- **Synthetic Data Generation**: Includes tools for simulating Gaussian market data for testing and benchmarking.

## Project Structure

- `src/main.py`: The entry point for running experiments and demonstrations.
- `src/xai.py`: Implementation of the `OptimExplainer` class, handling the SHAP integration.
- `src/allocator.py`: Logic for the `MarketViewAllocator` and market data simulation.
- `src/constraints.py`: Management of portfolio constraints and constraint matrix generation.
- `src/ticker.py`: Definition of the `Ticker` asset class and its metadata.
- `src/common.py`: Shared constants and utility definitions.
- `src/misc/`: Contains home-brewed OptNet implementations (PyTorch/NumPy) and Jupyter notebooks for further analysis.

## Getting Started

### Prerequisites

Ensure you have Python 3.10+ installed. It is recommended to use `uv` or `pip` for dependency management.

### Installation

```bash
# If using uv
uv sync

# Or using pip
pip install -r requirements.txt # (if applicable, otherwise check pyproject.toml)
```

### Running the Demo

To run the default experiment and see the SHAP explanations in the console:

```bash
python -m src.main
```

## How it Works

1. **Input**: The system takes asset metadata (from `data/qualities.csv`) and a set of "tilts" (beta adjustments) and constraints.
2. **Allocation**: The `MarketViewAllocator` solves for the optimal weights given the returns and constraints.
3. **Explanation**: The `OptimExplainer` samples the allocator's behavior around a background dataset and calculates the Shapley values for the inputs, allowing you to see, for example, exactly how much a "Europe > 10%" constraint shifted weights away from US assets.
```
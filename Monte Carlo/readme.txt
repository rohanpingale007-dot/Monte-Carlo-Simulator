# Actuarial Monte Carlo Simulation and Portfolio Risk Analysis

A Python-based actuarial and quantitative finance project designed for actuarial science students, internship applications, and GitHub portfolios.

---

## Features

### Monte Carlo Simulation

* Portfolio growth simulation
* Monthly contributions
* Probability of reaching target wealth
* Percentile analysis

### Portfolio Analytics

* Multi-asset portfolios
* Correlation matrices
* Cholesky decomposition
* Portfolio return and volatility calculations

### Risk Metrics

* Sharpe Ratio
* Sortino Ratio
* Value at Risk (VaR)
* Conditional Value at Risk (CVaR)
* Maximum Drawdown
* Downside Deviation

### Retirement Planning

* Wealth accumulation
* Increasing contributions
* Probability of achieving retirement goals

### Insurance Claim Modeling

Frequency models:

* Poisson

Severity models:

* Gamma
* Lognormal
* Exponential

Aggregate loss analysis:

* Expected loss
* Variance
* Standard deviation
* Tail probabilities

### Portfolio Optimization

* Random portfolios
* Efficient Frontier
* Minimum Variance Portfolio
* Maximum Sharpe Portfolio

### Visualization

* Histograms
* Density plots
* Boxplots
* Spaghetti plots
* Fan charts
* Correlation heatmaps
* Interactive Plotly charts

---

## Mathematical Foundations

Portfolio Return

E(Rₚ) = wᵀμ

Portfolio Variance

σ² = wᵀΣw

Sharpe Ratio

Sharpe = (Rₚ − Rf)/σₚ

Compound Poisson Model

N ~ Poisson(λ)

Aggregate Loss

S = ΣXi

---

## Project Structure

```
actuarial_monte_carlo/
│
├── main.py
├── simulation.py
├── assets.py
├── portfolio.py
├── risk_metrics.py
├── visualization.py
├── retirement.py
├── claims.py
├── optimization.py
├── utils.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run

```bash
python main.py
```

---

## Libraries Used

* NumPy
* Pandas
* SciPy
* Matplotlib
* Seaborn
* Plotly
* OpenPyXL
* Tabulate

---

## Future Extensions

* Stress Testing
* Inflation Modeling
* Scenario Analysis
* Excel and CSV Export
* Streamlit Dashboard
* Efficient Frontier Animation
* CAPM
* Black-Scholes Option Pricing
* Geometric Brownian Motion
* Ruin Theory

---

## Author

Actuarial Science and Quantitative Finance Project

Built using Python for actuarial analytics, risk management, and portfolio optimization.

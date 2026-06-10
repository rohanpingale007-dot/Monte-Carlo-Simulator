import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from simulation import MonteCarloEngine

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Actuarial Analytics Platform",
    page_icon="TXT",
    layout="wide"
)

st.title("Actuarial Analytics Platform")

st.markdown(
    """
    Monte Carlo Simulation • Retirement Planning • Claims Modelling • Portfolio Optimization
    """
)

# ---------------------------------------------------
# TABS
# ---------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Portfolio Simulation",
        "Retirement Planning",
        "Claim Modelling",
        "Optimization"
    ]
)

# ===================================================
# TAB 1
# ===================================================

with tab1:

    st.header("Monte Carlo Portfolio Simulation")

    col1, col2 = st.columns(2)

    with col1:

        initial_investment = st.number_input(
            "Initial Investment",
            value=100000
        )

        monthly_contribution = st.number_input(
            "Monthly Contribution",
            value=5000
        )

        years = st.slider(
            "Years",
            1,
            50,
            30
        )

    with col2:

        mean_return = st.slider(
            "Expected Return",
            0.00,
            0.20,
            0.10
        )

        volatility = st.slider(
            "Volatility",
            0.01,
            0.50,
            0.15
        )

        simulations = st.slider(
            "Number of Simulations",
            1000,
            50000,
            10000
        )

    if st.button("Run Simulation"):

        engine = MonteCarloEngine(
            initial_investment=initial_investment,
            mean_return=mean_return,
            volatility=volatility,
            years=years,
            simulations=simulations,
            monthly_contribution=monthly_contribution
        )

        paths = engine.run_simulation()

        final_values = engine.get_final_values()

        stats = engine.summary_statistics()

        st.subheader("Summary Statistics")

        st.write(stats)

        # -----------------------------------------
        # Histogram
        # -----------------------------------------

        st.subheader("Distribution of Final Values")

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.hist(
            final_values,
            bins=50
        )

        ax.set_xlabel(
            "Final Portfolio Value"
        )

        ax.set_ylabel(
            "Frequency"
        )

        st.pyplot(fig)

        # -----------------------------------------
        # Fan Chart
        # -----------------------------------------

        st.subheader(
            "Fan Chart"
        )

        p5 = np.percentile(
            paths,
            5,
            axis=1
        )

        p50 = np.percentile(
            paths,
            50,
            axis=1
        )

        p95 = np.percentile(
            paths,
            95,
            axis=1
        )

        x = np.arange(
            paths.shape[0]
        )

        fig2, ax2 = plt.subplots(
            figsize=(12, 6)
        )

        ax2.fill_between(
            x,
            p5,
            p95,
            alpha=0.3
        )

        ax2.plot(
            x,
            p50,
            linewidth=3
        )

        ax2.set_xlabel(
            "Months"
        )

        ax2.set_ylabel(
            "Portfolio Value"
        )

        st.pyplot(fig2)

# ===================================================
# PLACEHOLDERS
# ===================================================

with tab2:
    from retirement import RetirementPlanner


    st.header("Retirement Planning")

    col1, col2 = st.columns(2)

    with col1:

        current_age = st.number_input(
            "Current Age",
            min_value=18,
            max_value=80,
            value=19
        )

        retirement_age = st.number_input(
            "Retirement Age",
            min_value=current_age + 1,
            max_value=100,
            value=60
        )

        initial_investment = st.number_input(
            "Initial Investment",
            value=100000,
            key="retirement_initial"
        )

        monthly_contribution = st.number_input(
            "Monthly Contribution",
            value=10000,
            key="retirement_monthly"
        )

    with col2:

        annual_growth = st.slider(
            "Annual Contribution Growth",
            0.0,
            0.20,
            0.05
        )

        mean_return = st.slider(
            "Expected Return",
            0.00,
            0.20,
            0.10,
            key="ret_return"
        )

        volatility = st.slider(
            "Volatility",
            0.01,
            0.50,
            0.15,
            key="ret_vol"
        )

        target_corpus = st.number_input(
            "Target Corpus",
            value=50_000_000
        )

    if st.button(
        "Run Retirement Analysis"
    ):

        planner = RetirementPlanner(
            current_age=current_age,
            retirement_age=retirement_age,
            initial_investment=initial_investment,
            monthly_contribution=monthly_contribution,
            annual_contribution_growth=annual_growth,
            mean_return=mean_return,
            volatility=volatility,
            simulations=10000
        )

        paths = planner.run_simulation()

        summary = planner.summary(
            target_corpus
        )

        st.subheader(
            "Retirement Summary"
        )

        st.write(summary)

        st.metric(
            "Probability of Success",
            f"{summary['Probability of Success']:.2%}"
        )

        # Wealth distribution
        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.hist(
            planner.final_values,
            bins=50
        )

        ax.set_title(
            "Distribution of Retirement Wealth"
        )

        st.pyplot(fig)

        # Fan chart
        p5 = np.percentile(
            paths,
            5,
            axis=1
        )

        p50 = np.percentile(
            paths,
            50,
            axis=1
        )

        p95 = np.percentile(
            paths,
            95,
            axis=1
        )

        x = np.arange(
            paths.shape[0]
        )

        fig2, ax2 = plt.subplots(
            figsize=(12, 6)
        )

        ax2.fill_between(
            x,
            p5,
            p95,
            alpha=0.3
        )

        ax2.plot(
            x,
            p50,
            linewidth=3
        )

        ax2.set_title(
            "Retirement Wealth Fan Chart"
        )

        st.pyplot(fig2)

with tab3:
    from claims import ClaimSimulator

    st.header("Insurance Claim Modelling")

    col1, col2 = st.columns(2)

    with col1:

        simulations = st.slider(
            "Simulations",
            1000,
            50000,
            10000,
            key="claim_sim"
        )

        frequency_lambda = st.slider(
            "Poisson Lambda",
            1,
            100,
            40
        )

        severity_distribution = st.selectbox(
            "Severity Distribution",
            [
                "gamma",
                "lognormal",
                "exponential"
            ]
        )

    with col2:

        gamma_shape = st.number_input(
            "Gamma Shape",
            value=2.0
        )

        gamma_scale = st.number_input(
            "Gamma Scale",
            value=15000.0
        )

        threshold = st.number_input(
            "Loss Threshold",
            value=2_000_000.0
        )

    if st.button(
        "Run Claim Simulation"
    ):

        model = ClaimSimulator(
            simulations=simulations,
            frequency_lambda=frequency_lambda,
            severity_distribution=severity_distribution,
            gamma_shape=gamma_shape,
            gamma_scale=gamma_scale
        )

        losses = model.run_simulation()

        summary = model.summary()

        st.subheader(
            "Summary Statistics"
        )

        st.write(
            summary
        )

        probability = (
            model.probability_exceeding(
                threshold
            )
        )

        st.metric(
            "Probability Loss Exceeds Threshold",
            f"{probability:.2%}"
        )

        # -------------------------------
        # Aggregate Loss Histogram
        # -------------------------------

        st.subheader(
            "Aggregate Loss Distribution"
        )

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.hist(
            losses,
            bins=50
        )

        ax.set_xlabel(
            "Aggregate Loss"
        )

        ax.set_ylabel(
            "Frequency"
        )

        ax.set_title(
            "Aggregate Claim Distribution"
        )

        st.pyplot(fig)

        # -------------------------------
        # Percentiles
        # -------------------------------

        percentiles = model.percentiles()

        st.subheader(
            "Loss Percentiles"
        )

        st.write(
            percentiles
        )

        # -------------------------------
        # Boxplot
        # -------------------------------

        fig2, ax2 = plt.subplots(
            figsize=(10, 2)
        )

        ax2.boxplot(
            losses,
            vert=False
        )

        ax2.set_title(
            "Aggregate Loss Boxplot"
        )

        st.pyplot(
            fig2
        )

with tab4:
    import streamlit as st

    from optimization import PortfolioOptimizer


    st.header("Portfolio Optimization")

    col1, col2 = st.columns(2)

    with col1:

        equity_return = st.slider(
            "Equity Expected Return",
            0.00,
            0.25,
            0.12
        )

        bond_return = st.slider(
            "Bond Expected Return",
            0.00,
            0.15,
            0.06
        )

        gold_return = st.slider(
            "Gold Expected Return",
            0.00,
            0.20,
            0.08
        )

    with col2:

        equity_vol = st.slider(
            "Equity Volatility",
            0.01,
            0.50,
            0.18
        )

        bond_vol = st.slider(
            "Bond Volatility",
            0.01,
            0.20,
            0.07
        )

        gold_vol = st.slider(
            "Gold Volatility",
            0.01,
            0.30,
            0.15
        )

    if st.button(
        "Optimize Portfolio"
    ):

        expected_returns = np.array([
            equity_return,
            bond_return,
            gold_return
        ])

        volatilities = np.array([
            equity_vol,
            bond_vol,
            gold_vol
        ])

        correlation_matrix = np.array(
            [
                [1.0, 0.30, 0.20],
                [0.30, 1.0, 0.10],
                [0.20, 0.10, 1.0]
            ]
        )

        covariance_matrix = (
            np.outer(
                volatilities,
                volatilities
            )
            * correlation_matrix
        )

        optimizer = PortfolioOptimizer(
            expected_returns,
            covariance_matrix
        )

        results, weights_record = (
            optimizer.random_portfolios(
                10000
            )
        )

        min_weights, min_stats = (
            optimizer.minimum_variance_portfolio()
        )

        max_weights, max_stats = (
            optimizer.maximum_sharpe_portfolio()
        )

        st.subheader(
            "Maximum Sharpe Portfolio"
        )

        st.write(
            {
                "Equity Weight":
                    max_weights[0],

                "Bond Weight":
                    max_weights[1],

                "Gold Weight":
                    max_weights[2],

                "Expected Return":
                    max_stats[0],

                "Volatility":
                    max_stats[1],

                "Sharpe Ratio":
                    max_stats[2]
            }
        )

        st.subheader(
            "Minimum Variance Portfolio"
        )

        st.write(
            {
                "Equity Weight":
                    min_weights[0],

                "Bond Weight":
                    min_weights[1],

                "Gold Weight":
                    min_weights[2],

                "Expected Return":
                    min_stats[0],

                "Volatility":
                    min_stats[1],

                "Sharpe Ratio":
                    min_stats[2]
            }
        )

        # -----------------------------------
        # Efficient Frontier
        # -----------------------------------

        st.subheader(
            "Efficient Frontier"
        )

        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        scatter = ax.scatter(
            results[1],
            results[0],
            c=results[2],
            alpha=0.5
        )

        plt.colorbar(
            scatter,
            label="Sharpe Ratio"
        )

        # Max Sharpe

        ax.scatter(
            max_stats[1],
            max_stats[0],
            marker="*",
            s=500,
            label="Maximum Sharpe"
        )

        # Min Variance

        ax.scatter(
            min_stats[1],
            min_stats[0],
            marker="*",
            s=500,
            label="Minimum Variance"
        )

        ax.set_xlabel(
            "Volatility"
        )

        ax.set_ylabel(
            "Expected Return"
        )

        ax.set_title(
            "Efficient Frontier"
        )

        ax.legend()

        st.pyplot(
            fig
        )
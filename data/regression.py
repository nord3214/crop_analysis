import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from linearmodels import PanelOLS

from data.analysis import FIGURES_DIR, MONTH_PRCPT_DICT, MONTH_TAVG_DICT, TABLES_DIR

SUMMARY_LOG_PATH = TABLES_DIR / "regression_summaries.txt"
QUADRATIC_RESULTS_PATH = TABLES_DIR / "quadratic_results.csv"
ROBUSTNESS_RESULTS_PATH = TABLES_DIR / "robustness_sparse_counties.csv"

# natural break in the data: dropped counties have 1-6 years, all others 17+
MIN_YEARS_PER_COUNTY = 10


def run_panel_regression_monthly(df: pd.DataFrame, exog_vars_names: list):
    df = df.copy()
    df.set_index(["region_name", "year"], inplace=True)

    dep_var_names = ["yield_lb_acre"]

    exog_vars = df[exog_vars_names]
    dep_var = df[dep_var_names]

    model = PanelOLS(dep_var, exog_vars, entity_effects=True, time_effects=True)

    # cluster standard errors by entity (region_name) because differences are likely correlated within regions over time
    results = model.fit(cov_type="clustered", cluster_entity=True)

    print(results.summary)

    return results


def drop_sparse_counties(df: pd.DataFrame, min_years: int) -> pd.DataFrame:
    years_per_county = df.groupby("region_name")["year"].transform("count")
    return df[years_per_county >= min_years].copy()


def add_centered_square(df: pd.DataFrame, var: str) -> None:
    df[f"{var}_squared"] = (df[var] - df[var].mean()) ** 2


def summarize_quadratic(results, df: pd.DataFrame, var: str) -> dict:
    linear = results.params[var]
    squared = results.params[f"{var}_squared"]
    mean = df[var].mean()
    # the linear term is uncentered and the squared term centered, so the vertex is shifted by the mean
    vertex = mean - linear / (2 * squared)

    return {
        "variable": var,
        "linear_coef": linear,
        "linear_pvalue": results.pvalues[var],
        "squared_coef": squared,
        "squared_pvalue": results.pvalues[f"{var}_squared"],
        "mean": mean,
        "vertex": vertex,
        "vertex_type": "maximum" if squared < 0 else "minimum",
        "observed_min": df[var].min(),
        "observed_max": df[var].max(),
        "vertex_in_range": df[var].min() <= vertex <= df[var].max(),
        "share_above_vertex": (df[var] > vertex).mean(),
    }


def plot_quadratic_effect(results, df: pd.DataFrame, var: str, xlabel: str, fname: str) -> None:
    """Fitted yield change relative to an average month, with 95% CI, over the observed range only."""
    terms = [var, f"{var}_squared"]
    linear, squared = results.params[terms]
    cov = results.cov.loc[terms, terms].values
    mean = df[var].mean()

    x = np.linspace(df[var].min(), df[var].max(), 200)
    deviation = x - mean
    effect = linear * deviation + squared * deviation**2
    gradient = np.column_stack([deviation, deviation**2])
    se = np.sqrt(np.einsum("ij,jk,ik->i", gradient, cov, gradient))
    lower, upper = effect - 1.96 * se, effect + 1.96 * se

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, effect, color="tab:blue", label="Fitted effect")
    ax.fill_between(x, lower, upper, color="tab:blue", alpha=0.2, label="95% CI")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.plot(df[var], np.full(len(df), lower.min()), "|", color="gray", alpha=0.6, label="Observations")

    vertex = mean - linear / (2 * squared)
    if squared < 0 and x.min() <= vertex <= x.max():
        share_above = (df[var] > vertex).mean()
        ax.axvline(vertex, color="tab:red", linestyle="--", label=f"Optimum = {vertex:.0f}")
        ax.axvspan(vertex, x.max(), color="gray", alpha=0.15, label=f"Beyond optimum ({share_above:.1%} of obs.)")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Change in yield vs. average (lb/acre)")
    ax.set_title(f"Fitted quadratic effect of {xlabel} on peanut yield")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname)
    plt.close(fig)


if __name__ == "__main__":

    print("Running panel regression...")

    monthly_panel_df = pd.read_csv(TABLES_DIR / "pivoted_monthly_weather.csv")

    # 7 prcp months and 7 tavg months (Apr-Oct)
    monthly_vars = list(MONTH_TAVG_DICT.values()) + list(MONTH_PRCPT_DICT.values())

    baseline_results = run_panel_regression_monthly(monthly_panel_df, ["prcp_total", "tavg_mean"])
    monthly_results = run_panel_regression_monthly(monthly_panel_df, monthly_vars)

    quadratic_vars = ["prcp_oct", "tavg_apr"]
    quadratic_exog = monthly_vars + [f"{var}_squared" for var in quadratic_vars]
    quadratic_panel_df = monthly_panel_df.copy()
    for var in quadratic_vars:
        add_centered_square(quadratic_panel_df, var)
    quad_results = run_panel_regression_monthly(quadratic_panel_df, quadratic_exog)

    # robustness: re-estimate Models 2 and 3 without counties that have too few years for within-county comparisons
    robust_panel_df = drop_sparse_counties(monthly_panel_df, MIN_YEARS_PER_COUNTY)
    for var in quadratic_vars:
        add_centered_square(robust_panel_df, var)
    robust_monthly_results = run_panel_regression_monthly(robust_panel_df, monthly_vars)
    robust_quad_results = run_panel_regression_monthly(robust_panel_df, quadratic_exog)

    with open(SUMMARY_LOG_PATH, "w", encoding="utf-8") as f:
        for name, results in [
            ("Model 1: growing-season totals", baseline_results),
            ("Model 2: monthly", monthly_results),
            ("Model 3: monthly + quadratic (prcp_oct, tavg_apr)", quad_results),
            (f"Robustness Model 2: counties with >= {MIN_YEARS_PER_COUNTY} years", robust_monthly_results),
            (f"Robustness Model 3: counties with >= {MIN_YEARS_PER_COUNTY} years", robust_quad_results),
        ]:
            f.write(f"{name}\n{results.summary}\n\n")

    quadratic_terms = quadratic_vars + [f"{var}_squared" for var in quadratic_vars]
    robustness_rows = []
    for model, sample, results, terms in [
        ("Model 2", "full", monthly_results, quadratic_vars),
        ("Model 2", "dense counties", robust_monthly_results, quadratic_vars),
        ("Model 3", "full", quad_results, quadratic_terms),
        ("Model 3", "dense counties", robust_quad_results, quadratic_terms),
    ]:
        for term in terms:
            robustness_rows.append({
                "model": model,
                "sample": sample,
                "n_obs": results.nobs,
                "term": term,
                "coef": results.params[term],
                "pvalue": results.pvalues[term],
            })
    robustness_summary = pd.DataFrame(robustness_rows)
    robustness_summary.to_csv(ROBUSTNESS_RESULTS_PATH, index=False)
    print(robustness_summary)

    quadratic_summary = pd.DataFrame(
        [summarize_quadratic(quad_results, quadratic_panel_df, var) for var in quadratic_vars]
    )
    quadratic_summary.to_csv(QUADRATIC_RESULTS_PATH, index=False)
    print(quadratic_summary.T)

    plot_quadratic_effect(
        quad_results, quadratic_panel_df, "prcp_oct", "October precipitation (mm)", "quadratic_prcp_oct.png"
    )
    plot_quadratic_effect(
        quad_results, quadratic_panel_df, "tavg_apr", "April mean temperature (C)", "quadratic_tavg_apr.png"
    )

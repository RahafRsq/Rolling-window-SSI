from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = """
TOTAL_ASSETS TOTAL_EQUITY TOTAL_LIAB TOTAL_DEBT CASH_EQUIV_CALC
NET_INC EBIT TOTAL_REV TOTAL_EXP INCOME_STATEMENT_INT_EXP
EPS_AFTER_EXTRA RATIOS_DIL_EPS_AFTER_EXTRA CF_FROM_OPER_ACTV DIV_PAID INC_TAXES_PAID
ROA ROE NIM_PROXY SPREAD EBIT_MARGIN
NET_PROFIT_MARGIN COST_TO_INCOME OCF_TO_ASSETS EQUITY_MULTIPLIER EQUITY_RATIO
DEBT_TO_EQUITY DEBT_TO_ASSETS LIAB_TO_ASSETS INT_BURDEN INT_EXP_TO_REV
CASH_TO_ASSETS DIV_PAYOUT_RATIO LOG_TOTAL_ASSETS EFF_TAX_RATE EPS_GROWTH
REVENUE_GROWTH ASSET_GROWTH NI_GROWTH EQUITY_GROWTH DEBT_GROWTH
FIRM_AGE
""".split()
TARGETS = ("FUTURE_ROA", "FUTURE_ROE_CLIPPED")


def load_panel(path: Path, features: list[str], require_entities: bool) -> pd.DataFrame:
    # Read the required columns and exclude 2025 to match the original analysis.
    columns = ["YEAR", "FUTURE_ROA", "FUTURE_ROE", *features]
    if require_entities:
        columns.append("SNL_INSTN_KEY")
    panel = pd.read_csv(path, usecols=columns).replace([np.inf, -np.inf], np.nan)
    panel = panel.loc[panel["YEAR"].notna() & panel["YEAR"].ne(2025)].copy()
    bounds = panel["FUTURE_ROE"].quantile([0.01, 0.99])
    panel["FUTURE_ROE_CLIPPED"] = panel["FUTURE_ROE"].clip(*bounds)
    return panel


def synthetic_panel(seed: int = 42) -> pd.DataFrame:
    # Generate synthetic data independently of the study data.
    rng = np.random.default_rng(seed)
    years = np.repeat(np.arange(2012, 2024), 48)
    values = rng.standard_normal((len(years), len(FEATURES)))
    driver = np.where(years < 2020, values[:, 0], values[:, 1])
    panel = pd.DataFrame(values, columns=FEATURES)
    panel["YEAR"] = years
    panel["SNL_INSTN_KEY"] = np.tile(np.arange(48), len(years) // 48)
    panel["FUTURE_ROA"] = 0.8 * driver + rng.normal(0, 0.35, len(years))
    panel["FUTURE_ROE_CLIPPED"] = 0.6 * driver + rng.normal(0, 0.5, len(years))
    return panel

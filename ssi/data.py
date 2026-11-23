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

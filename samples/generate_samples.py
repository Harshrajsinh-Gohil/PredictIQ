"""Generate the synthetic sample datasets used in the PredictIQ docs and demos.

Both datasets are fully synthetic, created with NumPy random generators and
fixed seeds. They contain no real people, companies or transactions. They are
released under CC0-1.0 (public domain dedication).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def make_customer_churn(n: int = 420, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    monthly = np.round(rng.uniform(15, 120, n), 2)
    support_calls = rng.poisson(1.2, n)
    plan = rng.choice(["basic", "standard", "premium"], n, p=[0.4, 0.4, 0.2])
    contract = rng.choice(["monthly", "annual"], n, p=[0.65, 0.35])
    late_payments = rng.binomial(4, 0.18, n)
    plan_effect = np.where(plan == "basic", 0.35, np.where(plan == "standard", 0.0, -0.4))
    risk = (
        -0.045 * tenure
        + 0.012 * monthly
        + 0.45 * support_calls
        + 0.5 * late_payments
        + plan_effect
        + np.where(contract == "monthly", 0.9, -0.7)
        + rng.normal(0, 0.75, n)
        - 1.1
    )
    churned = (risk > 0).astype(int)
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i + 1:05d}" for i in range(n)],
            "tenure_months": tenure,
            "monthly_charge": monthly,
            "support_calls": support_calls,
            "late_payments": late_payments,
            "plan": plan,
            "contract": contract,
            "churned": churned,
        }
    )
    return df


def make_house_prices(n: int = 360, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area_sqft = np.round(rng.uniform(450, 3200, n), 0)
    bedrooms = np.clip(np.round(area_sqft / 650 + rng.normal(0, 0.7, n)), 1, 6).astype(int)
    age_years = rng.integers(0, 60, n)
    city = rng.choice(["Riverton", "Lakeside", "Hillcrest", "Northport"], n, p=[0.35, 0.25, 0.25, 0.15])
    city_effect = {"Riverton": 0.0, "Lakeside": 28.0, "Hillcrest": 14.0, "Northport": -9.0}
    condition = rng.choice(["fair", "good", "excellent"], n, p=[0.2, 0.55, 0.25])
    cond_effect = {"fair": -12.0, "good": 0.0, "excellent": 18.0}
    price = (
        62.0
        + 0.085 * area_sqft
        + 7.5 * bedrooms
        - 0.55 * age_years
        + np.array([city_effect[c] for c in city])
        + np.array([cond_effect[c] for c in condition])
        + rng.normal(0, 11.0, n)
    )
    df = pd.DataFrame(
        {
            "listing_id": [f"LIST-{i + 1:05d}" for i in range(n)],
            "area_sqft": area_sqft.astype(int),
            "bedrooms": bedrooms,
            "age_years": age_years,
            "city": city,
            "condition": condition,
            "price_thousand": np.round(price, 1),
        }
    )
    return df


def main() -> None:
    churn = make_customer_churn()
    churn.to_csv(HERE / "customer_churn_synthetic.csv", index=False)
    prices = make_house_prices()
    prices.to_csv(HERE / "house_prices_synthetic.csv", index=False)
    print(f"customer_churn_synthetic.csv: {len(churn)} rows, {churn.shape[1]} columns, churn rate {churn['churned'].mean():.1%}")
    print(f"house_prices_synthetic.csv: {len(prices)} rows, {prices.shape[1]} columns, mean price {prices['price_thousand'].mean():.1f}k")


if __name__ == "__main__":
    main()

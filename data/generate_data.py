"""
Synthetic UK-style loan application dataset generator.

Generates a realistic-looking credit application dataset with:
- Financial features that drive probability of default (PD)
- A protected attribute (gender) used ONLY for fairness auditing,
  never as a model input -> lets us demonstrate proxy-discrimination
  detection (Fairlearn) even when the sensitive feature is excluded
  from training.

Run:
    python data/generate_data.py --n 8000 --out data/loan_applications.csv
"""
import argparse
import numpy as np
import pandas as pd


def generate(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 75, n)
    gender = rng.choice(["Male", "Female"], size=n, p=[0.51, 0.49])  # protected attr, audit-only

    annual_income = rng.normal(34000, 14000, n).clip(9000, 180000)
    employment_length_yrs = rng.gamma(2.2, 2.3, n).clip(0, 40)

    credit_history_len_yrs = rng.gamma(3.0, 2.2, n).clip(0, 45)
    credit_utilisation_pct = rng.beta(2.2, 2.8, n) * 100  # % of available credit used
    num_late_payments_2yr = rng.poisson(0.6, n)
    num_open_accounts = rng.integers(0, 15, n)

    savings_balance = rng.gamma(1.6, 1500, n)
    monthly_debt_payments = (rng.beta(2, 5, n) * 0.5) * (annual_income / 12)

    loan_amount = rng.normal(12000, 7000, n).clip(1000, 60000)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], size=n)

    dti = (monthly_debt_payments * 12) / annual_income  # debt-to-income
    monthly_income = annual_income / 12
    installment = loan_amount / loan_term_months
    payment_to_income = installment / monthly_income

    def z(x):
        x = np.asarray(x, dtype=float)
        return (x - x.mean()) / (x.std() + 1e-9)

    # ---- True (latent) risk model used only to LABEL the data ----
    # Standardised (z-scored) drivers so each term's contribution is comparable
    # regardless of raw units — coefficients set so signal clearly dominates
    # noise (target AUC ~0.80-0.88), while still leaving irreducible randomness
    # (real defaults are never perfectly predictable). Gender is NOT a causal driver.
    region_deprivation_index = rng.beta(2.0, 2.0, n)

    logit = (
        -1.85
        + 0.85 * z(credit_utilisation_pct)
        + 0.75 * z(dti)
        + 0.70 * z(payment_to_income)
        + 0.55 * z(num_late_payments_2yr)
        - 0.45 * z(credit_history_len_yrs)
        - 0.35 * z(np.log1p(savings_balance))
        - 0.20 * z(employment_length_yrs)
        + 0.10 * z(num_open_accounts)
        - 0.10 * z(age)
        + 0.25 * z(region_deprivation_index)  # excluded proxy channel -> mild disparate impact
        + rng.normal(0, 0.75, n)  # irreducible idiosyncratic noise
    )

    pd_true = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, pd_true)

    df = pd.DataFrame({
        "applicant_id": [f"APP{100000+i}" for i in range(n)],
        "age": age,
        "gender": gender,  # kept for audit only
        "annual_income_gbp": annual_income.round(0),
        "employment_length_yrs": employment_length_yrs.round(1),
        "credit_history_len_yrs": credit_history_len_yrs.round(1),
        "credit_utilisation_pct": credit_utilisation_pct.round(1),
        "num_late_payments_2yr": num_late_payments_2yr,
        "num_open_accounts": num_open_accounts,
        "savings_balance_gbp": savings_balance.round(0),
        "monthly_debt_payments_gbp": monthly_debt_payments.round(0),
        "loan_amount_gbp": loan_amount.round(0),
        "loan_term_months": loan_term_months,
        "debt_to_income": dti.round(3),
        "payment_to_income": payment_to_income.round(3),
        "region_deprivation_index": region_deprivation_index.round(3),
        "default": default,
    })
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8000)
    parser.add_argument("--out", type=str, default="data/loan_applications.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate(args.n, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(f"Default rate: {df['default'].mean():.2%}")

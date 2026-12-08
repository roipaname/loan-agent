"""Tools the agent can call: one retrieval tool + three deterministic calculators.

Rule of thumb: policy *wording* comes from retrieval; *numbers that must be exact*
come from code. LLMs are good at deciding what to calculate, bad at doing arithmetic.
"""

from loguru import logger

from src.config import PRIME_RATE
from src.retrieval.retrieve import retrieve

# ---------- implementations ----------


def search_policy(query: str) -> dict:
    hits = retrieve(query)
    return {
        "results": [
            {"id": c["id"], "score": c["score"], "text": c["text"]} for c in hits
        ]
    }


# Encoded from 02_credit_scoring_and_risk_bands.md
RISK_BANDS = [
    # (min score, band, margin over prime, max amount, max term months, max DTI)
    (750, "A", 2.0, 250_000, 72, 0.45),
    (700, "B", 5.0, 250_000, 72, 0.40),
    (660, "C", 9.0, 150_000, 72, 0.40),
    (620, "D", 14.0, 60_000, 48, 0.40),
]


def get_risk_band(credit_score: int) -> dict:
    for min_score, band, margin, max_amount, max_term, max_dti in RISK_BANDS:
        if credit_score >= min_score:
            return {
                "band": band,
                "annual_rate_pct": round(PRIME_RATE + margin, 2),
                "rate_formula": f"prime ({PRIME_RATE}%) + {margin}%",
                "max_unsecured_amount": max_amount,
                "max_term_months": max_term,
                "max_dti": max_dti,
            }
    if credit_score >= 580:
        return {
            "band": "E",
            "eligible_unsecured": False,
            "note": "Score 580-619: only a loan secured against a paid-up vehicle is possible.",
        }
    return {
        "band": "E",
        "eligible_unsecured": False,
        "note": "Score below 580: declined automatically.",
    }


def calculate_monthly_repayment(
    principal: float, annual_rate_pct: float, months: int
) -> dict:
    if principal <= 0 or months <= 0 or annual_rate_pct < 0:
        raise ValueError(
            "principal and months must be positive, rate must not be negative"
        )
    r = annual_rate_pct / 100 / 12
    instalment = (
        principal / months if r == 0 else principal * r / (1 - (1 + r) ** -months)
    )
    total = instalment * months
    return {
        "monthly_instalment": round(instalment, 2),
        "total_repaid": round(total, 2),
        "total_interest": round(total - principal, 2),
        "note": "Excludes the R69 monthly service fee and any credit life insurance.",
    }


def check_affordability(
    gross_monthly_income: float,
    net_monthly_income: float,
    existing_debt_repayments: float,
    new_instalment: float,
    risk_band: str,
) -> dict:
    """Rules from 03_affordability_assessment.md."""
    max_dti = 0.45 if risk_band.upper() == "A" else 0.40
    dti = (existing_debt_repayments + new_instalment) / gross_monthly_income
    expense_norm = 4500 + 0.10 * max(0.0, gross_monthly_income - 10_000)
    disposable = (
        net_monthly_income - existing_debt_repayments - new_instalment - expense_norm
    )

    reasons = []
    if dti > max_dti:
        reasons.append(
            f"DTI {dti:.1%} exceeds the {max_dti:.0%} limit for band {risk_band.upper()}"
        )
    if disposable < 2500:
        reasons.append(
            f"Disposable income R{disposable:,.0f} is below the R2,500 minimum"
        )
    return {
        "passes": not reasons,
        "dti": round(dti, 3),
        "max_dti": max_dti,
        "expense_norm": round(expense_norm, 2),
        "disposable_income": round(disposable, 2),
        "reasons": reasons,
    }


TOOLS = [
    {
        "name": "search_policy",
        "description": "Search Fynbos Lending's policy documents. Use for any question about rules, "
        "eligibility, fees, documents, hardship or procedures. Returns excerpts with ids to cite.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_risk_band",
        "description": "Look up the risk band, interest rate, maximum amount, maximum term and maximum "
        "debt-to-income ratio for a credit score.",
        "input_schema": {
            "type": "object",
            "properties": {"credit_score": {"type": "integer"}},
            "required": ["credit_score"],
        },
    },
    {
        "name": "calculate_monthly_repayment",
        "description": "Calculate the monthly instalment, total repaid and total interest for a loan. "
        "Always use this instead of doing the arithmetic yourself.",
        "input_schema": {
            "type": "object",
            "properties": {
                "principal": {"type": "number", "description": "Loan amount in rand"},
                "annual_rate_pct": {
                    "type": "number",
                    "description": "e.g. 15.75 for 15.75%",
                },
                "months": {"type": "integer"},
            },
            "required": ["principal", "annual_rate_pct", "months"],
        },
    },
    {
        "name": "check_affordability",
        "description": "Run Fynbos's affordability test (DTI limit and R2,500 minimum disposable income). "
        "new_instalment must be the STRESSED instalment: calculate it at the offered rate "
        "plus 2 percentage points.",
        "input_schema": {
            "type": "object",
            "properties": {
                "gross_monthly_income": {"type": "number"},
                "net_monthly_income": {"type": "number"},
                "existing_debt_repayments": {"type": "number"},
                "new_instalment": {"type": "number"},
                "risk_band": {"type": "string", "enum": ["A", "B", "C", "D"]},
            },
            "required": [
                "gross_monthly_income",
                "net_monthly_income",
                "existing_debt_repayments",
                "new_instalment",
                "risk_band",
            ],
        },
    },
]


REGISTRY = {
    "search_policy": search_policy,
    "get_risk_band": get_risk_band,
    "calculate_monthly_repayment": calculate_monthly_repayment,
    "check_affordability": check_affordability,
}


def run_tool(name: str, args: dict) -> tuple[dict, bool]:
    func = REGISTRY.get(name)
    if not func:
        return {"error": f"Unknown tool {name}"}, True

    try:
        return func(**args), False
    except Exception as e:
        logger.warning(f"Tool {name} failed: {e}")
        return {"error": str(e)}, True

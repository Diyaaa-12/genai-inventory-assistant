"""Shortage priority: which shortage should a manager look at first?

    priority score = sum over criteria of  weight_i x normalised criterion_i

Criteria (higher = more urgent for all four):
  1. shortage_ratio = order qty / reorder point          (how big the gap is)
  2. urgency        = lead time / days of cover          (>1: stock runs out before a delivery could arrive)
  3. criticality    = 1..5 from the service-level policy (how badly service suffers)
  4. stockout_cost  = shortage units x penalty per unit  (money at risk)

The weights are NOT hand-picked:
  * Cold start - Entropy Weight Method (EWM): a criterion that barely varies across
    today's shortages cannot help to rank them, so it gets a low weight; one that
    varies a lot gets a high weight. Objective, needs no opinions.
  * Learning - logistic regression on managers' approve/reject history: which
    criteria make a manager approve? Its positive coefficients become weights.
  * Blend: w = alpha x learned + (1 - alpha) x entropy, alpha grows with the number
    of decisions (0 below 30, capped at 0.8 so the data always keeps a say).

Why not AHP: it needs managers to fill in pairwise comparison judgements, which
are subjective and must be redone whenever criteria change. Why not fixed weights:
someone would have to justify every number, and they never adapt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from inventory_ai.db.models import Decision, WeightSet

CRITERIA = ["shortage_ratio", "urgency", "criticality", "stockout_cost"]
MIN_DECISIONS = 30      # below this, learned weights are not trusted (alpha = 0)
ALPHA_CAP = 0.8         # entropy always keeps at least 20%
MIN_DAYS_OF_COVER = 0.5  # floor so urgency never divides by zero


# ====================================================================== criteria

def criteria_table(plan: pd.DataFrame) -> pd.DataFrame:
    """Compute the four criteria for every item that needs an order (order_qty > 0)."""
    s = plan[plan["order_qty"] > 0].copy()
    s["shortage_ratio"] = s["order_qty"] / s["reorder_point"]
    s["urgency"] = s["lead_time_days"] / s["days_of_cover"].clip(lower=MIN_DAYS_OF_COVER)
    s["criticality"] = s["criticality"].astype(float)
    s["stockout_cost"] = s["shortage_units"] * s["stockout_penalty"]
    return s.reset_index(drop=True)


def min_max(df: pd.DataFrame) -> pd.DataFrame:
    """Scale each column to 0..1: (x - min) / (max - min). A constant column becomes 0."""
    rng = df.max() - df.min()
    return ((df - df.min()) / rng.replace(0, np.nan)).fillna(0.0)


# ====================================================================== entropy weights

@dataclass
class EntropyResult:
    """Every intermediate step, so the UI can show the calculation."""
    normalised: pd.DataFrame     # x'_ij = min-max scaled criteria
    proportions: pd.DataFrame    # p_ij = x'_ij / sum_i x'_ij
    entropy: pd.Series           # e_j = -(1 / ln n) x sum_i p_ij ln p_ij
    divergence: pd.Series        # d_j = 1 - e_j (how much information criterion j carries)
    weights: pd.Series           # w_j = d_j / sum_j d_j
    note: str = ""


def entropy_weights(criteria: pd.DataFrame) -> EntropyResult:
    """Entropy Weight Method on the rows (shortages) x columns (CRITERIA).

    Small example with 3 shortages and 2 criteria:
        urgency     normalised [0, 0.5, 1] -> p = [0, 1/3, 2/3] -> e = 0.58 -> d = 0.42
        criticality [5, 5, 5] -> normalised [0, 0, 0] -> no variation -> e = 1.00 -> d = 0
        weights: urgency 1.0, criticality 0.0 (all items equally critical: no help in ranking)
    """
    x = criteria[CRITERIA].astype(float)
    n = len(x)
    if n < 2:
        equal = pd.Series(1 / len(CRITERIA), index=CRITERIA)
        return EntropyResult(x, x, equal * 0, equal * 0, equal,
                             note=f"{n} shortage(s): entropy needs at least 2 to compare, equal weights used.")
    norm = min_max(x)
    col_sums = norm.sum()
    p = norm / col_sums.replace(0, np.nan)               # a column of all zeros has no information
    plogp = (p * np.log(p.where(p > 0))).fillna(0.0)     # 0 x ln 0 is taken as 0
    e = -(1 / np.log(n)) * plogp.sum()
    e[col_sums == 0] = 1.0                                # no variation -> maximum entropy
    d = 1 - e
    if d.sum() <= 0:
        w = pd.Series(1 / len(CRITERIA), index=CRITERIA)
        return EntropyResult(norm, p.fillna(0), e, d, w, note="No criterion varies: equal weights used.")
    return EntropyResult(norm, p.fillna(0), e, d, d / d.sum())


# ====================================================================== learned weights

@dataclass
class LearnedResult:
    weights: pd.Series | None    # None if not enough data or no positive coefficient
    coefficients: pd.Series | None
    n_decisions: int
    approval_rate: float | None
    note: str = ""


def learned_weights(decisions: pd.DataFrame) -> LearnedResult:
    """Fit approved ~ criteria with logistic regression; positive coefficients -> weights.

    Criteria are standardised first (mean 0, std 1) so coefficients are comparable:
    otherwise stockout_cost (thousands of rupees) would get a tiny coefficient just
    because of its units. A negative coefficient (the criterion makes approval LESS
    likely) is set to 0: a priority weight cannot be negative.
    """
    n = len(decisions)
    if n < MIN_DECISIONS:
        return LearnedResult(None, None, n, None, f"Only {n} decisions; need {MIN_DECISIONS} to learn.")
    y = decisions["approved"].astype(int)
    if y.nunique() < 2:
        return LearnedResult(None, None, n, float(y.mean()), "All decisions are the same; nothing to learn.")
    X = StandardScaler().fit_transform(decisions[CRITERIA].astype(float))
    model = LogisticRegression().fit(X, y)
    coef = pd.Series(model.coef_[0], index=CRITERIA)
    positive = coef.clip(lower=0)
    if positive.sum() == 0:
        return LearnedResult(None, coef, n, float(y.mean()), "No criterion increases approval; using entropy.")
    return LearnedResult(positive / positive.sum(), coef, n, float(y.mean()))


def blend_alpha(n_decisions: int) -> float:
    """How much to trust the learned weights: 0 below 30 decisions, then n/100, at most 0.8.
    Examples: 20 -> 0, 30 -> 0.3, 60 -> 0.6, 120 -> 0.8."""
    return 0.0 if n_decisions < MIN_DECISIONS else min(ALPHA_CAP, n_decisions / 100)


@dataclass
class Weights:
    weights: pd.Series
    source: str                 # entropy | blended | learned
    alpha: float
    entropy: EntropyResult
    learned: LearnedResult
    version: str = ""
    extra: dict = field(default_factory=dict)


def compute_weights(criteria: pd.DataFrame, decisions: pd.DataFrame) -> Weights:
    """Entropy weights from today's shortages, blended with weights learned from decisions."""
    ent = entropy_weights(criteria)
    lrn = learned_weights(decisions)
    alpha = blend_alpha(lrn.n_decisions) if lrn.weights is not None else 0.0
    if alpha == 0:
        return Weights(ent.weights, "entropy", 0.0, ent, lrn)
    w = alpha * lrn.weights + (1 - alpha) * ent.weights
    return Weights(w / w.sum(), "blended" if alpha < 1 else "learned", alpha, ent, lrn)


# ====================================================================== ranking

def rank_shortages(criteria: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Score = sum of weight x normalised criterion; rank 1 = most urgent."""
    out = criteria.copy()
    norm = min_max(out[CRITERIA].astype(float))
    out["priority_score"] = (norm * weights[CRITERIA]).sum(axis=1).round(4)
    out = out.sort_values("priority_score", ascending=False).reset_index(drop=True)
    out["rank"] = range(1, len(out) + 1)
    return out


# ====================================================================== database

def load_decisions(session: Session) -> pd.DataFrame:
    rows = session.execute(select(Decision.approved, *[getattr(Decision, c) for c in CRITERIA])).all()
    return pd.DataFrame(rows, columns=["approved", *CRITERIA])


def save_weights(session: Session, w: Weights) -> str:
    """Store the weight set if it differs from the latest one; return its version string."""
    latest = session.scalar(select(WeightSet).order_by(WeightSet.id.desc()).limit(1))
    as_dict = {k: round(float(v), 4) for k, v in w.weights.items()}
    if latest and json.loads(latest.weights) == as_dict and latest.source == w.source:
        return latest.version
    n = session.scalar(select(func.count()).select_from(WeightSet))
    version = f"weights_v{n + 1}"
    details = {
        "entropy": {k: round(float(v), 4) for k, v in w.entropy.weights.items()},
        "learned": None if w.learned.weights is None else {k: round(float(v), 4) for k, v in w.learned.weights.items()},
        "coefficients": None if w.learned.coefficients is None else
        {k: round(float(v), 4) for k, v in w.learned.coefficients.items()},
        "notes": [x for x in (w.entropy.note, w.learned.note) if x],
    }
    session.add(WeightSet(version=version, source=w.source, weights=json.dumps(as_dict), alpha=w.alpha,
                          n_decisions=w.learned.n_decisions, details=json.dumps(details),
                          created_at=datetime.now().replace(microsecond=0)))
    session.flush()
    return version


def prioritise(session: Session, plan: pd.DataFrame) -> tuple[pd.DataFrame, Weights]:
    """Full pipeline used by the app: criteria -> weights (saved, versioned) -> ranked shortages."""
    crit = criteria_table(plan)
    w = compute_weights(crit, load_decisions(session))
    w.version = save_weights(session, w)
    ranked = rank_shortages(crit, w.weights) if len(crit) else crit
    ranked["weights_version"] = w.version
    return ranked, w


# ====================================================================== synthetic decision history

HIDDEN_PREFERENCE = {"shortage_ratio": 0.10, "urgency": 0.45, "criticality": 0.30, "stockout_cost": 0.15}


def synthetic_decisions(n: int = 120, seed: int = 7) -> pd.DataFrame:
    """Clearly-labelled SYNTHETIC approve/reject history for demonstrating weight learning.

    A pretend manager approves when a hidden weighted score (HIDDEN_PREFERENCE:
    mostly urgency and criticality) plus noise is high. If learning works, the
    learned weights should rank urgency and criticality highest. Criteria are drawn
    from ranges similar to the real plan.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "shortage_ratio": rng.uniform(0.05, 1.0, n),
        "urgency": rng.uniform(0.3, 3.0, n),
        "criticality": rng.integers(1, 6, n).astype(float),
        "stockout_cost": rng.gamma(2.0, 4000.0, n),
    })
    hidden = sum(w * min_max(df[[c]])[c] for c, w in HIDDEN_PREFERENCE.items())
    prob = 1 / (1 + np.exp(-12 * (hidden - hidden.median())))    # steep logistic around the median
    df["approved"] = rng.random(n) < prob
    return df

"""Database tables, written as SQLAlchemy ORM classes.

Why this file exists: it is the single definition of the data layer from slide 4
("inventory, usage, supplier data, footfall and event calendar"). Each class is
one table; docs/ARCHITECTURE.md draws them as an ER diagram.

Tables used by later phases (forecasts, purchase requests, weight sets, ...) are
added in the phase that needs them; `Base.metadata.create_all` creates any new
table on an existing database without touching the old ones.
"""
from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Parent class of every table."""


class Department(Base):
    """Food Court, Housekeeping, Facility Maintenance (codes FC / HK / FM)."""
    __tablename__ = "departments"
    code: Mapped[str] = mapped_column(String(8), primary_key=True)
    name: Mapped[str] = mapped_column(String(64))


class Supplier(Base):
    """A vendor. Its real lead times are learned from `deliveries`, not typed in."""
    __tablename__ = "suppliers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    department_code: Mapped[str] = mapped_column(ForeignKey("departments.code"))
    quoted_lead_time_days: Mapped[int] = mapped_column(Integer)  # what the supplier promises


class Item(Base):
    """One stock-keeping unit (SKU), e.g. takeaway boxes."""
    __tablename__ = "items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sku: Mapped[str] = mapped_column(String(16), unique=True)
    name: Mapped[str] = mapped_column(String(80))
    department_code: Mapped[str] = mapped_column(ForeignKey("departments.code"), index=True)
    unit: Mapped[str] = mapped_column(String(16))             # pcs, litre, kg, ...
    unit_cost: Mapped[float] = mapped_column(Float)           # rupees per unit
    pack_size: Mapped[int] = mapped_column(Integer)           # orders are whole packs
    moq: Mapped[int] = mapped_column(Integer)                 # minimum order quantity (units)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"))
    criticality: Mapped[int] = mapped_column(Integer)         # 1 (low) .. 5 (service stops without it)
    stockout_penalty: Mapped[float] = mapped_column(Float)    # rupees lost per unit short

    supplier: Mapped[Supplier] = relationship()


class CalendarEvent(Base):
    """Known special days: festivals, convention days, cinema releases.

    Includes future dates (the forecast horizon), because events are planned in advance.
    """
    __tablename__ = "calendar_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    date: Mapped[date] = mapped_column(Date, index=True)
    kind: Mapped[str] = mapped_column(String(20))   # festival | convention | cinema_release
    name: Mapped[str] = mapped_column(String(80))


class Footfall(Base):
    """Daily visitors to the complex. `cinema_evening` is the part added by cinema screenings."""
    __tablename__ = "footfall"
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    total: Mapped[int] = mapped_column(Integer)
    cinema_evening: Mapped[int] = mapped_column(Integer)


class Usage(Base):
    """Units of an item consumed on a day. `source` records which departmental
    record it came from (slide 2: three separate systems)."""
    __tablename__ = "usage"
    __table_args__ = (
        UniqueConstraint("item_id", "date", name="uq_usage_item_date"),
        Index("ix_usage_item_date", "item_id", "date"),  # fast per-item history lookups
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"))
    date: Mapped[date] = mapped_column(Date)
    quantity: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(40))


class StockLevel(Base):
    """Current stock position of each item."""
    __tablename__ = "stock_levels"
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), primary_key=True)
    on_hand: Mapped[float] = mapped_column(Float)
    in_transit: Mapped[float] = mapped_column(Float)   # ordered, not yet delivered
    as_of: Mapped[date] = mapped_column(Date)


class Delivery(Base):
    """A past purchase order and when it actually arrived (lead-time history)."""
    __tablename__ = "deliveries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"), index=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"))
    order_date: Mapped[date] = mapped_column(Date)
    delivered_date: Mapped[date] = mapped_column(Date)
    quantity: Mapped[float] = mapped_column(Float)


class User(Base):
    """Demo login. Passwords are stored only as salted PBKDF2 hashes (see inventory_ai/auth.py)."""
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(40), unique=True)
    password_hash: Mapped[str] = mapped_column(String(128))
    salt: Mapped[str] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(20))                       # viewer | dept_manager | admin
    department_code: Mapped[str | None] = mapped_column(String(8), nullable=True)  # managers only


class AuditLog(Base):
    """Append-only record of who did what, when, with which inputs and model/weights version."""
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True)
    username: Mapped[str] = mapped_column(String(40))
    action: Mapped[str] = mapped_column(String(60))
    details: Mapped[str] = mapped_column(Text)                      # JSON text of inputs/outputs
    weights_version: Mapped[str | None] = mapped_column(String(40), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(40), nullable=True)


# ------------------------------------------------------------------ Phase 2: forecasting

class ModelVersion(Base):
    """One trained model: which file, trained when, on data up to which date."""
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(40))              # footfall_prophet | demand_xgb
    version: Mapped[str] = mapped_column(String(40), unique=True)  # e.g. demand_xgb_v2
    trained_at: Mapped[datetime] = mapped_column(DateTime)
    train_end: Mapped[date] = mapped_column(Date)              # last day of training data
    path: Mapped[str] = mapped_column(String(200))             # file under models/
    params: Mapped[str] = mapped_column(Text)                  # JSON: hyper-parameters, features


class Forecast(Base):
    """Precomputed forecasts written by scripts/train.py; the UI and API only read these.
    kind='footfall' rows have item_id NULL."""
    __tablename__ = "forecasts"
    __table_args__ = (Index("ix_forecast_kind_item_date", "kind", "item_id", "date"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(12))              # footfall | demand
    item_id: Mapped[int | None] = mapped_column(ForeignKey("items.id"), nullable=True)
    date: Mapped[date] = mapped_column(Date)
    p10: Mapped[float] = mapped_column(Float)
    p50: Mapped[float] = mapped_column(Float)
    p90: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime)


class PastForecast(Base):
    """What the models would have forecast for days that are already over, next to what really happened.
    Written by the walk-forward backtest: the model that made a row was trained only on EARLIER days.
    Drawn on the Forecasts page ("Past forecast vs actual"); backtest_results holds only the scores."""
    __tablename__ = "past_forecasts"
    __table_args__ = (Index("ix_past_forecast_kind_item_date", "kind", "item_id", "date"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(12))              # footfall | demand
    item_id: Mapped[int | None] = mapped_column(ForeignKey("items.id"), nullable=True)
    date: Mapped[date] = mapped_column(Date)
    fold: Mapped[int] = mapped_column(Integer)                 # 1 = oldest 28-day test
    actual: Mapped[float] = mapped_column(Float)
    p10: Mapped[float] = mapped_column(Float)
    p50: Mapped[float] = mapped_column(Float)
    p90: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(40))


class BacktestResult(Base):
    """Walk-forward backtest scores. level = overall | department | item.
    sigma_error (item level, xgboost) is the std dev of daily forecast errors,
    used as sigma_d in the safety stock formula."""
    __tablename__ = "backtest_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version: Mapped[str] = mapped_column(String(40))
    target: Mapped[str] = mapped_column(String(12))            # footfall | demand
    level: Mapped[str] = mapped_column(String(12))
    key: Mapped[str] = mapped_column(String(16))               # 'all', department code or SKU
    method: Mapped[str] = mapped_column(String(20))            # prophet | xgboost | seasonal_naive | moving_avg_28
    wape: Mapped[float] = mapped_column(Float)
    bias: Mapped[float] = mapped_column(Float)                 # sum(forecast - actual) / sum(actual)
    n_points: Mapped[int] = mapped_column(Integer)
    sigma_error: Mapped[float | None] = mapped_column(Float, nullable=True)
    interval_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)  # share of actuals inside P10-P90


# ------------------------------------------------------------------ Phase 3: shortage priority

class WeightSet(Base):
    """One version of the shortage-priority weights. Every recommendation records which one it used."""
    __tablename__ = "weight_sets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[str] = mapped_column(String(40), unique=True)   # e.g. weights_v3
    source: Mapped[str] = mapped_column(String(12))                 # entropy | learned | blended
    weights: Mapped[str] = mapped_column(Text)                      # JSON {criterion: weight}
    alpha: Mapped[float] = mapped_column(Float)                     # share given to learned weights
    n_decisions: Mapped[int] = mapped_column(Integer)               # decisions available when computed
    details: Mapped[str] = mapped_column(Text)                      # JSON: entropy and learned parts
    created_at: Mapped[datetime] = mapped_column(DateTime)


class Decision(Base):
    """A manager's approve/reject decision, with the criteria the item had at that moment.
    This is the training data for the learned weights. `synthetic` marks generated demo history."""
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"))
    decided_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    decided_by: Mapped[str] = mapped_column(String(40))
    approved: Mapped[bool] = mapped_column(Boolean)                 # True approved, False rejected
    shortage_ratio: Mapped[float] = mapped_column(Float)
    urgency: Mapped[float] = mapped_column(Float)
    criticality: Mapped[float] = mapped_column(Float)
    stockout_cost: Mapped[float] = mapped_column(Float)
    purchase_request_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


# ------------------------------------------------------------------ Phase 4: approvals

class PurchaseRequest(Base):
    """A proposed order. Created as PENDING by the assistant or a manager; only a human
    with the right role can move it to APPROVED or REJECTED (slide 6: "act only after approval")."""
    __tablename__ = "purchase_requests"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), index=True)
    quantity: Mapped[float] = mapped_column(Float)
    unit_cost: Mapped[float] = mapped_column(Float)
    total_value: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(10), index=True)       # PENDING | APPROVED | REJECTED
    required_role: Mapped[str] = mapped_column(String(20))            # dept_manager | admin (POL-002)
    reason: Mapped[str] = mapped_column(Text)                         # why it was requested
    source: Mapped[str] = mapped_column(String(20))                   # agent | manual
    created_by: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    criteria: Mapped[str] = mapped_column(Text)                       # JSON snapshot of priority criteria
    weights_version: Mapped[str | None] = mapped_column(String(40), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(40), nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(40), nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    decision_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

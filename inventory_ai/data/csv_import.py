"""CSV upload: validate a user's file, then load it into the database.

Why this file exists: slide 6 promises "validate records before forecasting",
and on exam day a new dataset may need to be plugged in. Validation happens in
two layers:
  1. Row level  - each row is checked by a pydantic model (types, no negatives, valid dates).
  2. Table level - pandas checks across rows (required columns, duplicates, unknown SKUs).
Nothing is written to the database unless the whole file passes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from inventory_ai.db.models import Item, StockLevel, Usage

MAX_ERRORS_SHOWN = 50  # stop listing after this many problems


class UsageRow(BaseModel):
    """One line of a usage file: how much of an item was used on a day."""
    date: date
    sku: str = Field(min_length=1)
    quantity: float = Field(ge=0)            # usage can be 0, never negative
    source: str = "csv_upload"


class StockRow(BaseModel):
    """One line of an inventory file: the current stock of an item."""
    sku: str = Field(min_length=1)
    on_hand: float = Field(ge=0)
    in_transit: float = Field(ge=0)
    as_of: date


SCHEMAS: dict[str, type[BaseModel]] = {"usage": UsageRow, "inventory": StockRow}
REQUIRED = {"usage": ["date", "sku", "quantity"], "inventory": ["sku", "on_hand", "in_transit", "as_of"]}
UNIQUE_KEY = {"usage": ["sku", "date"], "inventory": ["sku"]}


@dataclass
class ValidationResult:
    """Outcome of validating one file. `clean` is set only when ok is True."""
    ok: bool
    errors: list[str] = field(default_factory=list)
    clean: pd.DataFrame | None = None


def validate_csv(df: pd.DataFrame, kind: Literal["usage", "inventory"], known_skus: set[str]) -> ValidationResult:
    """Check an uploaded table. Row numbers in messages match the spreadsheet (header = row 1)."""
    df = df.rename(columns=lambda c: str(c).strip().lower())
    missing = [c for c in REQUIRED[kind] if c not in df.columns]
    if missing:
        return ValidationResult(False, [f"Missing required column(s): {', '.join(missing)}"])
    if df.empty:
        return ValidationResult(False, ["The file has no data rows."])

    errors: list[str] = []
    rows: list[dict] = []
    schema = SCHEMAS[kind]
    for i, record in enumerate(df.to_dict(orient="records")):
        record = {k: (None if pd.isna(v) else v) for k, v in record.items()}
        try:
            rows.append(schema.model_validate(record).model_dump())
        except ValidationError as exc:
            for e in exc.errors():
                errors.append(f"Row {i + 2}, column '{e['loc'][0]}': {e['msg']}")
        if len(errors) >= MAX_ERRORS_SHOWN:
            errors.append("... more errors not shown")
            return ValidationResult(False, errors)
    if errors:
        return ValidationResult(False, errors)

    clean = pd.DataFrame(rows)
    clean["sku"] = clean["sku"].str.strip().str.upper()

    unknown = sorted(set(clean["sku"]) - known_skus)
    if unknown:
        errors.append(f"Unknown SKU(s), add them to the item list first: {', '.join(unknown[:20])}")
    dupes = clean[clean.duplicated(UNIQUE_KEY[kind], keep=False)]
    if not dupes.empty:
        first = dupes.iloc[0]
        errors.append(f"{len(dupes)} duplicate rows for the same {' + '.join(UNIQUE_KEY[kind])} "
                      f"(e.g. {first['sku']})")
    if errors:
        return ValidationResult(False, errors)
    return ValidationResult(True, [], clean)


def _sku_to_id(session: Session) -> dict[str, int]:
    return {sku: id_ for id_, sku in session.execute(select(Item.id, Item.sku))}


def known_skus(session: Session) -> set[str]:
    """SKUs that exist in the items table (used by validate_csv)."""
    return set(_sku_to_id(session))


def import_usage(session: Session, clean: pd.DataFrame) -> int:
    """Replace usage for the uploaded (sku, date) pairs with the file's values. Returns rows written."""
    ids = _sku_to_id(session)
    count = 0
    for row in clean.to_dict(orient="records"):
        item_id = ids[row["sku"]]
        session.execute(delete(Usage).where(Usage.item_id == item_id, Usage.date == row["date"]))
        session.add(Usage(item_id=item_id, date=row["date"], quantity=row["quantity"], source=row["source"]))
        count += 1
    return count


def import_inventory(session: Session, clean: pd.DataFrame) -> int:
    """Overwrite the stock position of each uploaded SKU. Returns rows written."""
    ids = _sku_to_id(session)
    for row in clean.to_dict(orient="records"):
        session.merge(StockLevel(item_id=ids[row["sku"]], on_hand=row["on_hand"],
                                 in_transit=row["in_transit"], as_of=row["as_of"]))
    return len(clean)

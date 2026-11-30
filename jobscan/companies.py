"""Employer registry import (CSV or YAML) — how hundreds of employers get added without
touching Python code."""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path

import yaml

from jobscan.db import Database
from jobscan.models import AtsType, ClassificationSource, Company, CompanyClassification

REQUIRED_FIELDS = {"name", "ats_type", "board_id"}


class RegistryImportError(ValueError):
    pass


def _row_to_company(row: dict) -> Company:
    domain = (row.get("domain") or "").strip() or None
    board_id = str(row.get("board_id") or "").strip()
    if not board_id and domain:
        # ATS types with no board-token API (e.g. a bespoke "custom" careers page) genuinely
        # have no board_id. Fall back to domain — stable and unique per company — rather than
        # requiring curators to invent one, since it's still needed as the uniqueness key
        # alongside ats_type.
        board_id = domain

    missing = REQUIRED_FIELDS - {
        k for k, v in {**row, "board_id": board_id}.items() if v not in (None, "")
    }
    if missing:
        raise RegistryImportError(f"row missing required field(s) {missing}: {row}")

    ats_raw = str(row["ats_type"]).strip().lower()
    try:
        ats_type = AtsType(ats_raw)
    except ValueError as exc:
        raise RegistryImportError(
            f"unknown ats_type '{ats_raw}' for company '{row.get('name')}'"
        ) from exc

    classification_raw = str(row.get("classification") or "unknown").strip().lower()
    try:
        classification = CompanyClassification(classification_raw)
    except ValueError:
        classification = CompanyClassification.UNKNOWN

    active_raw = row.get("active")
    active = True
    if active_raw is not None and str(active_raw).strip() != "":
        active = str(active_raw).strip().lower() not in ("0", "false", "no", "inactive")

    applied_raw = row.get("applied")
    applied = False
    if applied_raw is not None and str(applied_raw).strip() != "":
        applied = str(applied_raw).strip().lower() in ("1", "true", "yes")

    culture_raw = row.get("culture_score")
    culture_score = None
    if culture_raw is not None and str(culture_raw).strip().lower() not in ("", "null", "none"):
        try:
            culture_score = float(culture_raw)
        except (TypeError, ValueError) as exc:
            raise RegistryImportError(
                f"culture_score '{culture_raw}' for company '{row.get('name')}' is not a number"
            ) from exc
        if not 0 <= culture_score <= 10:
            raise RegistryImportError(
                f"culture_score {culture_score:g} for company '{row.get('name')}' is outside 0-10"
            )

    return Company(
        name=str(row["name"]).strip(),
        domain=domain,
        careers_url=(row.get("careers_url") or "").strip() or None,
        ats_type=ats_type,
        board_id=board_id,
        classification=classification,
        classification_source=ClassificationSource.SEED
        if classification != CompanyClassification.UNKNOWN
        else None,
        active=active,
        discovery_source=(row.get("discovery_source") or "").strip() or None,
        notes=(row.get("notes") or "").strip() or None,
        applied=applied,
        culture_score=culture_score,
        culture_confidence=str(row.get("culture_confidence") or "").strip() or None,
        culture_basis=str(row.get("culture_basis") or "").strip() or None,
        culture_checked=_culture_checked(row),
    )


def _culture_checked(row: dict) -> date | None:
    """YAML reads an unquoted 2026-11-25 as a date; CSV, and a quoted YAML value, as text."""
    raw = row.get("culture_checked")
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return date.fromisoformat(str(raw).strip())
    except ValueError as exc:
        raise RegistryImportError(
            f"culture_checked '{raw}' for company '{row.get('name')}' is not a YYYY-MM-DD date"
        ) from exc


def parse_registry_file(path: Path) -> list[Company]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    elif suffix in (".yaml", ".yml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        rows = data.get("companies", data) if isinstance(data, dict) else data
    else:
        raise RegistryImportError(f"unsupported registry file type: {path.suffix}")

    return [_row_to_company(row) for row in rows]


def import_registry(
    db: Database, path: Path, replace: bool = False, delete: bool = False
) -> tuple[int, int, int]:
    """Returns (rows_processed, companies_now_in_db, companies_removed).

    ``replace=True`` deactivates every company NOT present in this file (matched by
    ats_type+board_id) — use it when a registry file is meant to be the complete target list
    going forward, not an addition to whatever was already loaded. Deactivated companies keep
    their history; they're just skipped by future crawls until reactivated.

    ``delete=True`` instead permanently deletes those companies along with every job, evaluation,
    snapshot and filter-log entry tied to them. Irreversible — prefer ``replace`` unless the data
    is genuinely meant to be discarded.

    A company whose row now names another board keeps its database row, re-keyed
    (``Database.move_company_board``), rather than gaining a second one.
    """
    companies = parse_registry_file(path)
    keys = {(c.ats_type, c.board_id) for c in companies}
    for company in companies:
        db.move_company_board(company, keys)
        db.upsert_company(company)

    removed = 0
    if delete:
        removed = db.delete_companies_except(keys)
    elif replace:
        removed = db.deactivate_companies_except(keys)

    total = len(db.list_companies(active_only=False))
    return len(companies), total, removed

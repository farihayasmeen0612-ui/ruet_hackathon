"""Request schema, field, type, and enum validation (Phase 2)."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

VALID_EVENT_TYPES = frozenset(
    {
        "ANALYST_VERDICT",
        "BENEFICIARY_ADD",
        "BILL_PAY",
        "CARD_TXN",
        "DEVICE_CHANGE",
        "LOGIN",
        "MFS_CASHOUT",
        "PASSWORD_RESET",
        "REMITTANCE_IN",
        "RULES_UPDATE",
        "SALARY_CREDIT",
        "SESSION_END",
        "SESSION_START",
        "SIM_SWAP",
        "TRANSFER",
    }
)

MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

VALID_RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES = frozenset({"ONLINE", "POS"})
VALID_VERDICTS = frozenset({"FRAUD", "LEGIT"})
VALID_SEGMENTS = frozenset(
    {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
)
VALID_AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    """Raised when an event fails stateless or session/account validation."""

    def __init__(self, status_code: int, code: str) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _require_key(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str, allow_empty: bool = False) -> str:
    val = _require_key(obj, key)
    if not isinstance(val, str):
        raise ValidationError(400, "INVALID_FIELD")
    if not allow_empty and len(val) == 0:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_int(obj: dict[str, Any], key: str, min_value: int | None = None) -> int:
    val = _require_key(obj, key)
    if not _is_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_value is not None and val < min_value:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_bool(obj: dict[str, Any], key: str) -> bool:
    val = _require_key(obj, key)
    if not isinstance(val, bool):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _require_key(obj, key)
    if not isinstance(val, dict):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _require_str(obj, key)
    if val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not _TS_RE.match(value):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def _parse_date(value: Any) -> date:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def _validate_customer(event: dict[str, Any]) -> None:
    cust = _require_dict(event, "customer")
    _require_str(cust, "id")
    _require_enum(cust, "segment", VALID_SEGMENTS)
    _require_enum(cust, "age_band", VALID_AGE_BANDS)
    _require_int(cust, "account_age_days", min_value=0)
    _require_int(cust, "last_active_days", min_value=0)
    _require_int(cust, "avg_monthly_out", min_value=0)
    _require_str(cust, "home_geo", allow_empty=True)


def _validate_counterparty(event: dict[str, Any]) -> None:
    cp = _require_dict(event, "counterparty")
    _require_str(cp, "account_id")
    _require_str(cp, "bank", allow_empty=True)
    _require_str(cp, "name", allow_empty=True)
    if "first_seen" not in cp:
        raise ValidationError(400, "MISSING_FIELD")
    if cp["first_seen"] is not None:
        _parse_date(cp["first_seen"])


def _validate_beneficiary(event: dict[str, Any]) -> None:
    ben = _require_dict(event, "beneficiary")
    _require_str(ben, "account_id")
    _require_str(ben, "bank", allow_empty=True)
    _require_str(ben, "name", allow_empty=True)


def _validate_merchant(event: dict[str, Any]) -> None:
    merch = _require_dict(event, "merchant")
    _require_str(merch, "id")
    _require_str(merch, "category", allow_empty=True)
    _require_str(merch, "country", allow_empty=True)


def _validate_optional_memo(event: dict[str, Any]) -> None:
    if "memo" in event and event["memo"] is not None:
        if not isinstance(event["memo"], str):
            raise ValidationError(400, "INVALID_FIELD")


def _validate_config(event: dict[str, Any]) -> None:
    cfg = _require_dict(event, "config")
    _parse_timestamp(_require_key(cfg, "night_start"))
    _parse_timestamp(_require_key(cfg, "night_end"))
    _require_int(cfg, "hold_capacity_per_hour", min_value=0)
    _require_int(cfg, "gap_timeout_ms", min_value=0)

    accounts = _require_key(cfg, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_str(acc, "account_id")
        _require_str(acc, "customer_id")
        _require_int(acc, "balance", min_value=0)

    _require_dict(cfg, "rules")


def validate_event_schema(event: dict[str, Any]) -> None:
    """Validate envelope and per-type schema. Raises ValidationError on any failure."""
    _require_str(event, "session_id")
    seq = _require_int(event, "seq", min_value=1)

    ev_type = _require_key(event, "type")
    if not isinstance(ev_type, str):
        raise ValidationError(400, "INVALID_FIELD")
    if ev_type not in VALID_EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    _parse_timestamp(_require_key(event, "ts"))
    _parse_timestamp(_require_key(event, "received_at"))

    if ev_type == "SESSION_START":
        if seq != 1:
            raise ValidationError(400, "INVALID_FIELD")
        _validate_config(event)
    elif ev_type == "SESSION_END":
        pass
    elif ev_type == "RULES_UPDATE":
        _require_dict(event, "rules")
    elif ev_type == "ANALYST_VERDICT":
        _require_int(event, "ref_seq", min_value=1)
        _require_enum(event, "verdict", VALID_VERDICTS)
    elif ev_type == "BENEFICIARY_ADD":
        _validate_customer(event)
        _validate_beneficiary(event)
    elif ev_type == "BILL_PAY":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", min_value=1)
        _require_str(event, "biller_category")
    elif ev_type == "CARD_TXN":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", min_value=1)
        _require_str(event, "card_id")
        _validate_merchant(event)
        _require_enum(event, "entry_mode", VALID_ENTRY_MODES)
    elif ev_type == "DEVICE_CHANGE":
        _validate_customer(event)
        _require_str(event, "old_device_id")
        _require_str(event, "new_device_id")
    elif ev_type == "LOGIN":
        _validate_customer(event)
        _require_str(event, "device_id")
        _require_str(event, "geo")
        _require_bool(event, "success")
    elif ev_type == "MFS_CASHOUT":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", min_value=1)
        _require_str(event, "agent_id")
        _require_str(event, "geo")
        _validate_optional_memo(event)
    elif ev_type == "PASSWORD_RESET":
        _validate_customer(event)
        _require_str(event, "device_id")
        _require_str(event, "method")
    elif ev_type == "REMITTANCE_IN":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", min_value=1)
        _require_str(event, "source_country")
    elif ev_type == "SALARY_CREDIT":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", min_value=1)
        _require_str(event, "source")
    elif ev_type == "SIM_SWAP":
        _validate_customer(event)
    elif ev_type == "TRANSFER":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", min_value=1)
        _require_enum(event, "rail", VALID_RAILS)
        _require_str(event, "device_id")
        _require_str(event, "geo")
        _validate_counterparty(event)
        _validate_optional_memo(event)

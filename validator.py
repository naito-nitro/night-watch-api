import re
from datetime import date, datetime
from typing import Any, Dict, Optional, Set, Tuple

VALID_EVENT_TYPES: Set[str] = {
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

MONEY_IN_TYPES: Set[str] = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT_TYPES: Set[str] = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY_TYPES: Set[str] = MONEY_IN_TYPES | MONEY_OUT_TYPES

VALID_SEGMENTS: Set[str] = {
    "STUDENT",
    "SALARIED",
    "BUSINESS",
    "ELDERLY",
    "EXPAT_FAMILY",
    "GENERAL",
}
VALID_AGE_BANDS: Set[str] = {"18-25", "26-35", "36-45", "46-59", "60+"}
VALID_RAILS: Set[str] = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
VALID_ENTRY_MODES: Set[str] = {"ONLINE", "POS"}
VALID_VERDICTS: Set[str] = {"FRAUD", "LEGIT"}

TS_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def is_valid_timestamp(val: Any) -> bool:
    if not isinstance(val, str) or not TS_REGEX.match(val):
        return False
    try:
        datetime.fromisoformat(val)
        return True
    except ValueError:
        return False


def is_valid_date(val: Any) -> bool:
    if not isinstance(val, str) or not DATE_REGEX.match(val):
        return False
    try:
        date.fromisoformat(val)
        return True
    except ValueError:
        return False


def _require_fields(obj: Dict[str, Any], fields: Tuple[str, ...]) -> Optional[Tuple[int, str]]:
    for field in fields:
        if field not in obj or obj[field] is None:
            return (400, "MISSING_FIELD")
    return None


def _validate_customer(customer: Any) -> Optional[Tuple[int, str]]:
    if not isinstance(customer, dict):
        return (400, "INVALID_FIELD")
    err = _require_fields(
        customer,
        (
            "id",
            "segment",
            "age_band",
            "account_age_days",
            "last_active_days",
            "avg_monthly_out",
            "home_geo",
        ),
    )
    if err:
        return err
    if not isinstance(customer["id"], str) or not isinstance(customer["home_geo"], str):
        return (400, "INVALID_FIELD")
    if customer["segment"] not in VALID_SEGMENTS:
        return (400, "INVALID_FIELD")
    if customer["age_band"] not in VALID_AGE_BANDS:
        return (400, "INVALID_FIELD")
    for int_field in ("account_age_days", "last_active_days", "avg_monthly_out"):
        if not is_strict_int(customer[int_field]) or customer[int_field] < 0:
            return (400, "INVALID_FIELD")
    return None


def _validate_counterparty(cp: Any) -> Optional[Tuple[int, str]]:
    if not isinstance(cp, dict):
        return (400, "INVALID_FIELD")
    err = _require_fields(cp, ("account_id", "bank", "name"))
    if err:
        return err
    if "first_seen" not in cp:
        return (400, "MISSING_FIELD")
    if not (
        isinstance(cp["account_id"], str)
        and isinstance(cp["bank"], str)
        and isinstance(cp["name"], str)
    ):
        return (400, "INVALID_FIELD")
    if cp["first_seen"] is not None and not is_valid_date(cp["first_seen"]):
        return (400, "INVALID_FIELD")
    return None


def _validate_beneficiary(ben: Any) -> Optional[Tuple[int, str]]:
    if not isinstance(ben, dict):
        return (400, "INVALID_FIELD")
    err = _require_fields(ben, ("account_id", "bank", "name"))
    if err:
        return err
    if not (
        isinstance(ben["account_id"], str)
        and isinstance(ben["bank"], str)
        and isinstance(ben["name"], str)
    ):
        return (400, "INVALID_FIELD")
    return None


def _validate_merchant(merch: Any) -> Optional[Tuple[int, str]]:
    if not isinstance(merch, dict):
        return (400, "INVALID_FIELD")
    err = _require_fields(merch, ("id", "category", "country"))
    if err:
        return err
    if not (
        isinstance(merch["id"], str)
        and isinstance(merch["category"], str)
        and isinstance(merch["country"], str)
    ):
        return (400, "INVALID_FIELD")
    return None


def _validate_config(cfg: Any) -> Optional[Tuple[int, str]]:
    if not isinstance(cfg, dict):
        return (400, "INVALID_FIELD")
    err = _require_fields(
        cfg,
        (
            "night_start",
            "night_end",
            "hold_capacity_per_hour",
            "gap_timeout_ms",
            "accounts",
            "rules",
        ),
    )
    if err:
        return err
    if not is_valid_timestamp(cfg["night_start"]) or not is_valid_timestamp(cfg["night_end"]):
        return (400, "INVALID_FIELD")
    if not is_strict_int(cfg["hold_capacity_per_hour"]) or cfg["hold_capacity_per_hour"] < 0:
        return (400, "INVALID_FIELD")
    if not is_strict_int(cfg["gap_timeout_ms"]) or cfg["gap_timeout_ms"] < 0:
        return (400, "INVALID_FIELD")
    if not isinstance(cfg["accounts"], list) or not isinstance(cfg["rules"], dict):
        return (400, "INVALID_FIELD")
    for acc in cfg["accounts"]:
        if not isinstance(acc, dict):
            return (400, "INVALID_FIELD")
        acc_err = _require_fields(acc, ("account_id", "customer_id", "balance"))
        if acc_err:
            return acc_err
        if not isinstance(acc["account_id"], str) or not isinstance(acc["customer_id"], str):
            return (400, "INVALID_FIELD")
        if not is_strict_int(acc["balance"]) or acc["balance"] < 0:
            return (400, "INVALID_FIELD")
    return None


def validate_envelope_and_type(event: Any) -> Optional[Tuple[int, str]]:
    if not isinstance(event, dict):
        return (400, "MALFORMED_JSON")

    err = _require_fields(event, ("session_id", "seq", "type", "ts", "received_at"))
    if err:
        return err

    if not isinstance(event["session_id"], str) or not event["session_id"]:
        return (400, "INVALID_FIELD")
    if not is_strict_int(event["seq"]) or event["seq"] < 1:
        return (400, "INVALID_FIELD")
    if not isinstance(event["type"], str):
        return (400, "INVALID_FIELD")
    if event["type"] not in VALID_EVENT_TYPES:
        return (400, "UNKNOWN_TYPE")
    if not is_valid_timestamp(event["ts"]) or not is_valid_timestamp(event["received_at"]):
        return (400, "INVALID_FIELD")
    if datetime.fromisoformat(event["received_at"]) < datetime.fromisoformat(event["ts"]):
        return (400, "INVALID_FIELD")

    return None


def validate_event_body(
    event: Dict[str, Any], known_accounts: Optional[Set[str]] = None
) -> Optional[Tuple[int, str]]:
    etype = event["type"]

    if etype == "SESSION_START":
        err = _require_fields(event, ("config",))
        if err:
            return err
        return _validate_config(event["config"])

    if etype == "SESSION_END":
        return None

    if etype == "RULES_UPDATE":
        err = _require_fields(event, ("rules",))
        if err:
            return err
        if not isinstance(event["rules"], dict):
            return (400, "INVALID_FIELD")
        return None

    if etype == "ANALYST_VERDICT":
        err = _require_fields(event, ("ref_seq", "verdict"))
        if err:
            return err
        if not is_strict_int(event["ref_seq"]) or event["ref_seq"] < 1:
            return (400, "INVALID_FIELD")
        if event["verdict"] not in VALID_VERDICTS:
            return (400, "INVALID_FIELD")
        return None

    # All remaining events require customer
    err = _require_fields(event, ("customer",))
    if err:
        return err
    cust_err = _validate_customer(event["customer"])
    if cust_err:
        return cust_err

    if etype == "SIM_SWAP":
        return None

    if etype == "LOGIN":
        err = _require_fields(event, ("device_id", "geo", "success"))
        if err:
            return err
        if (
            not isinstance(event["device_id"], str)
            or not isinstance(event["geo"], str)
            or not isinstance(event["success"], bool)
        ):
            return (400, "INVALID_FIELD")
        return None

    if etype == "DEVICE_CHANGE":
        err = _require_fields(event, ("old_device_id", "new_device_id"))
        if err:
            return err
        if not isinstance(event["old_device_id"], str) or not isinstance(
            event["new_device_id"], str
        ):
            return (400, "INVALID_FIELD")
        return None

    if etype == "PASSWORD_RESET":
        err = _require_fields(event, ("device_id", "method"))
        if err:
            return err
        if not isinstance(event["device_id"], str) or not isinstance(event["method"], str):
            return (400, "INVALID_FIELD")
        return None

    if etype == "BENEFICIARY_ADD":
        err = _require_fields(event, ("beneficiary",))
        if err:
            return err
        return _validate_beneficiary(event["beneficiary"])

    # Money events: all require account_id and positive integer amount
    err = _require_fields(event, ("account_id", "amount"))
    if err:
        return err
    if not isinstance(event["account_id"], str):
        return (400, "INVALID_FIELD")
    if not is_strict_int(event["amount"]) or event["amount"] <= 0:
        return (400, "INVALID_FIELD")

    # Optional memo check for TRANSFER and MFS_CASHOUT
    if etype in ("TRANSFER", "MFS_CASHOUT"):
        if "memo" in event and event["memo"] is not None and not isinstance(event["memo"], str):
            return (400, "INVALID_FIELD")

    if etype == "TRANSFER":
        err = _require_fields(event, ("rail", "device_id", "geo", "counterparty"))
        if err:
            return err
        if event["rail"] not in VALID_RAILS:
            return (400, "INVALID_FIELD")
        if not isinstance(event["device_id"], str) or not isinstance(event["geo"], str):
            return (400, "INVALID_FIELD")
        cp_err = _validate_counterparty(event["counterparty"])
        if cp_err:
            return cp_err

    elif etype == "MFS_CASHOUT":
        err = _require_fields(event, ("agent_id", "geo"))
        if err:
            return err
        if not isinstance(event["agent_id"], str) or not isinstance(event["geo"], str):
            return (400, "INVALID_FIELD")

    elif etype == "CARD_TXN":
        err = _require_fields(event, ("card_id", "merchant", "entry_mode"))
        if err:
            return err
        if not isinstance(event["card_id"], str) or event["entry_mode"] not in VALID_ENTRY_MODES:
            return (400, "INVALID_FIELD")
        m_err = _validate_merchant(event["merchant"])
        if m_err:
            return m_err

    elif etype == "BILL_PAY":
        err = _require_fields(event, ("biller_category",))
        if err:
            return err
        if not isinstance(event["biller_category"], str):
            return (400, "INVALID_FIELD")

    elif etype == "SALARY_CREDIT":
        err = _require_fields(event, ("source",))
        if err:
            return err
        if not isinstance(event["source"], str):
            return (400, "INVALID_FIELD")

    elif etype == "REMITTANCE_IN":
        err = _require_fields(event, ("source_country",))
        if err:
            return err
        if not isinstance(event["source_country"], str):
            return (400, "INVALID_FIELD")

    # Check account existence against session's config.accounts
    if known_accounts is not None:
        if event["account_id"] not in known_accounts:
            return (400, "UNKNOWN_ACCOUNT")
        if etype == "TRANSFER" and event["rail"] == "INTERNAL":
            if event["counterparty"]["account_id"] not in known_accounts:
                return (400, "UNKNOWN_ACCOUNT")

    return None

import unicodedata
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Set, Tuple

MONEY_OUT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}

KNOWN_BUILTIN_FACTS: Set[str] = {
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}

KNOWN_FEATURES: Set[str] = {
    "f.agents_90m",
    "f.bills_20m",
    "f.card_30m",
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.card_max_120m",
    "f.card_max_30m",
    "f.card_txn_15m",
    "f.cash_count_60m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.cp_senders_30m",
    "f.cust_amt_60m",
    "f.dev_big_60m",
    "f.dev_fail_30m",
    "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m",
    "f.failed_logins_20m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.failed_logins_60m",
    "f.last_memo",
    "f.last_out_memo",
    "f.last_reset_method",
    "f.mins_since_device_change",
    "f.mins_since_fail",
    "f.mins_since_login",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    "f.new_device",
    "f.out_cnt_60m",
    "f.out_count_10m",
    "f.out_count_15m",
    "f.out_count_20m",
    "f.out_count_25m",
    "f.out_count_30m",
    "f.out_new_sum_90m",
    "f.out_sum_30m_inc",
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",
    "f.payers_60m",
    "f.senders_15m",
    "f.senders_to_cp_60m",
    "f.small_card_10m",
    "f.tr_max_60m",
}

DECISION_SEVERITY = {
    "APPROVE": 1,
    "HOLD": 2,
    "DECLINE": 3,
}


def _is_strict_num(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _json_type(val: Any) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "num"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        return "list"
    if isinstance(val, dict):
        return "dict"
    return "other"


def _strict_eq(a: Any, b: Any) -> bool:
    return _json_type(a) == _json_type(b) and a == b


def _get_nested(obj: Any, dotted_path: str) -> Any:
    curr = obj
    for part in dotted_path.split("."):
        if not isinstance(curr, dict) or part not in curr:
            return None
        curr = curr[part]
        if curr is None:
            return None
    return curr


def _parse_ts(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str)


def _key_val(event: Dict[str, Any], key_path: str) -> Any:
    return _get_nested(event, key_path)


def collect_referenced_facts(compiled_rules: List[Dict[str, Any]]) -> List[str]:
    """Collect built-in facts and f.* features referenced by enabled rules (preserving order)."""
    seen: Set[str] = set()
    ordered: List[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if "fact" in node and isinstance(node["fact"], str):
            f = node["fact"]
            if (f in KNOWN_BUILTIN_FACTS or f in KNOWN_FEATURES) and f not in seen:
                seen.add(f)
                ordered.append(f)
        elif "all" in node and isinstance(node["all"], list):
            for child in node["all"]:
                walk(child)
        elif "any" in node and isinstance(node["any"], list):
            for child in node["any"]:
                walk(child)
        elif "not" in node:
            walk(node["not"])

    for rule in compiled_rules:
        if rule.get("enabled", True):
            walk(rule.get("when"))
    return ordered


def compute_builtin_fact(
    name: str,
    event: Dict[str, Any],
    balance_before: int,
    history: List[Dict[str, Any]],
    confirmed_fraud_payees: Set[str],
) -> Any:
    etype = event.get("type")
    is_money_out = etype in MONEY_OUT_TYPES

    if name == "account.balance":
        return balance_before if is_money_out else None

    if name == "txn.hour":
        if not is_money_out:
            return None
        return _parse_ts(event["ts"]).hour

    if name == "txn.geo_is_home":
        if not is_money_out or "geo" not in event or event.get("geo") is None:
            return None
        home_geo = _get_nested(event, "customer.home_geo")
        if home_geo is None:
            return None
        return event["geo"] == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if not is_money_out:
            return None
        amt = event.get("amount")
        avg = _get_nested(event, "customer.avg_monthly_out")
        if not _is_strict_num(amt) or not _is_strict_num(avg):
            return None
        return (amt * 100) // max(1, avg)

    if etype != "TRANSFER":
        return None

    cp = event.get("counterparty") or {}

    if name == "counterparty.is_new":
        return cp.get("first_seen") is None

    if name == "counterparty.first_seen_days":
        fs = cp.get("first_seen")
        if fs is None:
            return None
        ev_date = _parse_ts(event["ts"]).date()
        fs_date = date.fromisoformat(fs)
        return (ev_date - fs_date).days

    if name == "counterparty.confirmed_fraud":
        cp_acc = cp.get("account_id")
        return cp_acc in confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        cust_id = _get_nested(event, "customer.id")
        cp_acc = cp.get("account_id")
        if cust_id is None or cp_acc is None:
            return None
        cur_ts = _parse_ts(event["ts"])
        for past in reversed(history):
            if past.get("type") != "BENEFICIARY_ADD":
                continue
            if (
                _get_nested(past, "customer.id") == cust_id
                and _get_nested(past, "beneficiary.account_id") == cp_acc
            ):
                past_ts = _parse_ts(past["ts"])
                return int((cur_ts - past_ts).total_seconds()) // 60
        return None

    return None


def _in_window(cur_ts: datetime, past_ts: datetime, window_mins: int) -> bool:
    diff = (cur_ts - past_ts).total_seconds()
    return 0 <= diff <= window_mins * 60


def _window_events(
    event: Dict[str, Any],
    history: List[Dict[str, Any]],
    types: Set[str],
    key_path: str,
    window_mins: int,
    include_current: bool,
) -> Optional[List[Dict[str, Any]]]:
    cur_key = _key_val(event, key_path)
    if cur_key is None:
        return None
    cur_ts = _parse_ts(event["ts"])
    matched: List[Dict[str, Any]] = []
    for past in history:
        if past.get("type") not in types:
            continue
        if not _strict_eq(_key_val(past, key_path), cur_key):
            continue
        if _in_window(cur_ts, _parse_ts(past["ts"]), window_mins):
            matched.append(past)
    if include_current and event.get("type") in types:
        matched.append(event)
    return matched


def _latest_earlier(
    event: Dict[str, Any],
    history: List[Dict[str, Any]],
    types: Set[str],
    key_path: str,
    predicate=None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Returns (has_key, latest_event_or_None)."""
    cur_key = _key_val(event, key_path)
    if cur_key is None:
        return (False, None)
    for past in reversed(history):
        if past.get("type") not in types:
            continue
        if not _strict_eq(_key_val(past, key_path), cur_key):
            continue
        if predicate is not None and not predicate(past):
            continue
        return (True, past)
    return (True, None)


def _distinct_count(events: List[Dict[str, Any]], field_path: str) -> int:
    seen: Set[Tuple[str, Any]] = set()
    for ev in events:
        v = _get_nested(ev, field_path)
        if v is not None:
            seen.add((_json_type(v), v))
    return len(seen)


def _sum_amount(events: List[Dict[str, Any]]) -> int:
    total = 0
    for ev in events:
        amt = ev.get("amount")
        if _is_strict_num(amt):
            total += amt
    return total


def _max_amount(events: List[Dict[str, Any]]) -> Optional[int]:
    vals = [ev["amount"] for ev in events if _is_strict_num(ev.get("amount"))]
    return max(vals) if vals else None


def compute_feature(name: str, event: Dict[str, Any], history: List[Dict[str, Any]]) -> Any:
    if name not in KNOWN_FEATURES:
        return None

    cur_ts = _parse_ts(event["ts"])

    # --- Distinct counts ---
    if name == "f.agents_90m":
        evs = _window_events(event, history, {"MFS_CASHOUT"}, "account_id", 90, True)
        return None if evs is None else _distinct_count(evs, "agent_id")

    if name == "f.cp_senders_30m":
        evs = _window_events(event, history, {"TRANSFER"}, "counterparty.account_id", 30, True)
        return None if evs is None else _distinct_count(evs, "account_id")

    if name == "f.dev_people_60m":
        evs = _window_events(event, history, {"LOGIN", "TRANSFER"}, "device_id", 60, False)
        return None if evs is None else _distinct_count(evs, "customer.id")

    if name == "f.devices_60m":
        evs = _window_events(event, history, {"LOGIN"}, "customer.id", 60, False)
        return None if evs is None else _distinct_count(evs, "device_id")

    if name == "f.payers_60m":
        evs = _window_events(event, history, {"TRANSFER"}, "counterparty.account_id", 60, False)
        return None if evs is None else _distinct_count(evs, "account_id")

    if name == "f.senders_15m":
        evs = _window_events(event, history, {"TRANSFER"}, "counterparty.account_id", 15, True)
        return None if evs is None else _distinct_count(evs, "account_id")

    if name == "f.senders_to_cp_60m":
        evs = _window_events(event, history, {"TRANSFER"}, "counterparty.account_id", 60, True)
        return None if evs is None else _distinct_count(evs, "account_id")

    # --- Simple counts ---
    if name == "f.bills_20m":
        evs = _window_events(event, history, {"BILL_PAY"}, "account_id", 20, False)
        return None if evs is None else len(evs)

    if name == "f.card_30m":
        evs = _window_events(event, history, {"CARD_TXN"}, "card_id", 30, False)
        return None if evs is None else len(evs)

    if name == "f.card_cnt_5m":
        evs = _window_events(event, history, {"CARD_TXN"}, "card_id", 5, False)
        return None if evs is None else len(evs)

    if name == "f.card_count_10m":
        evs = _window_events(event, history, {"CARD_TXN"}, "card_id", 10, False)
        return None if evs is None else len(evs)

    if name == "f.card_txn_15m":
        evs = _window_events(event, history, {"CARD_TXN"}, "card_id", 15, False)
        return None if evs is None else len(evs)

    if name == "f.cash_count_60m":
        evs = _window_events(event, history, {"MFS_CASHOUT"}, "customer.id", 60, False)
        return None if evs is None else len(evs)

    if name == "f.cashouts_10m":
        evs = _window_events(event, history, {"MFS_CASHOUT"}, "account_id", 10, False)
        return None if evs is None else len(evs)

    if name == "f.out_cnt_60m":
        evs = _window_events(event, history, MONEY_OUT_TYPES, "account_id", 60, False)
        return None if evs is None else len(evs)

    if name.startswith("f.out_count_") and name.endswith("m"):
        win = int(name[len("f.out_count_") : -1])
        evs = _window_events(event, history, MONEY_OUT_TYPES, "account_id", win, False)
        return None if evs is None else len(evs)

    # --- Filtered counts ---
    if name == "f.dev_big_60m":
        evs = _window_events(event, history, {"TRANSFER", "MFS_CASHOUT"}, "device_id", 60, False)
        if evs is None:
            return None
        return sum(1 for e in evs if _is_strict_num(e.get("amount")) and e["amount"] >= 10000)

    if name == "f.dev_fail_30m":
        evs = _window_events(event, history, {"LOGIN"}, "device_id", 30, False)
        if evs is None:
            return None
        return sum(1 for e in evs if e.get("success") is False)

    if name == "f.failed_25m":
        evs = _window_events(event, history, {"LOGIN"}, "customer.id", 25, False)
        if evs is None:
            return None
        return sum(1 for e in evs if e.get("success") is False)

    if name.startswith("f.failed_logins_") and name.endswith("m"):
        win = int(name[len("f.failed_logins_") : -1])
        evs = _window_events(event, history, {"LOGIN"}, "customer.id", win, False)
        if evs is None:
            return None
        return sum(1 for e in evs if e.get("success") is False)

    if name == "f.small_card_10m":
        evs = _window_events(event, history, {"CARD_TXN"}, "card_id", 10, False)
        if evs is None:
            return None
        return sum(1 for e in evs if _is_strict_num(e.get("amount")) and e["amount"] <= 100)

    # --- Sums ---
    if name == "f.cust_amt_60m":
        evs = _window_events(event, history, {"TRANSFER", "LOGIN"}, "customer.id", 60, False)
        return None if evs is None else _sum_amount(evs)

    if name == "f.out_new_sum_90m":
        evs = _window_events(event, history, {"TRANSFER"}, "account_id", 90, False)
        if evs is None:
            return None
        filtered = [
            e
            for e in evs
            if isinstance(e.get("counterparty"), dict)
            and e["counterparty"].get("first_seen") is None
        ]
        return _sum_amount(filtered)

    if name == "f.out_sum_30m_inc":
        evs = _window_events(event, history, MONEY_OUT_TYPES, "account_id", 30, True)
        return None if evs is None else _sum_amount(evs)

    if name.startswith("f.out_sum_") and name.endswith("m"):
        win = int(name[len("f.out_sum_") : -1])
        evs = _window_events(event, history, MONEY_OUT_TYPES, "account_id", win, False)
        return None if evs is None else _sum_amount(evs)

    # --- Maximums ---
    if name == "f.card_max_120m":
        evs = _window_events(event, history, {"CARD_TXN"}, "card_id", 120, True)
        return None if evs is None else _max_amount(evs)

    if name == "f.card_max_30m":
        evs = _window_events(event, history, {"CARD_TXN"}, "card_id", 30, False)
        return None if evs is None else _max_amount(evs)

    if name == "f.cash_max_45m":
        evs = _window_events(event, history, {"MFS_CASHOUT"}, "account_id", 45, False)
        return None if evs is None else _max_amount(evs)

    if name == "f.tr_max_60m":
        evs = _window_events(event, history, {"TRANSFER"}, "account_id", 60, False)
        return None if evs is None else _max_amount(evs)

    # --- Latest field lookups ---
    if name == "f.last_memo":
        _, latest = _latest_earlier(event, history, {"TRANSFER"}, "account_id")
        return None if latest is None else latest.get("memo")

    if name == "f.last_out_memo":
        _, latest = _latest_earlier(event, history, {"TRANSFER", "MFS_CASHOUT"}, "account_id")
        return None if latest is None else latest.get("memo")

    if name == "f.last_reset_method":
        _, latest = _latest_earlier(event, history, {"PASSWORD_RESET"}, "customer.id")
        return None if latest is None else latest.get("method")

    if name == "f.new_device":
        _, latest = _latest_earlier(event, history, {"DEVICE_CHANGE"}, "customer.id")
        return None if latest is None else latest.get("new_device_id")

    # --- Minutes since ---
    if name == "f.mins_since_device_change":
        _, latest = _latest_earlier(event, history, {"DEVICE_CHANGE"}, "customer.id")
        return None if latest is None else int((cur_ts - _parse_ts(latest["ts"])).total_seconds()) // 60

    if name == "f.mins_since_fail":
        _, latest = _latest_earlier(
            event, history, {"LOGIN"}, "customer.id", lambda e: e.get("success") is False
        )
        return None if latest is None else int((cur_ts - _parse_ts(latest["ts"])).total_seconds()) // 60

    if name == "f.mins_since_login":
        _, latest = _latest_earlier(
            event, history, {"LOGIN"}, "customer.id", lambda e: e.get("success") is True
        )
        return None if latest is None else int((cur_ts - _parse_ts(latest["ts"])).total_seconds()) // 60

    if name == "f.mins_since_out":
        _, latest = _latest_earlier(event, history, MONEY_OUT_TYPES, "account_id")
        return None if latest is None else int((cur_ts - _parse_ts(latest["ts"])).total_seconds()) // 60

    if name == "f.mins_since_reset":
        _, latest = _latest_earlier(event, history, {"PASSWORD_RESET"}, "customer.id")
        return None if latest is None else int((cur_ts - _parse_ts(latest["ts"])).total_seconds()) // 60

    if name == "f.mins_since_sim_swap":
        _, latest = _latest_earlier(event, history, {"SIM_SWAP"}, "customer.id")
        return None if latest is None else int((cur_ts - _parse_ts(latest["ts"])).total_seconds()) // 60

    return None


def _eval_leaf(fact_val: Any, op: str, target: Any) -> bool:
    if op == "is_missing":
        return fact_val is None

    if fact_val is None:
        return False

    if op == "eq":
        return _strict_eq(fact_val, target)

    if op == "neq":
        if _json_type(fact_val) != _json_type(target):
            return False
        return fact_val != target

    if op in ("gt", "gte", "lt", "lte"):
        if not _is_strict_num(fact_val) or not _is_strict_num(target):
            return False
        if op == "gt":
            return fact_val > target
        if op == "gte":
            return fact_val >= target
        if op == "lt":
            return fact_val < target
        return fact_val <= target

    if op == "in":
        if not isinstance(target, list):
            return False
        return any(_strict_eq(fact_val, el) for el in target)

    if op == "not_in":
        if not isinstance(target, list):
            return False
        return not any(_strict_eq(fact_val, el) for el in target)

    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(target, list):
            return False
        norm_fact = unicodedata.normalize("NFC", fact_val).lower()
        for el in target:
            if isinstance(el, str):
                norm_el = unicodedata.normalize("NFC", el).lower()
                if norm_el in norm_fact:
                    return True
        return False

    return False


def evaluate_condition(
    cond: Dict[str, Any],
    event: Dict[str, Any],
    computed_facts: Dict[str, Any],
) -> bool:
    if "all" in cond:
        return all(evaluate_condition(c, event, computed_facts) for c in cond["all"])
    if "any" in cond:
        return any(evaluate_condition(c, event, computed_facts) for c in cond["any"])
    if "not" in cond:
        return not evaluate_condition(cond["not"], event, computed_facts)

    fact_name = cond.get("fact", "")
    op = cond.get("op", "")
    target = cond.get("value")

    if fact_name.startswith("event."):
        fact_val = _get_nested(event, fact_name[len("event.") :])
    elif fact_name in KNOWN_BUILTIN_FACTS or fact_name in KNOWN_FEATURES:
        fact_val = computed_facts.get(fact_name)
    else:
        # Unknown keyword not in table always counts as missing
        fact_val = None

    return _eval_leaf(fact_val, op, target)


def evaluate_ruleset(
    ruleset: Dict[str, Any],
    event: Dict[str, Any],
    balance_before: int,
    history: List[Dict[str, Any]],
    confirmed_fraud_payees: Set[str],
) -> Tuple[str, List[str], List[str], bool, Dict[str, Any]]:
    """
    Returns (decision, reason_codes, matched_rule_ids, should_freeze, facts_dict).
    """
    compiled_rules = ruleset.get("compiled_rules", [])
    enabled_rules = [r for r in compiled_rules if r.get("enabled", True)]
    enabled_rules.sort(key=lambda r: (r.get("priority", 0), r.get("id", "")))

    # Compute every built-in fact and feature read by any enabled rule
    ref_facts = collect_referenced_facts(enabled_rules)
    facts_dict: Dict[str, Any] = {}
    for fname in ref_facts:
        if fname in KNOWN_BUILTIN_FACTS:
            facts_dict[fname] = compute_builtin_fact(
                fname, event, balance_before, history, confirmed_fraud_payees
            )
        else:
            facts_dict[fname] = compute_feature(fname, event, history)

    matched_rules: List[Dict[str, Any]] = []
    for rule in enabled_rules:
        if evaluate_condition(rule["when"], event, facts_dict):
            matched_rules.append(rule)
            if rule.get("stop", False):
                break

    if not matched_rules:
        default = ruleset.get("default", {"decision": "APPROVE", "reason": "NONE"})
        return (
            default.get("decision", "APPROVE"),
            [default.get("reason", "NONE")],
            [],
            False,
            facts_dict,
        )

    matched_ids = [r["id"] for r in matched_rules]

    # Pick strictest decision among matched rules: DECLINE > HOLD > APPROVE
    best_decision = "APPROVE"
    for r in matched_rules:
        d = r["then"]["decision"]
        if DECISION_SEVERITY.get(d, 0) > DECISION_SEVERITY.get(best_decision, 0):
            best_decision = d

    # Collect unique reason codes ONLY from matched rules with the winning decision
    reasons: List[str] = []
    for r in matched_rules:
        if r["then"]["decision"] != best_decision:
            continue
        rc = r["then"].get("reason", "NONE")
        if rc != "NONE" and rc not in reasons:
            reasons.append(rc)
    if not reasons:
        reasons = ["NONE"]

    should_freeze = best_decision == "DECLINE" and any(
        r["then"]["decision"] == "DECLINE" and r["then"].get("freeze", False)
        for r in matched_rules
    )

    return best_decision, reasons, matched_ids, should_freeze, facts_dict

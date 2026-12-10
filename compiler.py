import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

# Global cache: exact English rule text -> compiled {"when", "then", "stop"}
_RULE_CACHE: Dict[str, Dict[str, Any]] = {}
_CLIENT: Optional[genai.Client] = None

VALID_DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
VALID_REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}
VALID_OPS = {
    "eq",
    "neq",
    "gt",
    "gte",
    "lt",
    "lte",
    "in",
    "not_in",
    "contains_any",
    "is_missing",
}

SYSTEM_PROMPT = """You are an exact compiler that translates English banking fraud rules into structured JSON rules for the Night Watch engine.
Every English rule has ONE exact meaning. Follow all conventions strictly.

OUTPUT FORMAT:
Always return ONLY a valid JSON object with a "compiled" array (even if there is only 1 rule):
{
  "compiled": [
    {
      "id": "<exact rule id>",
      "when": <condition>,
      "then": {
        "decision": "APPROVE" | "HOLD" | "DECLINE",
        "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
        "freeze": true | false
      },
      "stop": true | false
    }
  ]
}

CONDITION GRAMMAR:
- Leaf: {"fact": "<keyword>", "op": "<operator>", "value": <value>}
  (For "is_missing", set "value": true.)
- Group: {"all": [<cond>, ...]}  (empty list [] is always true)
- Group: {"any": [<cond>, ...]}  (empty list [] is always false)
- Negation: {"not": <cond>}  (for "it is not the case that ...")

OPERATORS:
- eq, neq: exact equality / inequality (strict JSON types: int, str, bool).
  - "the number 1" -> 1 (integer); "the string \"7000\"" -> "7000" (string).
- gte: "X or more", "at least X"
- lte: "X or less", "no more than X"
- gt: "more than X"
- lt: "less than X"
- in: "is one of" (value MUST be a JSON array, even for 1 element)
- not_in: "is none of" (value MUST be a JSON array, even for 1 element; "is not equal to" is neq, NEVER not_in)
- contains_any: "contains any of these, ignoring case:" (value MUST be an array of strings, keeping exact case/spacing/Bangla)
- is_missing: "is missing or null"

OUTCOME MAPPING:
- Decisions: "approve" -> APPROVE, "hold" -> HOLD, "decline" -> DECLINE
- Reasons:
  - "account takeover" -> ACCOUNT_TAKEOVER
  - "mule activity" -> MULE_ACTIVITY
  - "social engineering scam" -> SOCIAL_ENGINEERING_SCAM
  - "card testing" -> CARD_TESTING
  - "dormant reactivation" -> DORMANT_REACTIVATION
  - "no fraud reason" -> NONE
- freeze: true ONLY if "freeze the account" is stated on a DECLINE rule; otherwise false.
- stop: true if "don't check any further rules"; false if "keep checking the rest".

ENUM VALUES (map plain words to exact enums):
- event.type: LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT
- event.customer.segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL
- event.customer.age_band: "18-25", "26-35", "36-45", "46-59", "60+"
- event.rail: NPSB, BEFTN, RTGS, INTERNAL
- event.entry_mode: ONLINE, POS
- event.verdict: FRAUD, LEGIT

EXACT KEYWORD TABLE (use ONLY these keywords when matched):

1. Event fields:
- event.type, event.amount, event.account_id, event.customer.id, event.customer.segment, event.customer.age_band, event.customer.account_age_days, event.customer.last_active_days, event.customer.avg_monthly_out, event.customer.home_geo, event.geo, event.device_id, event.rail, event.memo, event.counterparty.account_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first_seen, event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country, event.entry_mode, event.biller_category, event.source, event.source_country, event.success, event.old_device_id, event.new_device_id, event.method, event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict

2. Built-in facts:
- account.balance: available balance of account_id just before this event
- txn.hour: hour of day in Dhaka (0-23)
- txn.geo_is_home: whether geo equals customer's home_geo (boolean)
- txn.amount_pct_of_monthly_avg: amount as % of average monthly outgoing (floor(amount*100/max(1,avg_monthly_out)))
- counterparty.is_new: transfer to a payee this customer has never paid before (boolean)
- counterparty.first_seen_days: calendar days in Dhaka since customer first paid this payee
- counterparty.confirmed_fraud: analysts confirmed this payee as a fraudster (boolean)
- counterparty.mins_since_beneficiary_add: full minutes since this customer last added this payee as a beneficiary

3. Features (EXACT names & windows ONLY — do NOT substitute a different window!):
- f.agents_90m: distinct MFS agents (agent_id) of MFS cash-outs of same account in 90m (incl. current)
- f.bills_20m: count of earlier bill payments of same account in 20m
- f.card_30m: count of earlier card payments of same card in 30m
- f.card_cnt_5m: count of earlier card payments of same card in 5m
- f.card_count_10m: count of earlier card payments of same card in 10m
- f.card_max_120m: largest amount of card payments of same card in 120m (incl. current)
- f.card_max_30m: largest amount of earlier card payments of same card in 30m
- f.card_txn_15m: count of earlier card payments of same card in 15m
- f.cash_count_60m: count of earlier MFS cash-outs of same customer in 60m
- f.cash_max_45m: largest amount of earlier MFS cash-outs of same account in 45m
- f.cashouts_10m: count of earlier MFS cash-outs of same account in 10m
- f.cp_senders_30m: distinct sender accounts of transfers to same payee account in 30m (incl. current)
- f.cust_amt_60m: sum of amount over earlier transfers or logins of same customer in 60m
- f.dev_big_60m: count of earlier transfers or MFS cash-outs of same device with amount >= 10000 in 60m
- f.dev_fail_30m: count of earlier failed logins of same device in 30m
- f.dev_people_60m: distinct customers among earlier logins or transfers of same device in 60m
- f.devices_60m: distinct devices among earlier logins of same customer in 60m
- f.failed_25m: count of earlier failed logins of same customer in 25m
- f.failed_logins_20m, f.failed_logins_30m, f.failed_logins_45m, f.failed_logins_60m: count of earlier failed logins of same customer in 20, 30, 45, or 60m
- f.last_memo: memo of latest earlier transfer of same account
- f.last_out_memo: memo of latest earlier transfer or MFS cash-out of same account
- f.last_reset_method: method of latest earlier password reset of same customer
- f.mins_since_device_change: minutes since latest earlier device change of same customer
- f.mins_since_fail: minutes since latest earlier failed login of same customer
- f.mins_since_login: minutes since latest earlier successful login of same customer
- f.mins_since_out: minutes since latest earlier outgoing payment (transfer, MFS cash-out, card payment or bill payment) of same account
- f.mins_since_reset: minutes since latest earlier password reset of same customer
- f.mins_since_sim_swap: minutes since latest earlier SIM swap of same customer
- f.new_device: new_device_id of latest earlier device change of same customer
- f.out_cnt_60m: count of earlier outgoing payments (4 kinds) of same account in 60m
- f.out_count_10m, f.out_count_15m, f.out_count_20m, f.out_count_25m, f.out_count_30m: count of earlier outgoing payments (4 kinds) of same account in 10, 15, 20, 25, or 30m
- f.out_new_sum_90m: sum of amount of earlier transfers of same account to a new payee (first_seen missing/null) in 90m
- f.out_sum_30m_inc: sum of amount of outgoing payments (4 kinds) of same account in 30m (incl. current)
- f.out_sum_15m, f.out_sum_30m, f.out_sum_60m, f.out_sum_90m: sum of amount of earlier outgoing payments (4 kinds) of same account in 15, 30, 60, or 90m (excl. current)
- f.payers_60m: distinct sender accounts of earlier transfers to same payee account in 60m (excl. current)
- f.senders_15m: distinct sender accounts of transfers to same payee account in 15m (incl. current)
- f.senders_to_cp_60m: distinct sender accounts of transfers to same payee account in 60m (incl. current)
- f.small_card_10m: count of earlier card payments of same card with amount <= 100 in 10m
- f.tr_max_60m: largest amount of earlier transfers of same account in 60m

CRITICAL DISTINCTIONS:
- Pay close attention to whether the current event is included or excluded (e.g. f.payers_60m excludes current vs f.senders_to_cp_60m includes current; f.out_sum_30m excludes current vs f.out_sum_30m_inc includes current; f.cash_count_60m is same customer vs f.cashouts_10m is same account).
- Notice "it's a transfer to a payee they have never paid before" compiles ONLY to {"fact": "counterparty.is_new", "op": "eq", "value": true} (do NOT add an extra event.type == TRANSFER leaf unless the text separately states "the event is a transfer").
- If a rule intentionally mentions a fact, score, or time window NOT in the table above (e.g. "risk score", or "outgoing payments in 5 minutes"), emit "fact": "unknown.<short_name>" — NEVER map it to a different window or closest keyword!

EXAMPLE:
Input: [{"id": "R-ATO-02", "text": "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."}]
Output:
{
  "compiled": [
    {
      "id": "R-ATO-02",
      "when": {
        "all": [
          {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
          {"fact": "counterparty.is_new", "op": "eq", "value": true},
          {"any": [
            {"fact": "event.amount", "op": "gte", "value": 50000},
            {"fact": "f.out_count_10m", "op": "gte", "value": 1}
          ]}
        ]
      },
      "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true},
      "stop": true
    }
  ]
}
"""


def _validate_condition(cond: Any, depth: int = 0) -> bool:
    if depth > 10 or not isinstance(cond, dict):
        return False
    if "all" in cond:
        return isinstance(cond["all"], list) and all(_validate_condition(c, depth + 1) for c in cond["all"])
    if "any" in cond:
        return isinstance(cond["any"], list) and all(_validate_condition(c, depth + 1) for c in cond["any"])
    if "not" in cond:
        return _validate_condition(cond["not"], depth + 1)
    if "fact" in cond and "op" in cond:
        return isinstance(cond["fact"], str) and cond["op"] in VALID_OPS
    return False


def _validate_compiled_entry(entry: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    when = entry.get("when")
    then = entry.get("then")
    stop = entry.get("stop")
    if not _validate_condition(when):
        return None
    if not isinstance(then, dict) or not isinstance(stop, bool):
        return None
    decision = then.get("decision")
    reason = then.get("reason") or "NONE"
    raw_freeze = then.get("freeze", False)
    if decision not in VALID_DECISIONS or reason not in VALID_REASONS:
        return None
    freeze = bool(raw_freeze) if decision == "DECLINE" else False
    return {
        "when": when,
        "then": {"decision": decision, "reason": reason, "freeze": freeze},
        "stop": stop,
    }


def _get_client() -> genai.Client:
    global _CLIENT
    if _CLIENT is None:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY environment variable")
        _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def _extract_items(parsed: Any, expected_rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        if isinstance(parsed.get("compiled"), list):
            return parsed["compiled"]
        if isinstance(parsed.get("rules"), list):
            return parsed["rules"]
        if "when" in parsed and "then" in parsed:
            if "id" not in parsed and len(expected_rules) == 1:
                parsed["id"] = expected_rules[0]["id"]
            return [parsed]
    raise ValueError(f"Unexpected JSON shape: {str(parsed)[:200]}")


def _call_gemini_sync(rules_to_compile: List[Dict[str, Any]], model_name: str) -> Dict[str, Dict[str, Any]]:
    client = _get_client()
    user_payload = json.dumps(
        [{"id": r["id"], "text": r["text"]} for r in rules_to_compile],
        ensure_ascii=False,
    )
    prompt = f"Compile these rules into JSON:\n{user_payload}"

    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )

    raw_text = (resp.text or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    parsed = json.loads(raw_text)
    items = _extract_items(parsed, rules_to_compile)

    result_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        rid = item.get("id")
        if rid is None and len(items) == len(rules_to_compile):
            rid = rules_to_compile[idx]["id"]
        if not isinstance(rid, str):
            continue
        validated = _validate_compiled_entry(item)
        if validated is not None:
            result_by_id[rid] = validated

    if len(result_by_id) != len(rules_to_compile):
        raise ValueError(
            f"Compiled {len(result_by_id)} of {len(rules_to_compile)} rules; raw={raw_text[:300]}"
        )
    return result_by_id


async def _compile_with_hedging(uncached: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    deadline = time.monotonic() + 7.2
    primary = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

    seen = set()
    w1 = [m for m in (primary, "gemini-3.1-flash-lite") if m and not (m in seen or seen.add(m))]
    w2 = [m for m in ("gemini-3.8-flash", "gemini-4-hydrogen") if m not in seen]

    pending: Dict[asyncio.Task, str] = {}
    last_err: Optional[Exception] = None

    def launch(model_name: str) -> None:
        t = asyncio.create_task(asyncio.to_thread(_call_gemini_sync, uncached, model_name))
        pending[t] = model_name

    def cancel_all() -> None:
        for t in list(pending.keys()):
            if not t.done():
                t.cancel()

    try:
        for m in w1:
            launch(m)

        wave2_launched = False
        retry_launched = False
        hedge_at = time.monotonic() + 1.5

        while True:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0.15:
                break

            if not pending:
                if not wave2_launched and w2:
                    wave2_launched = True
                    for m in w2:
                        launch(m)
                    continue
                if not retry_launched and remaining > 1.5:
                    retry_launched = True
                    await asyncio.sleep(min(0.4, remaining - 1.0))
                    for m in w1:
                        launch(m)
                    continue
                break

            wait_timeout = remaining
            if not wave2_launched and w2:
                until_hedge = hedge_at - now
                if until_hedge <= 0:
                    wave2_launched = True
                    for m in w2:
                        launch(m)
                    continue
                wait_timeout = min(wait_timeout, until_hedge)

            done, _ = await asyncio.wait(
                pending.keys(),
                timeout=wait_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in done:
                model_name = pending.pop(task)
                try:
                    return task.result()
                except Exception as exc:
                    print(f"[compiler] model={model_name} failed: {repr(exc)}", flush=True)
                    last_err = exc

        raise RuntimeError(f"Rule compilation failed: {repr(last_err)}")
    finally:
        cancel_all()


async def compile_ruleset(raw_ruleset: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compiles all enabled rules in raw_ruleset, using cache and hedged Gemini API calls.
    Raises ValueError/RuntimeError if compilation fails (caller returns 422).
    """
    rules = raw_ruleset.get("rules", [])
    compiled_rules: List[Dict[str, Any]] = []
    uncached: List[Dict[str, Any]] = []

    for r in rules:
        if not r.get("enabled", True):
            continue
        text = r["text"]
        if text not in _RULE_CACHE:
            uncached.append(r)

    if uncached:
        compiled_map = await _compile_with_hedging(uncached)
        for r in uncached:
            _RULE_CACHE[r["text"]] = compiled_map[r["id"]]

    for r in rules:
        if not r.get("enabled", True):
            continue
        c = _RULE_CACHE[r["text"]]
        compiled_rules.append(
            {
                "id": r["id"],
                "priority": r["priority"],
                "enabled": True,
                "when": c["when"],
                "then": c["then"],
                "stop": c["stop"],
            }
        )

    return {
        "version": raw_ruleset.get("version", ""),
        "default": raw_ruleset.get("default", {"decision": "APPROVE", "reason": "NONE"}),
        "compiled_rules": compiled_rules,
    }

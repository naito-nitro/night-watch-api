import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from compiler import compile_ruleset
from engine import evaluate_ruleset
from validator import (
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    validate_envelope_and_type,
    validate_event_body,
)

app = FastAPI(title="Night Watch API")

ACK_BODY: Dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


def canonical_payload(event: Dict[str, Any]) -> str:
    # Duplicates have identical payload except received_at may differ
    cleaned = {k: v for k, v in event.items() if k != "received_at"}
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def format_fact_value(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def build_explanation(
    decision: str,
    reason_codes: List[str],
    matched_rules: List[str],
    facts: Optional[Dict[str, Any]] = None,
) -> str:
    reasons_str = ", ".join(reason_codes)
    if matched_rules:
        prefix = f"{decision} by {', '.join(matched_rules)} ({reasons_str})"
    else:
        prefix = f"{decision} ({reasons_str})"
    if facts:
        facts_str = ", ".join(f"{k}={format_fact_value(v)}" for k, v in facts.items())
        return f"{prefix}; facts: {facts_str}."
    return f"{prefix}."


class NightSession:
    def __init__(self, session_id: str, config: Dict[str, Any]) -> None:
        self.session_id = session_id
        self.hold_capacity_per_hour: int = config["hold_capacity_per_hour"]
        self.gap_timeout_s: float = config["gap_timeout_ms"] / 1000.0

        self.balances: Dict[str, int] = {}
        self.accounts_set: Set[str] = set()
        for acc in config["accounts"]:
            aid = acc["account_id"]
            self.balances[aid] = acc["balance"]
            self.accounts_set.add(aid)

        self.frozen_accounts: Set[str] = set()
        self.confirmed_fraud_payees: Set[str] = set()
        self.holds_per_hour: Dict[str, int] = {}
        self.open_holds: Dict[int, Dict[str, Any]] = {}

        self.history: List[Dict[str, Any]] = []
        self.events_by_seq: Dict[int, Dict[str, Any]] = {}
        self.ruleset: Dict[str, Any] = {
            "version": config["rules"].get("version", ""),
            "default": config["rules"].get(
                "default", {"decision": "APPROVE", "reason": "NONE"}
            ),
            "compiled_rules": [],
        }

        # Sequencing & idempotency state
        self.lock = asyncio.Lock()
        self.cond = asyncio.Condition(self.lock)
        self.next_seq: int = 1
        self.active_seq: Optional[int] = None
        self.waiting_seqs: Set[int] = set()
        self.pending_payloads: Dict[int, str] = {}
        self.processed: Dict[int, Tuple[str, int, Dict[str, Any]]] = {}
        self.skipped: Set[int] = set()
        self.gap_deadline: Optional[float] = None
        self.gap_for_seq: Optional[int] = None

    def _apply_analyst_verdict(self, event: Dict[str, Any]) -> None:
        ref_seq = event["ref_seq"]
        verdict = event["verdict"]

        # Money effect only if ref_seq is an open HOLD
        if ref_seq in self.open_holds:
            hold = self.open_holds.pop(ref_seq)
            if verdict == "FRAUD":
                self.balances[hold["account_id"]] += hold["amount"]
            elif verdict == "LEGIT":
                if hold["type"] == "TRANSFER" and hold["rail"] == "INTERNAL":
                    cp_acc = hold["counterparty_account_id"]
                    if cp_acc in self.balances:
                        self.balances[cp_acc] += hold["amount"]

        # Confirmed fraud payee applies to ANY earlier TRANSFER on FRAUD verdict
        if verdict == "FRAUD" and ref_seq in self.events_by_seq:
            ref_ev = self.events_by_seq[ref_seq]
            if ref_ev.get("type") == "TRANSFER":
                cp = ref_ev.get("counterparty")
                if isinstance(cp, dict) and isinstance(cp.get("account_id"), str):
                    self.confirmed_fraud_payees.add(cp["account_id"])

    def _process_money_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        etype = event["type"]
        seq = event["seq"]
        account_id = event["account_id"]
        amount = event["amount"]

        # Step 1: Money coming in
        if etype in MONEY_IN_TYPES:
            self.balances[account_id] += amount
            return {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[account_id],
                "explanation": build_explanation("APPROVE", ["NONE"], []),
            }

        # Step 2: Frozen account
        if account_id in self.frozen_accounts:
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[account_id],
                "explanation": build_explanation("DECLINE", ["ACCOUNT_FROZEN"], []),
            }

        # Step 3: Insufficient funds
        balance_before = self.balances[account_id]
        if balance_before < amount:
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": balance_before,
                "explanation": build_explanation("DECLINE", ["INSUFFICIENT_FUNDS"], []),
            }

        # Step 4: Rule engine
        decision, reason_codes, matched_rules, should_freeze, facts_dict = (
            evaluate_ruleset(
                self.ruleset,
                event,
                balance_before,
                self.history,
                self.confirmed_fraud_payees,
            )
        )

        # Step 5: Hold capacity (by Dhaka clock hour of event ts)
        if decision == "HOLD":
            hour_key = event["ts"][:13]  # YYYY-MM-DDTHH in +06:00
            used = self.holds_per_hour.get(hour_key, 0)
            if used >= self.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                self.holds_per_hour[hour_key] = used + 1

        # Step 6: Freeze
        actions: List[Dict[str, Any]] = []
        if decision == "DECLINE" and should_freeze:
            actions = [{"type": "FREEZE", "account_id": account_id}]
            self.frozen_accounts.add(account_id)

        # Step 7: Apply balance changes and open holds
        if decision == "APPROVE":
            self.balances[account_id] -= amount
            if etype == "TRANSFER" and event.get("rail") == "INTERNAL":
                cp_acc = event["counterparty"]["account_id"]
                self.balances[cp_acc] += amount
        elif decision == "HOLD":
            self.balances[account_id] -= amount
            cp = event.get("counterparty") or {}
            self.open_holds[seq] = {
                "account_id": account_id,
                "amount": amount,
                "type": etype,
                "rail": event.get("rail"),
                "counterparty_account_id": cp.get("account_id"),
            }

        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": self.balances[account_id],
            "facts": facts_dict,
            "explanation": build_explanation(
                decision, reason_codes, matched_rules, facts_dict
            ),
        }

    async def handle_event(
        self, event: Dict[str, Any], payload_key: str
    ) -> Tuple[int, Dict[str, Any]]:
        seq = event["seq"]
        etype = event["type"]

        async with self.cond:
            # 1. Already processed -> idempotency check
            if seq in self.processed:
                stored_payload, status, body = self.processed[seq]
                if stored_payload == payload_key:
                    return (status, body)
                return (409, {"error": "PAYLOAD_MISMATCH"})

            # 2. Already skipped -> stale
            if seq in self.skipped or seq < self.next_seq:
                return (409, {"error": "STALE_SEQ"})

            # 3. Duplicate arriving concurrently while first copy is waiting/running
            if seq in self.pending_payloads:
                if self.pending_payloads[seq] != payload_key:
                    return (409, {"error": "PAYLOAD_MISMATCH"})
                while seq not in self.processed and seq not in self.skipped:
                    await self.cond.wait()
                if seq in self.processed:
                    _, status, body = self.processed[seq]
                    return (status, body)
                return (409, {"error": "STALE_SEQ"})

            # Register this seq as pending
            self.pending_payloads[seq] = payload_key
            self.waiting_seqs.add(seq)
            self.cond.notify_all()

            try:
                # Wait until it's our turn (seq == next_seq and nobody else is active)
                while True:
                    if seq in self.skipped:
                        return (409, {"error": "STALE_SEQ"})

                    if seq == self.next_seq and self.active_seq is None:
                        break

                    # If another event is actively running (e.g., RULES_UPDATE compiling),
                    # wait without starting a gap timer.
                    if self.active_seq is not None:
                        await self.cond.wait()
                        continue

                    # If next_seq is already queued in waiting_seqs, wake it and wait.
                    if self.next_seq in self.waiting_seqs:
                        self.cond.notify_all()
                        await self.cond.wait()
                        continue

                    # Otherwise, next_seq is genuinely missing -> manage gap timer
                    now = time.monotonic()
                    if self.gap_for_seq != self.next_seq or self.gap_deadline is None:
                        self.gap_for_seq = self.next_seq
                        self.gap_deadline = now + self.gap_timeout_s

                    remaining = self.gap_deadline - now
                    if remaining <= 0:
                        # Gap timed out: skip missing seqs up to the smallest waiting seq
                        target = min(self.waiting_seqs)
                        for missing in range(self.next_seq, target):
                            self.skipped.add(missing)
                        self.next_seq = target
                        self.gap_deadline = None
                        self.gap_for_seq = None
                        self.cond.notify_all()
                        continue

                    try:
                        await asyncio.wait_for(self.cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        pass

                # It is our turn! Claim active_seq so no other event runs or skips us
                self.waiting_seqs.discard(seq)
                self.active_seq = seq
                self.gap_deadline = None
                self.gap_for_seq = None
            except BaseException:
                self.waiting_seqs.discard(seq)
                self.pending_payloads.pop(seq, None)
                self.cond.notify_all()
                raise

        # Execute event (network I/O for rule compilation happens outside self.lock)
        status = 200
        body: Dict[str, Any] = ACK_BODY
        compiled_ruleset: Optional[Dict[str, Any]] = None
        compile_failed = False

        if etype in ("SESSION_START", "RULES_UPDATE"):
            raw_rules = (
                event["config"]["rules"] if etype == "SESSION_START" else event["rules"]
            )
            try:
                compiled_ruleset = await compile_ruleset(raw_rules)
            except Exception:
                compile_failed = True

        # Commit results and advance next_seq under lock
        async with self.cond:
            try:
                if etype == "SESSION_START":
                    if compile_failed or compiled_ruleset is None:
                        status = 422
                        body = {"error": "COMPILATION_FAILED"}
                    else:
                        self.ruleset = compiled_ruleset
                        status = 200
                        body = ACK_BODY
                    self.events_by_seq[seq] = event
                    self.history.append(event)

                elif etype == "RULES_UPDATE":
                    if compile_failed or compiled_ruleset is None:
                        status = 422
                        body = {"error": "COMPILATION_FAILED"}
                    else:
                        self.ruleset = compiled_ruleset
                        status = 200
                        body = ACK_BODY
                    self.events_by_seq[seq] = event
                    self.history.append(event)

                elif etype == "ANALYST_VERDICT":
                    self._apply_analyst_verdict(event)
                    self.events_by_seq[seq] = event
                    self.history.append(event)
                    status = 200
                    body = ACK_BODY

                elif etype in MONEY_IN_TYPES or etype in MONEY_OUT_TYPES:
                    body = self._process_money_event(event)
                    self.events_by_seq[seq] = event
                    self.history.append(event)
                    status = 200

                else:
                    # LOGIN, SIM_SWAP, DEVICE_CHANGE, PASSWORD_RESET, BENEFICIARY_ADD, SESSION_END
                    self.events_by_seq[seq] = event
                    self.history.append(event)
                    status = 200
                    body = ACK_BODY

                self.processed[seq] = (payload_key, status, body)
                self.next_seq = seq + 1
            finally:
                self.active_seq = None
                self.pending_payloads.pop(seq, None)
                self.cond.notify_all()

            return (status, body)


SESSIONS: Dict[str, NightSession] = {}
SESSIONS_LOCK = asyncio.Lock()


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    # 1. Parse JSON body
    try:
        raw_bytes = await request.body()
        event = json.loads(raw_bytes)
    except Exception:
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    # 2. Validate envelope & event type
    env_err = validate_envelope_and_type(event)
    if env_err is not None:
        return JSONResponse(status_code=env_err[0], content={"error": env_err[1]})

    session_id: str = event["session_id"]
    etype: str = event["type"]
    seq: int = event["seq"]
    payload_key = canonical_payload(event)

    # 3. Lookup or create session
    if etype == "SESSION_START":
        async with SESSIONS_LOCK:
            session = SESSIONS.get(session_id)
            if session is None:
                body_err = validate_event_body(event)
                if body_err is not None:
                    return JSONResponse(
                        status_code=body_err[0], content={"error": body_err[1]}
                    )
                if seq != 1:
                    return JSONResponse(
                        status_code=400, content={"error": "INVALID_FIELD"}
                    )
                session = NightSession(session_id, event["config"])
                SESSIONS[session_id] = session
        status, resp_body = await session.handle_event(event, payload_key)
        return JSONResponse(status_code=status, content=resp_body)

    session = SESSIONS.get(session_id)
    if session is None:
        return JSONResponse(status_code=400, content={"error": "UNKNOWN_SESSION"})

    # 4. Validate event body & account existence (invalid 400s never touch state or seq)
    body_err = validate_event_body(event, session.accounts_set)
    if body_err is not None:
        return JSONResponse(status_code=body_err[0], content={"error": body_err[1]})

    # 5. Process event in-order with concurrency, gap timeout, and idempotency
    status, resp_body = await session.handle_event(event, payload_key)
    return JSONResponse(status_code=status, content=resp_body)

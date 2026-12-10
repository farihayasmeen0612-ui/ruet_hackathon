"""Bank ledger mechanics, holds, Dhaka hourly capacity, freezes, and verdicts (Phase 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from app.features import dhaka_hour_key
from app.validation import MONEY_IN_TYPES, MONEY_TYPES

if TYPE_CHECKING:
    from app.session import ResponseTuple, SessionState


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled (HTTP 422)."""


@dataclass
class RuleEvalResult:
    decision: str
    reason_codes: list[str]
    matched_rules: list[str]
    should_freeze: bool
    facts: dict[str, Any]
    explanation: str


RuleCompilerFn = Callable[[dict[str, Any]], Any]
RuleEvaluatorFn = Callable[["SessionState", dict[str, Any], Any], RuleEvalResult]


def _ack_response() -> dict[str, Any]:
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


def _default_compile(raw_ruleset: dict[str, Any]) -> dict[str, Any]:
    """Fallback compiler before Phase 4 compiler is wired."""
    return {
        "version": raw_ruleset.get("version", ""),
        "default": raw_ruleset.get("default", {"decision": "APPROVE", "reason": "NONE"}),
        "rules": [],
    }


def _default_evaluate(
    session: SessionState, event: dict[str, Any], compiled_ruleset: Any
) -> RuleEvalResult:
    """Fallback evaluator returning ruleset default before Phase 4 engine is wired."""
    default = (
        compiled_ruleset.get("default", {"decision": "APPROVE", "reason": "NONE"})
        if isinstance(compiled_ruleset, dict)
        else getattr(compiled_ruleset, "default", {"decision": "APPROVE", "reason": "NONE"})
    )
    decision = default["decision"]
    reason = default["reason"]
    return RuleEvalResult(
        decision=decision,
        reason_codes=[reason],
        matched_rules=[],
        should_freeze=False,
        facts={},
        explanation=f"{decision} by default ({reason}).",
    )


class BankProcessor:
    """Executes valid, in-order events against a session's bank state."""

    def __init__(
        self,
        compiler_fn: RuleCompilerFn | None = None,
        evaluator_fn: RuleEvaluatorFn | None = None,
    ) -> None:
        self._compiler_fn: RuleCompilerFn = compiler_fn or _default_compile
        self._evaluator_fn: RuleEvaluatorFn = evaluator_fn or _default_evaluate

    def set_rule_engine(
        self, compiler_fn: RuleCompilerFn, evaluator_fn: RuleEvaluatorFn
    ) -> None:
        self._compiler_fn = compiler_fn
        self._evaluator_fn = evaluator_fn

    def process_event(
        self, session: SessionState, event: dict[str, Any]
    ) -> ResponseTuple:
        ev_type: str = event["type"]
        seq: int = event["seq"]

        if ev_type == "SESSION_START":
            raw_rules = event["config"]["rules"]
            try:
                session.active_ruleset = self._compiler_fn(raw_rules)
            except CompilationError:
                session.active_ruleset = _default_compile(
                    {"version": raw_rules.get("version", ""), "default": raw_rules["default"]}
                )
                return 422, {"error": "COMPILATION_FAILED"}
            self._record_history(session, seq, event)
            return 200, _ack_response()

        if ev_type == "RULES_UPDATE":
            raw_rules = event["rules"]
            try:
                compiled = self._compiler_fn(raw_rules)
            except CompilationError:
                return 422, {"error": "COMPILATION_FAILED"}
            session.active_ruleset = compiled
            self._record_history(session, seq, event)
            return 200, _ack_response()

        if ev_type == "ANALYST_VERDICT":
            self._handle_analyst_verdict(session, event)
            self._record_history(session, seq, event)
            return 200, _ack_response()

        if ev_type not in MONEY_TYPES:
            self._record_history(session, seq, event)
            return 200, _ack_response()

        return self._process_money_event(session, event)

    @staticmethod
    def _record_history(
        session: SessionState, seq: int, event: dict[str, Any]
    ) -> None:
        session.history.append(event)
        session.events_by_seq[seq] = event

    @staticmethod
    def _handle_analyst_verdict(
        session: SessionState, event: dict[str, Any]
    ) -> None:
        ref_seq: int = event["ref_seq"]
        verdict: str = event["verdict"]

        if ref_seq in session.open_holds:
            hold = session.open_holds.pop(ref_seq)
            if verdict == "FRAUD":
                session.accounts[hold["account_id"]]["balance"] += hold["amount"]
            elif verdict == "LEGIT" and hold["is_internal"]:
                session.accounts[hold["receiver_account_id"]]["balance"] += hold[
                    "amount"
                ]

        ref_event = session.events_by_seq.get(ref_seq)
        if (
            ref_event is not None
            and ref_event.get("type") == "TRANSFER"
            and verdict == "FRAUD"
        ):
            session.confirmed_fraud_payees.add(
                ref_event["counterparty"]["account_id"]
            )

    def _process_money_event(
        self, session: SessionState, event: dict[str, Any]
    ) -> ResponseTuple:
        ev_type: str = event["type"]
        seq: int = event["seq"]
        account_id: str = event["account_id"]
        amount: int = event["amount"]
        acc = session.accounts[account_id]

        # Step 1: Money coming in
        if ev_type in MONEY_IN_TYPES:
            acc["balance"] += amount
            self._record_history(session, seq, event)
            return 200, {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc["balance"],
                "explanation": f"APPROVE incoming {ev_type} of {amount} Taka.",
            }

        # Step 2: Frozen account
        if account_id in session.frozen_accounts:
            self._record_history(session, seq, event)
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc["balance"],
                "explanation": f"DECLINE because account {account_id} is frozen (ACCOUNT_FROZEN).",
            }

        # Step 3: Funds
        if acc["balance"] < amount:
            self._record_history(session, seq, event)
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc["balance"],
                "explanation": (
                    f"DECLINE because available balance {acc['balance']} is lower than "
                    f"amount {amount} (INSUFFICIENT_FUNDS)."
                ),
            }

        # Step 4: Rule engine
        eval_res = self._evaluator_fn(session, event, session.active_ruleset)
        decision = eval_res.decision
        reason_codes = list(eval_res.reason_codes)
        matched_rules = list(eval_res.matched_rules)
        facts = eval_res.facts
        explanation = eval_res.explanation

        # Step 5: Hold capacity (Dhaka hour)
        if decision == "HOLD":
            hour_key = dhaka_hour_key(event["ts"])
            used = session.hourly_hold_counts.get(hour_key, 0)
            if used >= session.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
                explanation = (
                    f"APPROVE (HOLD_CAPACITY_EXCEEDED for {hour_key}); "
                    f"original: {explanation}"
                )
            else:
                session.hourly_hold_counts[hour_key] = used + 1

        # Step 6: Freeze
        actions: list[dict[str, str]] = []
        if decision == "DECLINE" and eval_res.should_freeze:
            actions = [{"type": "FREEZE", "account_id": account_id}]
            session.frozen_accounts.add(account_id)

        # Step 7: Apply and store
        is_internal = ev_type == "TRANSFER" and event["rail"] == "INTERNAL"
        receiver_id = (
            event["counterparty"]["account_id"] if is_internal else None
        )

        if decision == "APPROVE":
            acc["balance"] -= amount
            if is_internal and receiver_id is not None:
                session.accounts[receiver_id]["balance"] += amount
        elif decision == "HOLD":
            acc["balance"] -= amount
            session.open_holds[seq] = {
                "account_id": account_id,
                "amount": amount,
                "is_internal": is_internal,
                "receiver_account_id": receiver_id,
            }

        self._record_history(session, seq, event)
        return 200, {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": acc["balance"],
            "facts": facts,
            "explanation": explanation,
        }

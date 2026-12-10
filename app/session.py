"""Per-session state, locking, out-of-order sequencing, and idempotency (Phase 2)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from app.validation import MONEY_TYPES, ValidationError, validate_event_schema

ResponseTuple = tuple[int, dict[str, Any]]
EventProcessor = Callable[["SessionState", dict[str, Any]], ResponseTuple]


def canonicalize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass
class PendingEvent:
    seq: int
    canonical_payload: str
    event: dict[str, Any]
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    result: ResponseTuple | None = None


@dataclass
class SessionState:
    session_id: str
    config: dict[str, Any]
    gap_timeout_ms: int
    hold_capacity_per_hour: int
    accounts: dict[str, dict[str, Any]]
    account_ids: frozenset[str]
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_seq: int = 1
    processed: dict[int, tuple[str, int, dict[str, Any]]] = field(default_factory=dict)
    pending: dict[int, PendingEvent] = field(default_factory=dict)
    gap_task: asyncio.Task[None] | None = None
    gap_target_seq: int | None = None

    # State used by Phases 3 & 4
    history: list[dict[str, Any]] = field(default_factory=list)
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    frozen_accounts: set[str] = field(default_factory=set)
    open_holds: dict[int, dict[str, Any]] = field(default_factory=dict)
    hourly_hold_counts: dict[str, int] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    active_ruleset: Any = None


def _default_processor(session: SessionState, event: dict[str, Any]) -> ResponseTuple:
    """Placeholder event processor for Phase 2 testing before Phases 3 & 4."""
    return (
        200,
        {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        },
    )


class SessionManager:
    """Manages isolated night sessions, out-of-order buffering, and idempotency."""

    def __init__(self, processor: EventProcessor | None = None) -> None:
        self.sessions: dict[str, SessionState] = {}
        self._registry_lock = asyncio.Lock()
        self._processor: EventProcessor = processor or _default_processor

    def set_processor(self, processor: EventProcessor) -> None:
        self._processor = processor

    async def handle_event(self, event: dict[str, Any]) -> ResponseTuple:
        validate_event_schema(event)

        session_id: str = event["session_id"]
        seq: int = event["seq"]
        ev_type: str = event["type"]
        canonical = canonicalize(event)

        if ev_type == "SESSION_START":
            session = await self._get_or_create_session(session_id, event["config"])
        else:
            session = self.sessions.get(session_id)
            if session is None:
                raise ValidationError(400, "UNKNOWN_SESSION")
            self._validate_accounts(session, event)

        pend_to_wait: PendingEvent | None = None

        async with session.lock:
            if seq in session.processed:
                stored_canonical, status, body = session.processed[seq]
                if canonical == stored_canonical:
                    return status, body
                return 409, {"error": "PAYLOAD_MISMATCH"}

            if seq < session.next_seq:
                return 409, {"error": "STALE_SEQ"}

            if seq in session.pending:
                existing = session.pending[seq]
                if canonical != existing.canonical_payload:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                pend_to_wait = existing
            elif seq == session.next_seq:
                self._cancel_gap_timer_if_target(session, seq)
                status, body = self._execute_and_store(session, seq, canonical, event)
                session.next_seq += 1
                self._drain_contiguous(session)
                self._ensure_gap_timer(session)
                return status, body
            else:
                pend_to_wait = PendingEvent(
                    seq=seq,
                    canonical_payload=canonical,
                    event=event,
                )
                session.pending[seq] = pend_to_wait
                self._ensure_gap_timer(session)

        assert pend_to_wait is not None
        await pend_to_wait.done_event.wait()
        assert pend_to_wait.result is not None
        return pend_to_wait.result

    async def _get_or_create_session(
        self, session_id: str, config: dict[str, Any]
    ) -> SessionState:
        async with self._registry_lock:
            existing = self.sessions.get(session_id)
            if existing is not None:
                return existing

            accounts: dict[str, dict[str, Any]] = {}
            for acc in config["accounts"]:
                accounts[acc["account_id"]] = {
                    "account_id": acc["account_id"],
                    "customer_id": acc["customer_id"],
                    "balance": acc["balance"],
                }

            session = SessionState(
                session_id=session_id,
                config=config,
                gap_timeout_ms=config["gap_timeout_ms"],
                hold_capacity_per_hour=config["hold_capacity_per_hour"],
                accounts=accounts,
                account_ids=frozenset(accounts.keys()),
            )
            self.sessions[session_id] = session
            return session

    @staticmethod
    def _validate_accounts(session: SessionState, event: dict[str, Any]) -> None:
        ev_type = event["type"]
        if ev_type not in MONEY_TYPES:
            return
        if event["account_id"] not in session.account_ids:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
        if ev_type == "TRANSFER" and event["rail"] == "INTERNAL":
            if event["counterparty"]["account_id"] not in session.account_ids:
                raise ValidationError(400, "UNKNOWN_ACCOUNT")

    def _execute_and_store(
        self,
        session: SessionState,
        seq: int,
        canonical: str,
        event: dict[str, Any],
    ) -> ResponseTuple:
        status, body = self._processor(session, event)
        session.processed[seq] = (canonical, status, body)
        return status, body

    def _drain_contiguous(self, session: SessionState) -> None:
        while session.next_seq in session.pending:
            pend = session.pending.pop(session.next_seq)
            result = self._execute_and_store(
                session, pend.seq, pend.canonical_payload, pend.event
            )
            pend.result = result
            pend.done_event.set()
            session.next_seq += 1

    @staticmethod
    def _cancel_gap_timer_if_target(session: SessionState, seq: int) -> None:
        if session.gap_task is not None and session.gap_target_seq == seq:
            session.gap_task.cancel()
            session.gap_task = None
            session.gap_target_seq = None

    def _ensure_gap_timer(self, session: SessionState) -> None:
        if not session.pending:
            if session.gap_task is not None:
                session.gap_task.cancel()
                session.gap_task = None
                session.gap_target_seq = None
            return

        if session.gap_task is not None and session.gap_target_seq == session.next_seq:
            return

        if session.gap_task is not None:
            session.gap_task.cancel()

        target_seq = session.next_seq
        timeout_s = session.gap_timeout_ms / 1000.0
        session.gap_target_seq = target_seq
        session.gap_task = asyncio.create_task(
            self._run_gap_timer(session, target_seq, timeout_s)
        )

    async def _run_gap_timer(
        self, session: SessionState, target_seq: int, timeout_s: float
    ) -> None:
        try:
            await asyncio.sleep(timeout_s)
        except asyncio.CancelledError:
            return

        async with session.lock:
            if session.next_seq != target_seq:
                return
            session.gap_task = None
            session.gap_target_seq = None
            # Give up on target_seq so buffered later events can proceed.
            session.next_seq += 1
            self._drain_contiguous(session)
            self._ensure_gap_timer(session)

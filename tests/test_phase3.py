from typing import Any

import pytest

from app.bank import BankProcessor, CompilationError, RuleEvalResult
from app.features import resolve_fact
from app.session import SessionManager, SessionState


def make_session_start(
    session_id: str = "S-3",
    hold_capacity_per_hour: int = 2,
    accounts: list[dict[str, Any]] | None = None,
    version: str = "R-1",
) -> dict[str, Any]:
    if accounts is None:
        accounts = [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 20000},
        ]
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": 1500,
            "accounts": accounts,
            "rules": {
                "version": version,
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def make_customer(cid: str = "C-1", avg_monthly_out: int = 30000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 2,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": "Rajshahi",
    }


def make_transfer(
    session_id: str,
    seq: int,
    ts: str,
    account_id: str = "A-1",
    cid: str = "C-1",
    amount: int = 1000,
    rail: str = "NPSB",
    cp_account_id: str = "X-1",
    first_seen: str | None = None,
    geo: str = "Dhaka",
    device_id: str = "D-1",
    memo: str | None = None,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer(cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_account_id,
            "bank": "Test Bank",
            "name": "Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


@pytest.mark.anyio
async def test_builtin_facts_and_64bit_math() -> None:
    bank = BankProcessor()
    mgr = SessionManager(processor=bank.process_event)
    await mgr.handle_event(
        make_session_start(
            "S-BF",
            accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10_000_000_000}],
        )
    )
    session = mgr.sessions["S-BF"]

    # Beneficiary add at 22:10:00
    await mgr.handle_event(
        {
            "session_id": "S-BF",
            "seq": 2,
            "type": "BENEFICIARY_ADD",
            "ts": "2026-12-10T22:10:00+06:00",
            "received_at": "2026-12-10T22:10:00+06:00",
            "customer": make_customer("C-1"),
            "beneficiary": {"account_id": "X-99", "bank": "EBL", "name": "N"},
        }
    )

    # Transfer at 23:25:59 (75 mins, 59s -> 75 full mins; Dhaka hour 23; first_seen 2026-12-08 -> 2 days)
    tr = make_transfer(
        "S-BF",
        seq=3,
        ts="2026-12-10T23:25:59+06:00",
        cp_account_id="X-99",
        first_seen="2026-12-08",
        geo="Rajshahi",
        amount=5_000_000_001,
    )
    assert resolve_fact(session, tr, "account.balance") == 10_000_000_000
    assert resolve_fact(session, tr, "txn.hour") == 23
    assert resolve_fact(session, tr, "txn.geo_is_home") is True
    assert resolve_fact(session, tr, "txn.amount_pct_of_monthly_avg") == (5_000_000_001 * 100) // 30000
    assert resolve_fact(session, tr, "counterparty.is_new") is False
    assert resolve_fact(session, tr, "counterparty.first_seen_days") == 2
    assert resolve_fact(session, tr, "counterparty.confirmed_fraud") is False
    assert resolve_fact(session, tr, "counterparty.mins_since_beneficiary_add") == 75

    # CARD_TXN has no geo and is not TRANSFER
    card = {
        "session_id": "S-BF",
        "seq": 4,
        "type": "CARD_TXN",
        "ts": "2026-12-10T23:30:00+06:00",
        "received_at": "2026-12-10T23:30:00+06:00",
        "customer": make_customer("C-1", avg_monthly_out=0),
        "account_id": "A-1",
        "amount": 55,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "POS",
    }
    assert resolve_fact(session, card, "txn.geo_is_home") is None
    assert resolve_fact(session, card, "txn.amount_pct_of_monthly_avg") == 5500
    assert resolve_fact(session, card, "counterparty.is_new") is None
    assert resolve_fact(session, card, "counterparty.confirmed_fraud") is None


@pytest.mark.anyio
async def test_features_windows_keys_and_inclusivity() -> None:
    bank = BankProcessor()
    mgr = SessionManager(processor=bank.process_event)
    await mgr.handle_event(make_session_start("S-FEAT"))
    session = mgr.sessions["S-FEAT"]

    # seq 2: failed login at 22:00:00
    await mgr.handle_event(
        {
            "session_id": "S-FEAT",
            "seq": 2,
            "type": "LOGIN",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "customer": make_customer("C-1"),
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": False,
        }
    )
    # seq 3: transfer with memo at 22:10:00 (new payee)
    await mgr.handle_event(
        make_transfer(
            "S-FEAT",
            seq=3,
            ts="2026-12-10T22:10:00+06:00",
            amount=10000,
            cp_account_id="X-1",
            first_seen=None,
            memo="first memo",
        )
    )
    # seq 4: transfer WITHOUT memo at 22:20:00 (same account, different payee)
    await mgr.handle_event(
        make_transfer(
            "S-FEAT",
            seq=4,
            ts="2026-12-10T22:20:00+06:00",
            amount=2500,
            cp_account_id="X-2",
            first_seen="2026-12-01",
            memo=None,
        )
    )
    # seq 5: another sender (A-2 / C-2) sends to X-1 at 22:25:00
    await mgr.handle_event(
        make_transfer(
            "S-FEAT",
            seq=5,
            ts="2026-12-10T22:25:00+06:00",
            account_id="A-2",
            cid="C-2",
            amount=500,
            cp_account_id="X-1",
            first_seen=None,
        )
    )

    # Current candidate event at 22:30:00 from A-1 to X-1 (amount 3000)
    cur = make_transfer(
        "S-FEAT",
        seq=6,
        ts="2026-12-10T22:30:00+06:00",
        account_id="A-1",
        cid="C-1",
        amount=3000,
        cp_account_id="X-1",
        first_seen=None,
    )

    # Exact 30m window boundary [22:00:00, 22:30:00] includes 22:00:00
    assert resolve_fact(session, cur, "f.failed_logins_30m") == 1
    assert resolve_fact(session, cur, "f.failed_25m") == 0
    assert resolve_fact(session, cur, "f.mins_since_fail") == 30
    assert resolve_fact(session, cur, "f.out_count_20m") == 2  # seq 3 at 22:10, seq 4 at 22:20
    assert resolve_fact(session, cur, "f.out_sum_30m") == 12500  # current excluded
    assert resolve_fact(session, cur, "f.out_sum_30m_inc") == 15500  # current included
    assert resolve_fact(session, cur, "f.out_new_sum_90m") == 10000  # only seq 3 had first_seen=None
    assert resolve_fact(session, cur, "f.dev_big_60m") == 1  # seq 3 had amount 10000
    assert resolve_fact(session, cur, "f.cust_amt_60m") == 12500  # login at seq 2 skipped safely
    assert resolve_fact(session, cur, "f.last_memo") is None  # latest transfer (seq 4) had no memo
    assert resolve_fact(session, cur, "f.tr_max_60m") == 10000

    # Distinct senders to X-1: seq 3 (A-1), seq 5 (A-2), cur (A-1) -> {A-1, A-2} = 2
    assert resolve_fact(session, cur, "f.senders_15m") == 2  # seq 5 + cur
    assert resolve_fact(session, cur, "f.payers_60m") == 2  # seq 3 + seq 5 (cur excluded)
    assert resolve_fact(session, cur, "f.cp_senders_30m") == 2  # seq 3 + seq 5 + cur -> 2 distinct

    # Feature whose key (card_id) is absent on TRANSFER must be missing (None), not 0!
    assert resolve_fact(session, cur, "f.card_cnt_5m") is None
    assert resolve_fact(session, cur, "f.small_card_10m") is None


@pytest.mark.anyio
async def test_bank_mechanics_holds_capacity_freeze_internal_and_verdicts() -> None:
    decisions_queue: list[RuleEvalResult] = []

    def mock_eval(session: SessionState, event: dict[str, Any], ruleset: Any) -> RuleEvalResult:
        return decisions_queue.pop(0)

    bank = BankProcessor(evaluator_fn=mock_eval)
    mgr = SessionManager(processor=bank.process_event)
    await mgr.handle_event(make_session_start("S-BANK", hold_capacity_per_hour=1))

    # 1. Held INTERNAL transfer A-1 -> A-2 (10,000) in hour 22 (uses up capacity=1)
    decisions_queue.append(
        RuleEvalResult("HOLD", ["MULE_ACTIVITY"], ["R-1"], False, {}, "hold")
    )
    r2 = await mgr.handle_event(
        make_transfer(
            "S-BANK", seq=2, ts="2026-12-10T22:10:00+06:00",
            account_id="A-1", amount=10000, rail="INTERNAL", cp_account_id="A-2",
        )
    )
    assert r2[1]["decision"] == "HOLD"
    assert r2[1]["balance_after"] == 90000
    assert mgr.sessions["S-BANK"].accounts["A-2"]["balance"] == 20000  # not credited yet

    # 2. Second HOLD in same hour 22 -> HOLD_CAPACITY_EXCEEDED, becomes APPROVE, keeps matched_rules
    decisions_queue.append(
        RuleEvalResult("HOLD", ["ACCOUNT_TAKEOVER"], ["R-2"], False, {}, "hold2")
    )
    r3 = await mgr.handle_event(
        make_transfer(
            "S-BANK", seq=3, ts="2026-12-10T22:20:00+06:00",
            account_id="A-1", amount=5000, rail="INTERNAL", cp_account_id="A-2",
        )
    )
    assert r3[1]["decision"] == "APPROVE"
    assert r3[1]["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert r3[1]["matched_rules"] == ["R-2"]
    assert r3[1]["balance_after"] == 85000
    assert mgr.sessions["S-BANK"].accounts["A-2"]["balance"] == 25000  # credited immediately!

    # 3. ANALYST_VERDICT LEGIT on seq=2 captures hold and credits A-2, does NOT restore hour 22 capacity
    r4 = await mgr.handle_event(
        {
            "session_id": "S-BANK",
            "seq": 4,
            "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:25:00+06:00",
            "received_at": "2026-12-10T22:25:00+06:00",
            "ref_seq": 2,
            "verdict": "LEGIT",
        }
    )
    assert r4[1]["decision"] == "ACK"
    assert mgr.sessions["S-BANK"].accounts["A-2"]["balance"] == 35000

    # 4. Next hour (23:00) has fresh hold capacity -> HOLD succeeds again
    decisions_queue.append(
        RuleEvalResult("HOLD", ["ACCOUNT_TAKEOVER"], ["R-1"], False, {}, "hold3")
    )
    r5 = await mgr.handle_event(
        make_transfer(
            "S-BANK", seq=5, ts="2026-12-10T23:05:00+06:00",
            account_id="A-1", amount=4000, cp_account_id="X-BAD",
        )
    )
    assert r5[1]["decision"] == "HOLD"
    assert r5[1]["balance_after"] == 81000

    # 5. ANALYST_VERDICT FRAUD on seq=5 releases 4000 back to A-1 AND marks X-BAD confirmed_fraud
    await mgr.handle_event(
        {
            "session_id": "S-BANK",
            "seq": 6,
            "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T23:10:00+06:00",
            "received_at": "2026-12-10T23:10:00+06:00",
            "ref_seq": 5,
            "verdict": "FRAUD",
        }
    )
    assert mgr.sessions["S-BANK"].accounts["A-1"]["balance"] == 85000
    assert "X-BAD" in mgr.sessions["S-BANK"].confirmed_fraud_payees

    # 6. Insufficient funds -> DECLINE INSUFFICIENT_FUNDS (before rules)
    r7 = await mgr.handle_event(
        make_transfer(
            "S-BANK", seq=7, ts="2026-12-10T23:15:00+06:00",
            account_id="A-1", amount=90000,
        )
    )
    assert r7[1]["decision"] == "DECLINE"
    assert r7[1]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert r7[1]["matched_rules"] == []

    # 7. Rule DECLINE with freeze=True -> freezes A-1 and sets actions
    decisions_queue.append(
        RuleEvalResult("DECLINE", ["ACCOUNT_TAKEOVER"], ["R-FREEZE"], True, {}, "freeze")
    )
    r8 = await mgr.handle_event(
        make_transfer(
            "S-BANK", seq=8, ts="2026-12-10T23:20:00+06:00",
            account_id="A-1", amount=1000,
        )
    )
    assert r8[1]["decision"] == "DECLINE"
    assert r8[1]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

    # 8. Money-out on frozen account -> DECLINE ACCOUNT_FROZEN (step 2)
    r9 = await mgr.handle_event(
        make_transfer(
            "S-BANK", seq=9, ts="2026-12-10T23:25:00+06:00",
            account_id="A-1", amount=500,
        )
    )
    assert r9[1]["decision"] == "DECLINE"
    assert r9[1]["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert r9[1]["balance_after"] == 85000

    # 9. Money-in (SALARY_CREDIT) still credits frozen account!
    r10 = await mgr.handle_event(
        {
            "session_id": "S-BANK",
            "seq": 10,
            "type": "SALARY_CREDIT",
            "ts": "2026-12-10T23:30:00+06:00",
            "received_at": "2026-12-10T23:30:00+06:00",
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 15000,
            "source": "ACME Corp",
        }
    )
    assert r10[1]["decision"] == "APPROVE"
    assert r10[1]["balance_after"] == 100000


@pytest.mark.anyio
async def test_compilation_failed_behavior_on_start_and_update() -> None:
    def failing_compiler(raw_rules: dict[str, Any]) -> Any:
        if raw_rules["version"] == "BAD":
            raise CompilationError("cannot parse")
        return {"version": raw_rules["version"], "default": raw_rules["default"], "rules": []}

    bank = BankProcessor(compiler_fn=failing_compiler)
    mgr = SessionManager(processor=bank.process_event)

    # Failed SESSION_START -> 422, still creates session with default & consumes seq 1
    r1 = await mgr.handle_event(make_session_start("S-COMP", version="BAD"))
    assert r1 == (422, {"error": "COMPILATION_FAILED"})
    # Duplicate of failed SESSION_START returns same 422
    r1_dup = await mgr.handle_event(make_session_start("S-COMP", version="BAD"))
    assert r1_dup == (422, {"error": "COMPILATION_FAILED"})

    # Subsequent event reaches default rule
    r2 = await mgr.handle_event(
        make_transfer("S-COMP", seq=2, ts="2026-12-10T22:10:00+06:00", amount=1000)
    )
    assert r2[0] == 200
    assert r2[1]["decision"] == "APPROVE"

    # Good RULES_UPDATE succeeds
    r3 = await mgr.handle_event(
        {
            "session_id": "S-COMP",
            "seq": 3,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:15:00+06:00",
            "received_at": "2026-12-10T22:15:00+06:00",
            "rules": {
                "version": "GOOD",
                "default": {"decision": "HOLD", "reason": "NONE"},
                "rules": [],
            },
        }
    )
    assert r3[0] == 200

    # Bad RULES_UPDATE returns 422 and keeps GOOD active
    r4 = await mgr.handle_event(
        {
            "session_id": "S-COMP",
            "seq": 4,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:20:00+06:00",
            "received_at": "2026-12-10T22:20:00+06:00",
            "rules": {
                "version": "BAD",
                "default": {"decision": "DECLINE", "reason": "NONE"},
                "rules": [],
            },
        }
    )
    assert r4 == (422, {"error": "COMPILATION_FAILED"})
    assert mgr.sessions["S-COMP"].active_ruleset["version"] == "GOOD"

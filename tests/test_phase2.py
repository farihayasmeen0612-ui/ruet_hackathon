import asyncio
from typing import Any

import httpx
import pytest

from app.main import app, session_manager
from app.session import SessionManager, SessionState


def make_session_start(
    session_id: str = "S-1",
    gap_timeout_ms: int = 100,
    accounts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if accounts is None:
        accounts = [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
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
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def make_customer(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 100,
        "last_active_days": 1,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def make_login(session_id: str, seq: int, success: bool = True) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "LOGIN",
        "ts": f"2026-12-10T22:0{seq}:00+06:00",
        "received_at": f"2026-12-10T22:0{seq}:01+06:00",
        "customer": make_customer(),
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": success,
    }


def make_transfer(
    session_id: str,
    seq: int,
    account_id: str = "A-1",
    amount: int = 1000,
    rail: str = "NPSB",
    cp_account_id: str = "X-1",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": f"2026-12-10T22:1{seq}:00+06:00",
        "received_at": f"2026-12-10T22:1{seq}:01+06:00",
        "customer": make_customer(),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_account_id,
            "bank": "Test Bank",
            "name": "Payee",
            "first_seen": None,
        },
    }


@pytest.fixture(autouse=True)
def reset_sessions() -> None:
    session_manager.sessions.clear()


@pytest.mark.anyio
async def test_validation_errors_and_no_seq_consumption() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # UNKNOWN_SESSION before SESSION_START
        r = await client.post("/decide", json=make_login("S-VAL", 2))
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_SESSION"}

        # Start session
        r = await client.post("/decide", json=make_session_start("S-VAL"))
        assert r.status_code == 200

        # UNKNOWN_TYPE
        bad_type = make_login("S-VAL", 2)
        bad_type["type"] = "WIRE_MAGIC"
        r = await client.post("/decide", json=bad_type)
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_TYPE"}

        # MISSING_FIELD (absent and null, plus required counterparty.first_seen key)
        missing_geo = make_login("S-VAL", 2)
        del missing_geo["geo"]
        r = await client.post("/decide", json=missing_geo)
        assert r.status_code == 400
        assert r.json() == {"error": "MISSING_FIELD"}

        null_geo = make_login("S-VAL", 2)
        null_geo["geo"] = None
        r = await client.post("/decide", json=null_geo)
        assert r.status_code == 400
        assert r.json() == {"error": "MISSING_FIELD"}

        missing_first_seen = make_transfer("S-VAL", 2)
        del missing_first_seen["counterparty"]["first_seen"]
        r = await client.post("/decide", json=missing_first_seen)
        assert r.status_code == 400
        assert r.json() == {"error": "MISSING_FIELD"}

        # INVALID_FIELD: bool amount, non-positive amount, unknown rail, bad ts
        bool_amt = make_transfer("S-VAL", 2)
        bool_amt["amount"] = True
        r = await client.post("/decide", json=bool_amt)
        assert r.status_code == 400
        assert r.json() == {"error": "INVALID_FIELD"}

        zero_amt = make_transfer("S-VAL", 2, amount=0)
        r = await client.post("/decide", json=zero_amt)
        assert r.status_code == 400
        assert r.json() == {"error": "INVALID_FIELD"}

        bad_rail = make_transfer("S-VAL", 2, rail="SWIFT")
        r = await client.post("/decide", json=bad_rail)
        assert r.status_code == 400
        assert r.json() == {"error": "INVALID_FIELD"}

        bad_ts = make_login("S-VAL", 2)
        bad_ts["ts"] = "2026-12-10 22:02:00"
        r = await client.post("/decide", json=bad_ts)
        assert r.status_code == 400
        assert r.json() == {"error": "INVALID_FIELD"}

        # UNKNOWN_ACCOUNT (source and INTERNAL counterparty)
        bad_acc = make_transfer("S-VAL", 2, account_id="A-999")
        r = await client.post("/decide", json=bad_acc)
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_ACCOUNT"}

        bad_internal_cp = make_transfer("S-VAL", 2, rail="INTERNAL", cp_account_id="X-1")
        r = await client.post("/decide", json=bad_internal_cp)
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # Valid seq=2 with extra unknown field succeeds (400s did not consume seq=2)
        valid_ev = make_login("S-VAL", 2)
        valid_ev["extra_ignored_field"] = {"foo": "bar"}
        r = await client.post("/decide", json=valid_ev)
        assert r.status_code == 200
        assert r.json()["decision"] == "ACK"


@pytest.mark.anyio
async def test_idempotency_and_payload_mismatch() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start_ev = make_session_start("S-IDEM")
        r1 = await client.post("/decide", json=start_ev)
        assert r1.status_code == 200

        # Duplicate SESSION_START with different key order returns exact same ACK
        r1_dup = await client.post("/decide", json=dict(reversed(list(start_ev.items()))))
        assert r1_dup.status_code == 200
        assert r1_dup.json() == r1.json()

        # Modified SESSION_START -> 409 PAYLOAD_MISMATCH
        start_mod = make_session_start("S-IDEM", gap_timeout_ms=999)
        r1_bad = await client.post("/decide", json=start_mod)
        assert r1_bad.status_code == 409
        assert r1_bad.json() == {"error": "PAYLOAD_MISMATCH"}

        ev2 = make_login("S-IDEM", 2, success=False)
        r2 = await client.post("/decide", json=ev2)
        assert r2.status_code == 200

        r2_dup = await client.post("/decide", json=ev2)
        assert r2_dup.status_code == 200
        assert r2_dup.json() == r2.json()

        ev2_mod = make_login("S-IDEM", 2, success=True)
        r2_bad = await client.post("/decide", json=ev2_mod)
        assert r2_bad.status_code == 409
        assert r2_bad.json() == {"error": "PAYLOAD_MISMATCH"}


@pytest.mark.anyio
async def test_out_of_order_execution_order() -> None:
    executed_order: list[int] = []

    def recording_processor(session: SessionState, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        executed_order.append(event["seq"])
        return 200, {
            "decision": "ACK",
            "reason_codes": [f"SEQ_{event['seq']}"],
            "matched_rules": [],
            "actions": [],
        }

    mgr = SessionManager(processor=recording_processor)
    await mgr.handle_event(make_session_start("S-OOO", gap_timeout_ms=500))

    # Fire seq=4, seq=3, seq=2 out of order concurrently
    task4 = asyncio.create_task(mgr.handle_event(make_login("S-OOO", 4)))
    await asyncio.sleep(0.01)
    task3 = asyncio.create_task(mgr.handle_event(make_login("S-OOO", 3)))
    await asyncio.sleep(0.01)
    # Also send duplicate of buffered seq=4 while waiting
    task4_dup = asyncio.create_task(mgr.handle_event(make_login("S-OOO", 4)))
    # And a mismatched payload for buffered seq=4
    res4_mismatch = await mgr.handle_event(make_login("S-OOO", 4, success=False))
    assert res4_mismatch == (409, {"error": "PAYLOAD_MISMATCH"})

    # Now send seq=2 to unblock the whole wave
    res2 = await mgr.handle_event(make_login("S-OOO", 2))
    res3, res4, res4_dup = await asyncio.gather(task3, task4, task4_dup)

    assert executed_order == [1, 2, 3, 4]
    assert res2[1]["reason_codes"] == ["SEQ_2"]
    assert res3[1]["reason_codes"] == ["SEQ_3"]
    assert res4[1]["reason_codes"] == ["SEQ_4"]
    assert res4_dup == res4


@pytest.mark.anyio
async def test_gap_timeout_and_stale_seq() -> None:
    executed_order: list[int] = []

    def recording_processor(session: SessionState, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        executed_order.append(event["seq"])
        return 200, {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }

    mgr = SessionManager(processor=recording_processor)
    await mgr.handle_event(make_session_start("S-GAP", gap_timeout_ms=60))

    # seq=2 is dropped; seq=3 arrives and must unblock after ~60ms
    res3 = await mgr.handle_event(make_login("S-GAP", 3))
    assert res3[0] == 200
    assert executed_order == [1, 3]

    # Late arrival of dropped seq=2 gets 409 STALE_SEQ
    res2_late = await mgr.handle_event(make_login("S-GAP", 2))
    assert res2_late == (409, {"error": "STALE_SEQ"})

    # Session continues normally at seq=4
    res4 = await mgr.handle_event(make_login("S-GAP", 4))
    assert res4[0] == 200
    assert executed_order == [1, 3, 4]


@pytest.mark.anyio
async def test_session_isolation() -> None:
    mgr = SessionManager()
    await mgr.handle_event(make_session_start("S-A", gap_timeout_ms=50))
    await mgr.handle_event(make_session_start("S-B", gap_timeout_ms=50))

    # S-A has seq=2; S-B skips seq=2 and times out seq=2
    res_b3 = await mgr.handle_event(make_login("S-B", 3))
    assert res_b3[0] == 200

    # S-A seq=2 still succeeds independently
    res_a2 = await mgr.handle_event(make_login("S-A", 2))
    assert res_a2[0] == 200

    # S-B seq=2 is stale
    res_b2 = await mgr.handle_event(make_login("S-B", 2))
    assert res_b2 == (409, {"error": "STALE_SEQ"})

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.compiler import CompilationError, compile_rule, compile_ruleset
from app.engine import eval_leaf
from app.main import app, session_manager

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"


@pytest.fixture(autouse=True)
def reset_sessions() -> None:
    session_manager.sessions.clear()


def test_compile_night_0_rulesets_exact_ast() -> None:
    data = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    r1 = data["deliveries"][0]["event"]["config"]["rules"]
    r2 = data["deliveries"][4]["event"]["rules"]

    c1 = compile_ruleset(r1)
    assert len(c1.rules) == 1
    assert c1.rules[0].id == "R-ATO-02"
    assert c1.rules[0].decision == "DECLINE"
    assert c1.rules[0].reason == "ACCOUNT_TAKEOVER"
    assert c1.rules[0].freeze is True
    assert c1.rules[0].stop is True
    assert c1.rules[0].when == {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"fact": "counterparty.is_new", "op": "eq", "value": True},
            {
                "any": [
                    {"fact": "event.amount", "op": "gte", "value": 50000},
                    {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                ]
            },
        ]
    }

    c2 = compile_ruleset(r2)
    assert len(c2.rules) == 2
    assert c2.rules[0].when == c1.rules[0].when
    assert c2.rules[1].id == "R-ATO-03"
    assert c2.rules[1].decision == "HOLD"
    assert c2.rules[1].reason == "ACCOUNT_TAKEOVER"
    assert c2.rules[1].freeze is False
    assert c2.rules[1].stop is False
    assert c2.rules[1].when == {
        "all": [
            {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
        ]
    }


@pytest.mark.anyio
async def test_replay_night_0_end_to_end() -> None:
    data = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    deliveries = data["deliveries"]

    # Reorder wave ooo block [4, 3] just as waves specifies (deliveries are already in send order!)
    # Notice deliveries[2] is seq=3 and deliveries[3] is seq=4; let's test BOTH file order
    # AND actual out-of-order concurrent delivery (4 before 3).
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # seq 1 (SESSION_START)
        r1 = await client.post("/decide", json=deliveries[0]["event"])
        assert r1.status_code == deliveries[0]["status"]
        assert r1.json() == deliveries[0]["body"]

        # seq 2 (LOGIN)
        r2 = await client.post("/decide", json=deliveries[1]["event"])
        assert r2.status_code == deliveries[1]["status"]
        assert r2.json() == deliveries[1]["body"]

        # Send seq 4 BEFORE seq 3 concurrently!
        t4 = asyncio.create_task(client.post("/decide", json=deliveries[3]["event"]))
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(client.post("/decide", json=deliveries[2]["event"]))
        r3, r4 = await asyncio.gather(t3, t4)
        assert r3.status_code == deliveries[2]["status"]
        assert r3.json() == deliveries[2]["body"]
        assert r4.status_code == deliveries[3]["status"]
        assert r4.json() == deliveries[3]["body"]

        # seq 5 (RULES_UPDATE), seq 6 (TRANSFER), seq 7 (SESSION_END)
        for d in deliveries[4:]:
            resp = await client.post("/decide", json=d["event"])
            assert resp.status_code == d["status"]
            got = resp.json()
            exp = d["body"]
            assert got["decision"] == exp["decision"]
            assert got["reason_codes"] == exp["reason_codes"]
            assert got["matched_rules"] == exp["matched_rules"]
            assert got["actions"] == exp["actions"]
            if "balance_after" in exp:
                assert got["balance_after"] == exp["balance_after"]
            if "facts" in exp:
                assert got["facts"] == exp["facts"]
            if "explanation" in exp:
                assert isinstance(got["explanation"], str) and len(got["explanation"]) > 0


def test_operators_strict_types_unicode_and_missing() -> None:
    # Strict types: bool vs int
    assert eval_leaf(True, "eq", 1) is False
    assert eval_leaf(True, "neq", 1) is False
    assert eval_leaf(True, "gt", 0) is False
    assert eval_leaf(True, "in", [1, "true"]) is False
    assert eval_leaf(True, "not_in", [1, "true"]) is True

    # Missing / null
    for op in ("eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any"):
        assert eval_leaf(None, op, 1 if op in {"eq", "neq", "gt", "gte", "lt", "lte"} else []) is False
    assert eval_leaf(None, "is_missing", None) is True
    assert eval_leaf("", "is_missing", None) is False

    # contains_any: NFC normalization + case-insensitive + empty string
    decomposed = "Cafe\u0301"  # NFD
    composed = "CAF\u00c9"     # NFC uppercase
    assert eval_leaf(decomposed, "contains_any", [composed]) is True
    assert eval_leaf("hello", "contains_any", []) is False
    assert eval_leaf("hello", "contains_any", [""]) is True
    assert eval_leaf(12345, "contains_any", ["123"]) is False


def test_compiler_all_constructs_and_edge_cases() -> None:
    # 1. Strict type mismatches & unknown fact/window
    r_type = compile_rule(
        {
            "id": "R-1",
            "priority": 10,
            "enabled": True,
            "text": (
                "If both whether the payee is new equals the number 1 "
                "and the amount is equal to the string \"7000\", "
                "then approve it with no fraud reason, and keep checking the rest."
            ),
        }
    )
    assert r_type.when == {
        "all": [
            {"fact": "counterparty.is_new", "op": "eq", "value": 1},
            {"fact": "event.amount", "op": "eq", "value": "7000"},
        ]
    }
    assert r_type.reason == "NONE"
    assert r_type.stop is False

    # 2. Not + empty lists + contains_any + is_missing + not_in
    r_complex = compile_rule(
        {
            "id": "R-2",
            "priority": 20,
            "enabled": True,
            "text": (
                "Hold it for the analysts as a social engineering scam when all of these: "
                "it is not the case that the memo is missing or null, "
                "the memo contains any of these, ignoring case: \"bKash\", \"help\", \"urgent\", "
                "the merchant's country is none of these: \"BD\", "
                "and the customer's risk score is more than 80. "
                "Once that matches, don't check any further rules."
            ),
        }
    )
    assert r_complex.decision == "HOLD"
    assert r_complex.reason == "SOCIAL_ENGINEERING_SCAM"
    assert r_complex.stop is True
    children = r_complex.when["all"]
    assert children[0] == {"not": {"fact": "event.memo", "op": "is_missing", "value": None}}
    assert children[1] == {"fact": "event.memo", "op": "contains_any", "value": ["bKash", "help", "urgent"]}
    assert children[2] == {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]}
    assert children[3]["fact"].startswith("unknown.")
    assert children[3]["op"] == "gt"
    assert children[3]["value"] == 80

    # 3. Empty lists and empty conditions
    r_empty = compile_rule(
        {
            "id": "R-3",
            "priority": 30,
            "enabled": True,
            "text": (
                "If both all of an empty list of conditions are met, which is always true "
                "and the transfer rail is one of an empty list of values, which is never true, "
                "then decline it as card testing, and don't check any further rules."
            ),
        }
    )
    assert r_empty.when == {
        "all": [
            {"all": []},
            {"fact": "event.rail", "op": "in", "value": []},
        ]
    }

    # 4. Unsupported window size -> unknown.* (never mapped to wrong window)
    r_bad_win = compile_rule(
        {
            "id": "R-4",
            "priority": 40,
            "enabled": True,
            "text": (
                "If the customer has failed to log in 2 or more times in the 90 minutes before this event, "
                "then hold it for the analysts as an account takeover, and keep checking the rest."
            ),
        }
    )
    assert r_bad_win.when["fact"].startswith("unknown.")

    # 5. Unparseable rule -> CompilationError
    with pytest.raises(CompilationError):
        compile_rule(
            {
                "id": "R-BAD",
                "priority": 1,
                "enabled": True,
                "text": "Do something completely invalid without outcome or stop.",
            }
        )


@pytest.mark.anyio
async def test_engine_priority_tiebreak_disabled_and_multi_match() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start = {
            "session_id": "S-ENG",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 1500,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                "rules": {
                    "version": "R-1",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-B",
                            "priority": 10,
                            "enabled": True,
                            "text": "If the amount is 1000 Taka or more, then decline it as card testing, and keep checking the rest.",
                        },
                        {
                            "id": "R-A",
                            "priority": 10,
                            "enabled": True,
                            "text": "If the available balance is 10000 Taka or more, then hold it for the analysts as mule activity, and keep checking the rest.",
                        },
                        {
                            "id": "R-DIS",
                            "priority": 1,
                            "enabled": False,
                            "text": "If the Dhaka hour is 22, then decline it as a dormant reactivation, and don't check any further rules.",
                        },
                    ],
                },
            },
        }
        assert (await client.post("/decide", json=start)).status_code == 200

        txn = {
            "session_id": "S-ENG",
            "seq": 2,
            "type": "CARD_TXN",
            "ts": "2026-12-10T22:15:00+06:00",
            "received_at": "2026-12-10T22:15:00+06:00",
            "customer": {
                "id": "C-1",
                "segment": "GENERAL",
                "age_band": "26-35",
                "account_age_days": 100,
                "last_active_days": 1,
                "avg_monthly_out": 10000,
                "home_geo": "Dhaka",
            },
            "account_id": "A-1",
            "amount": 2000,
            "card_id": "CARD-1",
            "merchant": {"id": "M-1", "category": "ELECTRONICS", "country": "BD"},
            "entry_mode": "ONLINE",
        }
        resp = await client.post("/decide", json=txn)
        assert resp.status_code == 200
        body = resp.json()
        # R-A and R-B share priority 10 -> R-A runs before R-B; DECLINE overrides HOLD;
        # disabled rule R-DIS is skipped and txn.hour is NOT in facts; event.amount is NOT in facts!
        assert body["matched_rules"] == ["R-A", "R-B"]
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["MULE_ACTIVITY", "CARD_TESTING"]
        assert body["facts"] == {"account.balance": 50000}
        assert body["balance_after"] == 50000

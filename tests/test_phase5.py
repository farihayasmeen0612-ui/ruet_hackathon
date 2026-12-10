import asyncio
import time
from typing import Any

import httpx
import pytest

from app.compiler import compile_rule
from app.features import STATIC_FEATURES
from app.main import app, session_manager


@pytest.fixture(autouse=True)
def reset_sessions() -> None:
    session_manager.sessions.clear()


def _wrap_rule(cond_text: str) -> dict[str, Any]:
    return compile_rule(
        {
            "id": "R-TEST",
            "priority": 10,
            "enabled": True,
            "text": f"If {cond_text}, then hold it for the analysts as an account takeover, and keep checking the rest.",
        }
    ).when


@pytest.mark.parametrize(
    ("cond_text", "expected_fact"),
    [
        # Built-in facts (all 8)
        ("the available balance is less than 1000 Taka", "account.balance"),
        ("the Dhaka hour is 2", "txn.hour"),
        ("the event happened in the customer's home city", "txn.geo_is_home"),
        ("the amount as a percentage of monthly outgoing is 200 or more", "txn.amount_pct_of_monthly_avg"),
        ("the payee is new", "counterparty.is_new"),
        ("how many days ago the customer first paid this payee is 5 or less", "counterparty.first_seen_days"),
        ("the payee is confirmed fraud", "counterparty.confirmed_fraud"),
        ("the minutes since the customer added this payee as a beneficiary is 30 or less", "counterparty.mins_since_beneficiary_add"),
        # Every f.* feature in Rule Language §2
        ("the number of different agents among earlier MFS cash-outs of the same account in the 90 minutes before this event (this event also counts) is 2 or more", "f.agents_90m"),
        ("the number of earlier bill payments of the same account in the 20 minutes before this event is 3 or more", "f.bills_20m"),
        ("the number of earlier card payments of the same card in the 30 minutes before this event is 4 or more", "f.card_30m"),
        ("the number of earlier card payments of the same card in the 5 minutes before this event is 2 or more", "f.card_cnt_5m"),
        ("the number of earlier card payments of the same card in the 10 minutes before this event is 3 or more", "f.card_count_10m"),
        ("the largest amount among earlier card payments of the same card in the 120 minutes before this event (also counts current) is 10000 or more", "f.card_max_120m"),
        ("the largest amount among earlier card payments of the same card in the 30 minutes before this event is 5000 or more", "f.card_max_30m"),
        ("the number of earlier card payments of the same card in the 15 minutes before this event is 3 or more", "f.card_txn_15m"),
        ("the number of earlier MFS cash-outs of the same customer in the 60 minutes before this event is 3 or more", "f.cash_count_60m"),
        ("the largest amount among earlier MFS cash-outs of the same account in the 45 minutes before this event is 15000 or more", "f.cash_max_45m"),
        ("the number of earlier MFS cash-outs of the same account in the 10 minutes before this event is 2 or more", "f.cashouts_10m"),
        ("the number of different sending accounts among earlier transfers to the same payee in the 30 minutes before this event (including this one) is 3 or more", "f.cp_senders_30m"),
        ("the sum of amount over earlier transfers or logins of the same customer in the 60 minutes before this event is 50000 or more", "f.cust_amt_60m"),
        ("the number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000 in the 60 minutes before this event is 2 or more", "f.dev_big_60m"),
        ("the number of earlier logins of the same device whose success is false in the 30 minutes before this event is 3 or more", "f.dev_fail_30m"),
        ("the number of different customers among earlier logins or transfers of the same device in the 60 minutes before this event is 2 or more", "f.dev_people_60m"),
        ("the number of different devices among earlier logins of the same customer in the 60 minutes before this event is 2 or more", "f.devices_60m"),
        ("the number of earlier failed logins of the same customer in the 25 minutes before this event is 2 or more", "f.failed_25m"),
        ("the number of earlier failed logins of the same customer in the 20 minutes before this event is 2 or more", "f.failed_logins_20m"),
        ("the number of earlier failed logins of the same customer in the 30 minutes before this event is 2 or more", "f.failed_logins_30m"),
        ("the number of earlier failed logins of the same customer in the 45 minutes before this event is 2 or more", "f.failed_logins_45m"),
        ("the number of earlier failed logins of the same customer in the 60 minutes before this event is 2 or more", "f.failed_logins_60m"),
        ("the memo of the latest earlier transfer of the same account contains any of these, ignoring case: \"loan\"", "f.last_memo"),
        ("the memo of the latest earlier transfer or MFS cash-out of the same account contains any of these, ignoring case: \"cash\"", "f.last_out_memo"),
        ("the reset method of the latest earlier password reset of the same customer is \"CALL_CENTER\"", "f.last_reset_method"),
        ("the minutes since the latest earlier device change of the same customer is 60 or less", "f.mins_since_device_change"),
        ("the minutes since the latest earlier failed login of the same customer is 15 or less", "f.mins_since_fail"),
        ("the minutes since the latest earlier successful login of the same customer is 5 or less", "f.mins_since_login"),
        ("the minutes since the latest earlier outgoing payment (transfer, MFS cash-out, card payment or bill payment) of the same account is 10 or less", "f.mins_since_out"),
        ("the minutes since the latest earlier password reset of the same customer is 30 or less", "f.mins_since_reset"),
        ("the minutes since the latest earlier SIM swap of the same customer is 60 or less", "f.mins_since_sim_swap"),
        ("the new device of the latest earlier device change of the same customer is \"D-99\"", "f.new_device"),
        ("the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 5 or more", "f.out_cnt_60m"),
        ("the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 10 minutes before this event is 2 or more", "f.out_count_10m"),
        ("the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 15 minutes before this event is 2 or more", "f.out_count_15m"),
        ("the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 20 minutes before this event is 2 or more", "f.out_count_20m"),
        ("the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 25 minutes before this event is 2 or more", "f.out_count_25m"),
        ("the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 2 or more", "f.out_count_30m"),
        ("the sum of amount over earlier transfers of the same account to a payee they have never been paid before in the 90 minutes before this event is 30000 or more", "f.out_new_sum_90m"),
        ("the sum of amount over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event (including this one) is 40000 or more", "f.out_sum_30m_inc"),
        ("the sum of amount over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 15 minutes before this event is 20000 or more", "f.out_sum_15m"),
        ("the sum of amount over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 25000 or more", "f.out_sum_30m"),
        ("the sum of amount over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 50000 or more", "f.out_sum_60m"),
        ("the sum of amount over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 90 minutes before this event is 80000 or more", "f.out_sum_90m"),
        ("the number of different sending accounts among earlier transfers to the same payee in the 60 minutes before this event (does not count current) is 3 or more", "f.payers_60m"),
        ("the number of different sending accounts among earlier transfers to the same payee in the 15 minutes before this event (also counts current) is 2 or more", "f.senders_15m"),
        ("the number of different sending accounts among earlier transfers to the same payee in the 60 minutes before this event (also counts current) is 3 or more", "f.senders_to_cp_60m"),
        ("the number of earlier card payments of the same card whose amount is at most 100 in the 10 minutes before this event is 3 or more", "f.small_card_10m"),
        ("the largest amount among earlier transfers of the same account in the 60 minutes before this event is 20000 or more", "f.tr_max_60m"),
    ],
)
def test_all_builtin_facts_and_features_compile_exact_keyword(
    cond_text: str, expected_fact: str
) -> None:
    ast = _wrap_rule(cond_text)
    assert ast["fact"] == expected_fact


def test_every_static_feature_covered_in_compiler_test() -> None:
    # Sanity check that our parametrized test covers all 48 static f.* keywords
    covered = {
        "f.agents_90m", "f.bills_20m", "f.card_30m", "f.card_cnt_5m",
        "f.card_count_10m", "f.card_max_120m", "f.card_max_30m", "f.card_txn_15m",
        "f.cash_count_60m", "f.cash_max_45m", "f.cashouts_10m", "f.cp_senders_30m",
        "f.cust_amt_60m", "f.dev_big_60m", "f.dev_fail_30m", "f.dev_people_60m",
        "f.devices_60m", "f.failed_25m", "f.failed_logins_20m", "f.failed_logins_30m",
        "f.failed_logins_45m", "f.failed_logins_60m", "f.last_memo", "f.last_out_memo",
        "f.last_reset_method", "f.mins_since_device_change", "f.mins_since_fail",
        "f.mins_since_login", "f.mins_since_out", "f.mins_since_reset",
        "f.mins_since_sim_swap", "f.new_device", "f.out_cnt_60m",
        "f.out_count_10m", "f.out_count_15m", "f.out_count_20m", "f.out_count_25m",
        "f.out_count_30m", "f.out_new_sum_90m", "f.out_sum_30m_inc",
        "f.out_sum_15m", "f.out_sum_30m", "f.out_sum_60m", "f.out_sum_90m",
        "f.payers_60m", "f.senders_15m", "f.senders_to_cp_60m",
        "f.small_card_10m", "f.tr_max_60m",
    }
    assert covered == STATIC_FEATURES


def test_deep_5_level_nested_rule() -> None:
    rule = compile_rule(
        {
            "id": "R-DEEP",
            "priority": 1,
            "enabled": True,
            "text": (
                "If all of these: "
                "it is not the case that either the transfer rail is \"NPSB\" or the customer's segment is elderly, "
                "and both the customer is aged 60 or more and any one of these: "
                "the amount is more than 10000 Taka, "
                "the merchant's country is none of these: \"BD\", "
                "or the available balance is less than 5000 Taka, "
                "then decline it as a dormant reactivation, freeze the account, and don't check any further rules."
            ),
        }
    )
    assert rule.decision == "DECLINE"
    assert rule.reason == "DORMANT_REACTIVATION"
    assert rule.freeze is True
    assert rule.stop is True
    assert "all" in rule.when
    assert rule.when["all"][0] == {
        "not": {
            "any": [
                {"fact": "event.rail", "op": "eq", "value": "NPSB"},
                {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
            ]
        }
    }


@pytest.mark.anyio
async def test_rush_hour_30_concurrent_withdrawals_no_double_spend() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Account starts with 10,000 Taka; 30 concurrent 1,000-Taka withdrawals arrive
        start = {
            "session_id": "S-RUSH",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 1500,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                "rules": {
                    "version": "R-1",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [],
                },
            },
        }
        assert (await client.post("/decide", json=start)).status_code == 200

        async def send_withdrawal(seq: int) -> httpx.Response:
            ev = {
                "session_id": "S-RUSH",
                "seq": seq,
                "type": "BILL_PAY",
                "ts": f"2026-12-10T22:00:{seq:02d}+06:00",
                "received_at": f"2026-12-10T22:00:{seq:02d}+06:00",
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
                "amount": 1000,
                "biller_category": "ELECTRICITY",
            }
            return await client.post("/decide", json=ev)

        t0 = time.monotonic()
        # Shuffle arrival order intentionally: reverse chunks
        seqs = list(range(31, 1, -1))
        responses = await asyncio.gather(*(send_withdrawal(s) for s in seqs))
        elapsed = time.monotonic() - t0

        assert elapsed < 2.0
        by_seq = {s: r.json() for s, r in zip(seqs, responses)}
        for s in range(2, 12):
            assert by_seq[s]["decision"] == "APPROVE"
            assert by_seq[s]["balance_after"] == 10000 - (s - 1) * 1000
        for s in range(12, 32):
            assert by_seq[s]["decision"] == "DECLINE"
            assert by_seq[s]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
            assert by_seq[s]["balance_after"] == 0


@pytest.mark.anyio
async def test_duplicate_after_rules_update_preserves_first_answer() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start = {
            "session_id": "S-DUP",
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
                    "rules": [],
                },
            },
        }
        assert (await client.post("/decide", json=start)).status_code == 200

        bill = {
            "session_id": "S-DUP",
            "seq": 2,
            "type": "BILL_PAY",
            "ts": "2026-12-10T22:05:00+06:00",
            "received_at": "2026-12-10T22:05:00+06:00",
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
            "amount": 1000,
            "biller_category": "ELECTRICITY",
        }
        r2 = await client.post("/decide", json=bill)
        assert r2.json()["decision"] == "APPROVE"
        assert r2.json()["balance_after"] == 49000

        # Update rules to decline all bill payments
        upd = {
            "session_id": "S-DUP",
            "seq": 3,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:10:00+06:00",
            "received_at": "2026-12-10T22:10:00+06:00",
            "rules": {
                "version": "R-2",
                "default": {"decision": "DECLINE", "reason": "CARD_TESTING"},
                "rules": [
                    {
                        "id": "R-BILL",
                        "priority": 1,
                        "enabled": True,
                        "text": "If the amount is 1 or more, then decline it as card testing, and don't check any further rules.",
                    }
                ],
            },
        }
        assert (await client.post("/decide", json=upd)).status_code == 200

        # Duplicate of seq=2 must still return the EXACT first response (APPROVE, balance_after=49000)
        r2_dup = await client.post("/decide", json=bill)
        assert r2_dup.status_code == 200
        assert r2_dup.json() == r2.json()

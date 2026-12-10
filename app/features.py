"""Built-in facts and sliding-window/history feature computation (Phase 3)."""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from app.validation import MONEY_OUT_TYPES

if TYPE_CHECKING:
    from app.session import SessionState

DHAKA_TZ = ZoneInfo("Asia/Dhaka")

BUILTIN_FACTS = frozenset(
    {
        "account.balance",
        "txn.hour",
        "txn.geo_is_home",
        "txn.amount_pct_of_monthly_avg",
        "counterparty.is_new",
        "counterparty.first_seen_days",
        "counterparty.confirmed_fraud",
        "counterparty.mins_since_beneficiary_add",
    }
)

STATIC_FEATURES = frozenset(
    {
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
)

GRADED_FACT_NAMES = BUILTIN_FACTS | STATIC_FEATURES

_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})


def parse_ts(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str)


def ts_epoch(event: dict[str, Any]) -> int:
    cached = event.get("_ts_epoch")
    if isinstance(cached, int):
        return cached
    val = int(parse_ts(event["ts"]).timestamp())
    event["_ts_epoch"] = val
    return val


def dhaka_hour_key(ts_str: str) -> str:
    return parse_ts(ts_str).astimezone(DHAKA_TZ).strftime("%Y-%m-%dT%H")


def get_nested(obj: dict[str, Any], parts: list[str]) -> Any:
    cur: Any = obj
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def _key_account(event: dict[str, Any]) -> Any:
    return event.get("account_id")


def _key_customer(event: dict[str, Any]) -> Any:
    cust = event.get("customer")
    return cust.get("id") if isinstance(cust, dict) else None


def _key_card(event: dict[str, Any]) -> Any:
    return event.get("card_id")


def _key_device(event: dict[str, Any]) -> Any:
    return event.get("device_id")


def _key_counterparty_account(event: dict[str, Any]) -> Any:
    cp = event.get("counterparty")
    return cp.get("account_id") if isinstance(cp, dict) else None


def _typed_val(val: Any) -> tuple[type, Any]:
    return (type(val), val)


def _same_key(a: Any, b: Any) -> bool:
    return a is not None and b is not None and type(a) is type(b) and a == b


def compute_builtin_fact(
    session: SessionState, event: dict[str, Any], name: str
) -> Any:
    ev_type = event.get("type")

    if name == "account.balance":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        acc_id = event.get("account_id")
        if acc_id not in session.accounts:
            return None
        return session.accounts[acc_id]["balance"]

    if name == "txn.hour":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        return parse_ts(event["ts"]).astimezone(DHAKA_TZ).hour

    if name == "txn.geo_is_home":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        geo = event.get("geo")
        home_geo = get_nested(event, ["customer", "home_geo"])
        if geo is None or home_geo is None:
            return None
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        amount = event.get("amount")
        avg_out = get_nested(event, ["customer", "avg_monthly_out"])
        if amount is None or avg_out is None:
            return None
        return (amount * 100) // max(1, avg_out)

    if name == "counterparty.is_new":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict):
            return None
        return cp.get("first_seen") is None

    if name == "counterparty.first_seen_days":
        if ev_type != "TRANSFER":
            return None
        first_seen = get_nested(event, ["counterparty", "first_seen"])
        if first_seen is None:
            return None
        event_date = parse_ts(event["ts"]).astimezone(DHAKA_TZ).date()
        fs_date = date.fromisoformat(first_seen)
        return (event_date - fs_date).days

    if name == "counterparty.confirmed_fraud":
        if ev_type != "TRANSFER":
            return None
        cp_acc = _key_counterparty_account(event)
        if cp_acc is None:
            return None
        return cp_acc in session.confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        if ev_type != "TRANSFER":
            return None
        cust_id = _key_customer(event)
        cp_acc = _key_counterparty_account(event)
        if cust_id is None or cp_acc is None:
            return None
        cur_t = ts_epoch(event)
        for past in reversed(session.history):
            if past.get("type") != "BENEFICIARY_ADD":
                continue
            if not _same_key(_key_customer(past), cust_id):
                continue
            ben_acc = get_nested(past, ["beneficiary", "account_id"])
            if _same_key(ben_acc, cp_acc):
                return (cur_t - ts_epoch(past)) // 60
        return None

    return None


def _window_events(
    session: SessionState,
    event: dict[str, Any],
    window_mins: int,
    event_types: frozenset[str],
    key_fn: Any,
    include_current: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    cur_key = key_fn(event)
    if cur_key is None:
        return False, []

    cur_t = ts_epoch(event)
    min_t = cur_t - window_mins * 60
    matched: list[dict[str, Any]] = []

    for past in reversed(session.history):
        pt = ts_epoch(past)
        if pt < min_t:
            break
        if pt <= cur_t and past.get("type") in event_types:
            if _same_key(key_fn(past), cur_key):
                matched.append(past)

    if include_current and event.get("type") in event_types:
        matched.append(event)

    return True, matched


def _latest_event(
    session: SessionState,
    event: dict[str, Any],
    event_types: frozenset[str],
    key_fn: Any,
    predicate: Any = None,
) -> tuple[bool, dict[str, Any] | None]:
    cur_key = key_fn(event)
    if cur_key is None:
        return False, None

    for past in reversed(session.history):
        if past.get("type") not in event_types:
            continue
        if not _same_key(key_fn(past), cur_key):
            continue
        if predicate is not None and not predicate(past):
            continue
        return True, past
    return True, None


def compute_feature(session: SessionState, event: dict[str, Any], name: str) -> Any:
    # Distinct count features
    if name == "f.agents_90m":
        ok, evs = _window_events(
            session, event, 90, frozenset({"MFS_CASHOUT"}), _key_account, include_current=True
        )
        if not ok:
            return None
        return len({_typed_val(e["agent_id"]) for e in evs if e.get("agent_id") is not None})

    if name == "f.cp_senders_30m":
        ok, evs = _window_events(
            session, event, 30, frozenset({"TRANSFER"}), _key_counterparty_account, include_current=True
        )
        if not ok:
            return None
        return len({_typed_val(e["account_id"]) for e in evs if e.get("account_id") is not None})

    if name == "f.dev_people_60m":
        ok, evs = _window_events(
            session, event, 60, frozenset({"LOGIN", "TRANSFER"}), _key_device
        )
        if not ok:
            return None
        return len(
            {_typed_val(_key_customer(e)) for e in evs if _key_customer(e) is not None}
        )

    if name == "f.devices_60m":
        ok, evs = _window_events(
            session, event, 60, frozenset({"LOGIN"}), _key_customer
        )
        if not ok:
            return None
        return len({_typed_val(e["device_id"]) for e in evs if e.get("device_id") is not None})

    if name == "f.payers_60m":
        ok, evs = _window_events(
            session, event, 60, frozenset({"TRANSFER"}), _key_counterparty_account
        )
        if not ok:
            return None
        return len({_typed_val(e["account_id"]) for e in evs if e.get("account_id") is not None})

    if name == "f.senders_15m":
        ok, evs = _window_events(
            session, event, 15, frozenset({"TRANSFER"}), _key_counterparty_account, include_current=True
        )
        if not ok:
            return None
        return len({_typed_val(e["account_id"]) for e in evs if e.get("account_id") is not None})

    if name == "f.senders_to_cp_60m":
        ok, evs = _window_events(
            session, event, 60, frozenset({"TRANSFER"}), _key_counterparty_account, include_current=True
        )
        if not ok:
            return None
        return len({_typed_val(e["account_id"]) for e in evs if e.get("account_id") is not None})

    # Bill & Card count/max features
    if name == "f.bills_20m":
        ok, evs = _window_events(session, event, 20, frozenset({"BILL_PAY"}), _key_account)
        return len(evs) if ok else None

    if name in {"f.card_cnt_5m", "f.card_count_10m", "f.card_txn_15m", "f.card_30m"}:
        win = {"f.card_cnt_5m": 5, "f.card_count_10m": 10, "f.card_txn_15m": 15, "f.card_30m": 30}[name]
        ok, evs = _window_events(session, event, win, frozenset({"CARD_TXN"}), _key_card)
        return len(evs) if ok else None

    if name == "f.small_card_10m":
        ok, evs = _window_events(session, event, 10, frozenset({"CARD_TXN"}), _key_card)
        if not ok:
            return None
        return sum(
            1
            for e in evs
            if isinstance(e.get("amount"), int)
            and not isinstance(e.get("amount"), bool)
            and e["amount"] <= 100
        )

    if name == "f.card_max_120m":
        ok, evs = _window_events(
            session, event, 120, frozenset({"CARD_TXN"}), _key_card, include_current=True
        )
        if not ok:
            return None
        amounts = [e["amount"] for e in evs if isinstance(e.get("amount"), int) and not isinstance(e.get("amount"), bool)]
        return max(amounts) if amounts else None

    if name == "f.card_max_30m":
        ok, evs = _window_events(session, event, 30, frozenset({"CARD_TXN"}), _key_card)
        if not ok:
            return None
        amounts = [e["amount"] for e in evs if isinstance(e.get("amount"), int) and not isinstance(e.get("amount"), bool)]
        return max(amounts) if amounts else None

    # Cashout features
    if name == "f.cash_count_60m":
        ok, evs = _window_events(session, event, 60, frozenset({"MFS_CASHOUT"}), _key_customer)
        return len(evs) if ok else None

    if name == "f.cashouts_10m":
        ok, evs = _window_events(session, event, 10, frozenset({"MFS_CASHOUT"}), _key_account)
        return len(evs) if ok else None

    if name == "f.cash_max_45m":
        ok, evs = _window_events(session, event, 45, frozenset({"MFS_CASHOUT"}), _key_account)
        if not ok:
            return None
        amounts = [e["amount"] for e in evs if isinstance(e.get("amount"), int) and not isinstance(e.get("amount"), bool)]
        return max(amounts) if amounts else None

    # Customer / Device / Login features
    if name == "f.cust_amt_60m":
        ok, evs = _window_events(
            session, event, 60, frozenset({"TRANSFER", "LOGIN"}), _key_customer
        )
        if not ok:
            return None
        return sum(
            e["amount"]
            for e in evs
            if isinstance(e.get("amount"), int) and not isinstance(e.get("amount"), bool)
        )

    if name == "f.dev_big_60m":
        ok, evs = _window_events(
            session, event, 60, frozenset({"TRANSFER", "MFS_CASHOUT"}), _key_device
        )
        if not ok:
            return None
        return sum(
            1
            for e in evs
            if isinstance(e.get("amount"), int)
            and not isinstance(e.get("amount"), bool)
            and e["amount"] >= 10000
        )

    if name == "f.dev_fail_30m":
        ok, evs = _window_events(session, event, 30, frozenset({"LOGIN"}), _key_device)
        if not ok:
            return None
        return sum(1 for e in evs if e.get("success") is False)

    if name in {
        "f.failed_25m",
        "f.failed_logins_20m",
        "f.failed_logins_30m",
        "f.failed_logins_45m",
        "f.failed_logins_60m",
    }:
        win = {
            "f.failed_25m": 25,
            "f.failed_logins_20m": 20,
            "f.failed_logins_30m": 30,
            "f.failed_logins_45m": 45,
            "f.failed_logins_60m": 60,
        }[name]
        ok, evs = _window_events(session, event, win, frozenset({"LOGIN"}), _key_customer)
        if not ok:
            return None
        return sum(1 for e in evs if e.get("success") is False)

    # Latest string value features
    if name == "f.last_memo":
        ok, past = _latest_event(session, event, frozenset({"TRANSFER"}), _key_account)
        return past.get("memo") if ok and past is not None else None

    if name == "f.last_out_memo":
        ok, past = _latest_event(
            session, event, frozenset({"TRANSFER", "MFS_CASHOUT"}), _key_account
        )
        return past.get("memo") if ok and past is not None else None

    if name == "f.last_reset_method":
        ok, past = _latest_event(session, event, frozenset({"PASSWORD_RESET"}), _key_customer)
        return past.get("method") if ok and past is not None else None

    if name == "f.new_device":
        ok, past = _latest_event(session, event, frozenset({"DEVICE_CHANGE"}), _key_customer)
        return past.get("new_device_id") if ok and past is not None else None

    # Minutes-since features
    if name == "f.mins_since_device_change":
        ok, past = _latest_event(session, event, frozenset({"DEVICE_CHANGE"}), _key_customer)
        return (ts_epoch(event) - ts_epoch(past)) // 60 if ok and past is not None else None

    if name == "f.mins_since_fail":
        ok, past = _latest_event(
            session,
            event,
            frozenset({"LOGIN"}),
            _key_customer,
            predicate=lambda e: e.get("success") is False,
        )
        return (ts_epoch(event) - ts_epoch(past)) // 60 if ok and past is not None else None

    if name == "f.mins_since_login":
        ok, past = _latest_event(
            session,
            event,
            frozenset({"LOGIN"}),
            _key_customer,
            predicate=lambda e: e.get("success") is True,
        )
        return (ts_epoch(event) - ts_epoch(past)) // 60 if ok and past is not None else None

    if name == "f.mins_since_out":
        ok, past = _latest_event(session, event, _OUT_TYPES, _key_account)
        return (ts_epoch(event) - ts_epoch(past)) // 60 if ok and past is not None else None

    if name == "f.mins_since_reset":
        ok, past = _latest_event(session, event, frozenset({"PASSWORD_RESET"}), _key_customer)
        return (ts_epoch(event) - ts_epoch(past)) // 60 if ok and past is not None else None

    if name == "f.mins_since_sim_swap":
        ok, past = _latest_event(session, event, frozenset({"SIM_SWAP"}), _key_customer)
        return (ts_epoch(event) - ts_epoch(past)) // 60 if ok and past is not None else None

    # Outgoing payment count/sum/max features
    if name in {
        "f.out_cnt_60m",
        "f.out_count_10m",
        "f.out_count_15m",
        "f.out_count_20m",
        "f.out_count_25m",
        "f.out_count_30m",
    }:
        win = {
            "f.out_cnt_60m": 60,
            "f.out_count_10m": 10,
            "f.out_count_15m": 15,
            "f.out_count_20m": 20,
            "f.out_count_25m": 25,
            "f.out_count_30m": 30,
        }[name]
        ok, evs = _window_events(session, event, win, _OUT_TYPES, _key_account)
        return len(evs) if ok else None

    if name == "f.out_new_sum_90m":
        ok, evs = _window_events(session, event, 90, frozenset({"TRANSFER"}), _key_account)
        if not ok:
            return None
        return sum(
            e["amount"]
            for e in evs
            if get_nested(e, ["counterparty", "first_seen"]) is None
            and isinstance(e.get("amount"), int)
            and not isinstance(e.get("amount"), bool)
        )

    if name == "f.out_sum_30m_inc":
        ok, evs = _window_events(
            session, event, 30, _OUT_TYPES, _key_account, include_current=True
        )
        if not ok:
            return None
        return sum(
            e["amount"]
            for e in evs
            if isinstance(e.get("amount"), int) and not isinstance(e.get("amount"), bool)
        )

    if name in {"f.out_sum_15m", "f.out_sum_30m", "f.out_sum_60m", "f.out_sum_90m"}:
        win = {
            "f.out_sum_15m": 15,
            "f.out_sum_30m": 30,
            "f.out_sum_60m": 60,
            "f.out_sum_90m": 90,
        }[name]
        ok, evs = _window_events(session, event, win, _OUT_TYPES, _key_account)
        if not ok:
            return None
        return sum(
            e["amount"]
            for e in evs
            if isinstance(e.get("amount"), int) and not isinstance(e.get("amount"), bool)
        )

    if name == "f.tr_max_60m":
        ok, evs = _window_events(session, event, 60, frozenset({"TRANSFER"}), _key_account)
        if not ok:
            return None
        amounts = [e["amount"] for e in evs if isinstance(e.get("amount"), int) and not isinstance(e.get("amount"), bool)]
        return max(amounts) if amounts else None

    return None


def resolve_fact(session: SessionState, event: dict[str, Any], name: str) -> Any:
    if name.startswith("event."):
        parts = name[len("event.") :].split(".")
        return get_nested(event, parts)
    if name in BUILTIN_FACTS:
        return compute_builtin_fact(session, event, name)
    if name in STATIC_FEATURES:
        return compute_feature(session, event, name)
    return None

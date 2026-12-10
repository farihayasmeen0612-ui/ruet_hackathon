"""Live HTTPS smoke-test script for Phase 6 deployment verification.

Usage:
    .venv/bin/python scripts/smoke_test_live.py https://your-service.example.com
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
import time
from pathlib import Path

import httpx

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"


async def verify_live(base_url: str) -> None:
    base = base_url.rstrip("/")
    data = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    deliveries = copy.deepcopy(data["deliveries"])
    fresh_sid = f"S-SMOKE-{int(time.time())}"
    for d in deliveries:
        d["event"]["session_id"] = fresh_sid

    async with httpx.AsyncClient(timeout=95.0) as client:
        # 1. Health check (allows cold start up to 90s)
        t0 = time.monotonic()
        health = await client.get(f"{base}/health")
        assert health.status_code == 200, f"/health status={health.status_code} body={health.text}"
        assert health.json() == {"status": "ok"}, f"/health body={health.json()}"
        print(f"[PASS] GET /health -> 200 {health.json()} ({time.monotonic() - t0:.2f}s)")

        # 2. Malformed JSON check
        bad = await client.post(
            f"{base}/decide",
            content=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        assert bad.status_code == 400 and bad.json() == {"error": "MALFORMED_JSON"}
        print("[PASS] POST /decide malformed JSON -> 400 MALFORMED_JSON")

        # 3. Replay Night 0 (seq 1, 2, concurrent ooo [4, 3], 5, 6, 7)
        async def post_check(idx: int) -> None:
            d = deliveries[idx]
            resp = await client.post(f"{base}/decide", json=d["event"])
            assert resp.status_code == d["status"], (
                f"seq {d['event']['seq']} status={resp.status_code} expected={d['status']} body={resp.text}"
            )
            got = resp.json()
            exp = d["body"]
            for field in ("decision", "reason_codes", "matched_rules", "actions"):
                assert got.get(field) == exp.get(field), (
                    f"seq {d['event']['seq']} field {field}: got={got.get(field)} exp={exp.get(field)}"
                )
            if "balance_after" in exp:
                assert got.get("balance_after") == exp["balance_after"], (
                    f"seq {d['event']['seq']} balance_after: got={got.get('balance_after')} exp={exp['balance_after']}"
                )
            if "facts" in exp:
                assert got.get("facts") == exp["facts"], (
                    f"seq {d['event']['seq']} facts: got={got.get('facts')} exp={exp['facts']}"
                )
            if "explanation" in exp:
                assert isinstance(got.get("explanation"), str) and len(got["explanation"]) > 0
            print(f"[PASS] seq={d['event']['seq']} ({d['event']['type']}) -> {got['decision']}")

        await post_check(0)
        await post_check(1)
        # Send seq=4 before seq=3 concurrently
        t4 = asyncio.create_task(post_check(3))
        await asyncio.sleep(0.05)
        t3 = asyncio.create_task(post_check(2))
        await asyncio.gather(t3, t4)

        for idx in range(4, len(deliveries)):
            await post_check(idx)

    print(f"ALL CHECKS PASSED against {base} (session_id={fresh_sid})")


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python scripts/smoke_test_live.py <base_url>")
        sys.exit(2)
    asyncio.run(verify_live(sys.argv[1]))


if __name__ == "__main__":
    main()

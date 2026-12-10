import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.bank import BankProcessor
from app.compiler import compile_ruleset
from app.engine import evaluate_ruleset
from app.session import SessionManager
from app.validation import ValidationError

app = FastAPI(title="Night Watch", version="0.1.0")
bank_processor = BankProcessor(
    compiler_fn=compile_ruleset,
    evaluator_fn=evaluate_ruleset,
)
session_manager = SessionManager(processor=bank_processor.process_event)


def error_response(status_code: int, code: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": code})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    raw_body = await request.body()
    try:
        payload: Any = json.loads(raw_body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return error_response(400, "MALFORMED_JSON")

    if not isinstance(payload, dict):
        return error_response(400, "MALFORMED_JSON")

    try:
        status_code, body = await session_manager.handle_event(payload)
    except ValidationError as exc:
        return error_response(exc.status_code, exc.code)

    return JSONResponse(status_code=status_code, content=body)

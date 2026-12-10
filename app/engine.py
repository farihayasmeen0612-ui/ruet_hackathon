"""Compiled rule evaluation, operators, and explanation builder (Phase 4)."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.bank import RuleEvalResult
from app.features import GRADED_FACT_NAMES, resolve_fact

if TYPE_CHECKING:
    from app.session import SessionState

_DECISION_SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}


@dataclass
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool


@dataclass
class CompiledRuleset:
    version: str
    default: dict[str, str]
    rules: list[CompiledRule]
    enabled_sorted_rules: list[CompiledRule] = field(default_factory=list)
    referenced_graded_facts: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        enabled = [r for r in self.rules if r.enabled]
        enabled.sort(key=lambda r: (r.priority, r.id))
        self.enabled_sorted_rules = enabled

        seen: set[str] = set()
        facts: list[str] = []
        for rule in enabled:
            _collect_graded_facts(rule.when, seen, facts)
        self.referenced_graded_facts = facts


def _collect_graded_facts(
    node: dict[str, Any], seen: set[str], out: list[str]
) -> None:
    if "fact" in node:
        name = node["fact"]
        if name in GRADED_FACT_NAMES and name not in seen:
            seen.add(name)
            out.append(name)
        return
    if "all" in node:
        for child in node["all"]:
            _collect_graded_facts(child, seen, out)
    elif "any" in node:
        for child in node["any"]:
            _collect_graded_facts(child, seen, out)
    elif "not" in node:
        _collect_graded_facts(node["not"], seen, out)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _same_json_type(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool)
    if _is_int(a) and _is_int(b):
        return True
    return isinstance(a, str) and isinstance(b, str)


def _json_eq(a: Any, b: Any) -> bool:
    if not _same_json_type(a, b):
        return False
    return bool(a == b)


def _norm_nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def eval_leaf(fact_val: Any, op: str, rule_val: Any) -> bool:
    if op == "is_missing":
        return fact_val is None

    if fact_val is None:
        return False

    if op == "eq":
        return _json_eq(fact_val, rule_val)

    if op == "neq":
        if not _same_json_type(fact_val, rule_val):
            return False
        return not _json_eq(fact_val, rule_val)

    if op in {"gt", "gte", "lt", "lte"}:
        if not (_is_int(fact_val) and _is_int(rule_val)):
            return False
        if op == "gt":
            return fact_val > rule_val
        if op == "gte":
            return fact_val >= rule_val
        if op == "lt":
            return fact_val < rule_val
        return fact_val <= rule_val

    if op == "in":
        if not isinstance(rule_val, list):
            return False
        return any(_json_eq(fact_val, elem) for elem in rule_val)

    if op == "not_in":
        if not isinstance(rule_val, list):
            return False
        return not any(_json_eq(fact_val, elem) for elem in rule_val)

    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(rule_val, list):
            return False
        norm_fact = _norm_nfc_lower(fact_val)
        return any(
            _norm_nfc_lower(elem) in norm_fact
            for elem in rule_val
            if isinstance(elem, str)
        )

    return False


def eval_condition(
    node: dict[str, Any],
    session: SessionState,
    event: dict[str, Any],
    cache: dict[str, Any],
) -> bool:
    if "all" in node:
        return all(eval_condition(c, session, event, cache) for c in node["all"])
    if "any" in node:
        return any(eval_condition(c, session, event, cache) for c in node["any"])
    if "not" in node:
        return not eval_condition(node["not"], session, event, cache)

    fact_name: str = node["fact"]
    if fact_name not in cache:
        cache[fact_name] = resolve_fact(session, event, fact_name)
    return eval_leaf(cache[fact_name], node["op"], node.get("value"))


def _format_fact_val(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def evaluate_ruleset(
    session: SessionState, event: dict[str, Any], compiled_ruleset: Any
) -> RuleEvalResult:
    if not isinstance(compiled_ruleset, CompiledRuleset):
        default = compiled_ruleset.get(
            "default", {"decision": "APPROVE", "reason": "NONE"}
        )
        return RuleEvalResult(
            decision=default["decision"],
            reason_codes=[default["reason"]],
            matched_rules=[],
            should_freeze=False,
            facts={},
            explanation=f"{default['decision']} by default ({default['reason']}).",
        )

    # Precompute all graded facts referenced by enabled rules
    fact_cache: dict[str, Any] = {}
    facts: dict[str, Any] = {}
    for fname in compiled_ruleset.referenced_graded_facts:
        val = resolve_fact(session, event, fname)
        fact_cache[fname] = val
        facts[fname] = val

    matched: list[CompiledRule] = []
    for rule in compiled_ruleset.enabled_sorted_rules:
        if eval_condition(rule.when, session, event, fact_cache):
            matched.append(rule)
            if rule.stop:
                break

    if not matched:
        decision = compiled_ruleset.default["decision"]
        reason = compiled_ruleset.default["reason"]
        reason_codes = [reason]
        matched_ids: list[str] = []
        should_freeze = False
        facts_str = ", ".join(f"{k}={_format_fact_val(v)}" for k, v in facts.items())
        explanation = f"{decision} by default ({reason})" + (
            f"; facts: {facts_str}." if facts_str else "."
        )
    else:
        matched_ids = [r.id for r in matched]
        decision = max(matched, key=lambda r: _DECISION_SEVERITY[r.decision]).decision
        should_freeze = decision == "DECLINE" and any(
            r.decision == "DECLINE" and r.freeze for r in matched
        )
        non_none_reasons: list[str] = []
        for r in matched:
            if r.reason != "NONE" and r.reason not in non_none_reasons:
                non_none_reasons.append(r.reason)
        reason_codes = non_none_reasons if non_none_reasons else ["NONE"]

        facts_str = ", ".join(f"{k}={_format_fact_val(v)}" for k, v in facts.items())
        explanation = (
            f"{decision} by {', '.join(matched_ids)} ({', '.join(reason_codes)})"
            + (f"; facts: {facts_str}." if facts_str else ".")
        )

    return RuleEvalResult(
        decision=decision,
        reason_codes=reason_codes,
        matched_rules=matched_ids,
        should_freeze=should_freeze,
        facts=facts,
        explanation=explanation,
    )

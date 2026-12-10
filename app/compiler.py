"""Natural-language rule text compiler (Phase 4)."""

from __future__ import annotations

import re
from typing import Any

from app.bank import CompilationError
from app.engine import CompiledRule, CompiledRuleset

_STR_TOKEN_RE = re.compile(r"\x00STR(\d+)\x00")
_QUOTED_STR_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')

_WORD_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_REASON_PHRASES: list[tuple[str, str]] = [
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("card testing", "CARD_TESTING"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("no fraud reason", "NONE"),
]

_EVENT_TYPE_WORDS: list[tuple[str, str]] = [
    ("incoming remittance", "REMITTANCE_IN"),
    ("remittance", "REMITTANCE_IN"),
    ("analyst verdict", "ANALYST_VERDICT"),
    ("beneficiary add", "BENEFICIARY_ADD"),
    ("device change", "DEVICE_CHANGE"),
    ("password reset", "PASSWORD_RESET"),
    ("salary credit", "SALARY_CREDIT"),
    ("bill payment", "BILL_PAY"),
    ("card payment", "CARD_TXN"),
    ("mfs cash-out", "MFS_CASHOUT"),
    ("mfs cashout", "MFS_CASHOUT"),
    ("cash-out", "MFS_CASHOUT"),
    ("sim swap", "SIM_SWAP"),
    ("transfer", "TRANSFER"),
    ("login", "LOGIN"),
]

_ENUM_WORD_MAP: dict[str, str] = {
    "npsb": "NPSB",
    "beftn": "BEFTN",
    "rtgs": "RTGS",
    "internal": "INTERNAL",
    "internal transfer": "INTERNAL",
    "student": "STUDENT",
    "students": "STUDENT",
    "salaried": "SALARIED",
    "business": "BUSINESS",
    "elderly": "ELDERLY",
    "elderly customer": "ELDERLY",
    "elderly customers": "ELDERLY",
    "expat family": "EXPAT_FAMILY",
    "expat_family": "EXPAT_FAMILY",
    "general": "GENERAL",
    "18-25": "18-25",
    "26-35": "26-35",
    "36-45": "36-45",
    "46-59": "46-59",
    "60+": "60+",
    "online": "ONLINE",
    "pos": "POS",
    "point of sale": "POS",
    "fraud": "FRAUD",
    "legit": "LEGIT",
}


def _extract_quoted_strings(text: str) -> tuple[str, list[str]]:
    strings: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        raw = match.group(1)
        unescaped = raw.replace('\\"', '"').replace("\\\\", "\\")
        idx = len(strings)
        strings.append(unescaped)
        return f"\x00STR{idx}\x00"

    masked = _QUOTED_STR_RE.sub(_repl, text)
    # Normalize curly apostrophes outside quoted strings
    masked = masked.replace("’", "'").replace("‘", "'")
    return masked, strings


def _clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _strip_outer_punct(s: str) -> str:
    return _clean_ws(s).strip(" .;,").strip()


def _parse_outcome_and_stop(text: str) -> tuple[str, str, str, bool, bool]:
    """Extract (condition_text, decision, reason, freeze, stop)."""
    work = _clean_ws(text)

    # 1. Extract stop flag
    stop: bool | None = None
    stop_patterns = [
        (r"(?:,?\s*(?:and\s+)?|\.\s*(?:once\s+that\s+matches,?\s*|when\s+that\s+matches,?\s*|if\s+(?:it|that)\s+matches,?\s*)?)(?:don't|do\s+not)\s+check\s+any\s+further\s+rules\.?$", True),
        (r"(?:,?\s*(?:and\s+)?|\.\s*(?:once\s+that\s+matches,?\s*|when\s+that\s+matches,?\s*|if\s+(?:it|that)\s+matches,?\s*)?)keep\s+checking\s+the\s+rest\.?$", False),
    ]
    for pat, val in stop_patterns:
        m = re.search(pat, work, flags=re.IGNORECASE)
        if m:
            stop = val
            work = work[: m.start()].strip(" .,;")
            break

    if stop is None:
        # Also search anywhere in case stop came before something else
        if re.search(r"\b(?:don't|do\s+not)\s+check\s+any\s+further\s+rules\b", work, re.IGNORECASE):
            stop = True
            work = re.sub(
                r"(?:,?\s*(?:and\s+)?|\.\s*)(?:once\s+that\s+matches,?\s*)?(?:don't|do\s+not)\s+check\s+any\s+further\s+rules\.?",
                "",
                work,
                flags=re.IGNORECASE,
            ).strip(" .,;")
        elif re.search(r"\bkeep\s+checking\s+the\s+rest\b", work, re.IGNORECASE):
            stop = False
            work = re.sub(
                r"(?:,?\s*(?:and\s+)?|\.\s*)(?:once\s+that\s+matches,?\s*)?keep\s+checking\s+the\s+rest\.?",
                "",
                work,
                flags=re.IGNORECASE,
            ).strip(" .,;")
        else:
            raise CompilationError("Missing stop flag in rule text")

    # 2. Separate condition and outcome
    cond_text: str | None = None
    outcome_text: str | None = None

    # Case A: Outcome first (starts with Approve/Hold/Decline)
    m_out_first = re.match(
        r"^(?:then\s+)?(?:approve|hold|decline)\b", work, flags=re.IGNORECASE
    )
    if m_out_first:
        m_sep = re.search(r"\b(?:when|if)\b", work, flags=re.IGNORECASE)
        if not m_sep:
            raise CompilationError("Outcome-first rule missing 'when'/'if'")
        outcome_text = work[: m_sep.start()].strip(" .,;")
        cond_text = work[m_sep.end() :].strip(" .,;")
    else:
        # Case B: Condition first (If/When <cond>, [then] <outcome>)
        m_cond_end = re.search(
            r"(?:,\s*(?:then\s+)?|\.\s*(?:then\s+)?|\bthen\s+)(?=(?:approve|hold|decline)\b)",
            work,
            flags=re.IGNORECASE,
        )
        if not m_cond_end:
            raise CompilationError("Could not locate outcome clause in rule")
        cond_part = work[: m_cond_end.start()].strip(" .,;")
        outcome_text = work[m_cond_end.end() :].strip(" .,;")
        cond_part = re.sub(r"^(?:if|when)\s+", "", cond_part, flags=re.IGNORECASE).strip()
        cond_text = cond_part

    if not cond_text or not outcome_text:
        raise CompilationError("Empty condition or outcome")

    # 3. Parse decision, reason, freeze from outcome_text
    out_low = outcome_text.lower()
    if re.search(r"\bdecline\b", out_low):
        decision = "DECLINE"
    elif re.search(r"\bhold\b", out_low):
        decision = "HOLD"
    elif re.search(r"\bapprove\b", out_low):
        decision = "APPROVE"
    else:
        raise CompilationError("Unknown decision in outcome")

    reason: str | None = None
    for phrase, code in _REASON_PHRASES:
        if phrase in out_low:
            reason = code
            break
    if reason is None:
        raise CompilationError("Missing reason in outcome")

    freeze = decision == "DECLINE" and "freeze the account" in out_low

    return cond_text, decision, reason, freeze, stop


def _split_top_level(text: str, mode: str) -> list[str]:
    """
    Split text by top-level conjunction ('and', 'or', or 'list' commas+and/or)
    without breaking inside (...), value lists after ':', or nested both..and / either..or.
    """
    n = len(text)
    parts: list[str] = []
    start = 0
    paren_depth = 0
    group_stack: list[str] = []  # 'both' or 'either'
    in_value_list = False

    i = 0
    while i < n:
        ch = text[i]
        if ch == "(":
            paren_depth += 1
            i += 1
            continue
        if ch == ")":
            if paren_depth > 0:
                paren_depth -= 1
            i += 1
            continue

        if paren_depth > 0:
            i += 1
            continue

        # Detect value list introducers like "is one of:", "is none of these:", "ignoring case:"
        if ch == ":":
            prefix = text[start:i].lower()
            if re.search(
                r"\b(?:one\s+of(?:\s+these|\s+the\s+following)?|none\s+of(?:\s+these|\s+the\s+following)?|ignoring\s+case|contains\s+any\s+of(?:\s+these)?)\s*$",
                prefix,
            ):
                in_value_list = True
            i += 1
            continue

        # End of value list if we hit a sentence boundary or explicit condition connector after values
        if in_value_list:
            # Value lists in a spoken condition list end before ', and <cond>' only if next starts a new condition
            if text[i : i + 2] == "; ":
                in_value_list = False
            elif mode == "list" and ch == ",":
                # Check if what follows looks like a new condition clause (not a quoted value or enum)
                rest = text[i + 1 :].lstrip()
                rest_low = rest.lower()
                if rest_low.startswith(("and ", "or ")) and not re.match(
                    r"^(?:and|or)\s+(?:\x00STR|\d)", rest_low
                ):
                    parts.append(text[start:i].strip(" ,;"))
                    in_value_list = False
                    # skip 'and '/'or '
                    m_kw = re.match(r"^\s*(?:and|or)\s+", text[i + 1 :], re.IGNORECASE)
                    assert m_kw is not None
                    i = i + 1 + m_kw.end()
                    start = i
                    continue
                if re.match(
                    r"^(?:the\s+|this\s+|it\s+|it's\s+|its\s+|a\s+|an\s+|there\s+|either\s+|both\s+|all\s+|any\s+|none\s+|one\s+|on\s+top\s+|event\.)",
                    rest_low,
                ):
                    parts.append(text[start:i].strip(" ,;"))
                    in_value_list = False
                    i += 1
                    start = i
                    continue
            elif mode in {"and", "or"}:
                m_conn = re.match(
                    rf"^,?\s+{mode}\s+(?=(?:the\s+|this\s+|it\s+|it's\s+|its\s+|a\s+|an\s+|there\s+|either\s+|both\s+|all\s+|any\s+|on\s+top\s+|event\.))",
                    text[i:],
                    re.IGNORECASE,
                )
                if m_conn:
                    parts.append(text[start:i].strip(" ,;"))
                    in_value_list = False
                    i += m_conn.end()
                    start = i
                    continue
            i += 1
            continue

        # Punctuation separators (, and ;) can immediately follow alphanumeric chars
        if mode == "list" and ch == ",":
            m_comma = re.match(r"^,\s*(?:(?:and|or)\s+)?", text[i:], re.IGNORECASE)
            if m_comma:
                after_low = text[i + m_comma.end() :].lower().lstrip()
                before_low = text[start:i].lower().rstrip()
                if not after_low.startswith("ignoring case") and not _is_non_clause_list_comma(before_low, after_low):
                    parts.append(text[start:i].strip(" ,;"))
                    i += m_comma.end()
                    start = i
                    continue
        if mode == "list" and ch == ";":
            m_semi = re.match(r"^;\s*(?:(?:and|or)\s+)?", text[i:], re.IGNORECASE)
            if m_semi:
                parts.append(text[start:i].strip(" ,;"))
                i += m_semi.end()
                start = i
                continue
        if mode in {"and", "or"} and ch == ",":
            m_conn_comma = re.match(rf"^,\s*{mode}\s+", text[i:], re.IGNORECASE)
            if m_conn_comma:
                before_low = text[start:i].lower().rstrip()
                after_low = text[i + m_conn_comma.end() :].lower().lstrip()
                if (mode == "and" and not _is_non_clause_and(before_low, after_low)) or (
                    mode == "or" and not _is_non_clause_or(after_low)
                ):
                    parts.append(text[start:i].strip(" ,;"))
                    i += m_conn_comma.end()
                    start = i
                    continue

        # Word boundary checks
        is_word_start = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
        if is_word_start:
            rem = text[i:]
            rem_low = rem.lower()

            # Track 'both ... and ...' and 'either ... or ...'
            if re.match(r"^both\b(?!\s+of\b)", rem_low):
                group_stack.append("both")
                i += 4
                continue
            if re.match(r"^either\b", rem_low):
                group_stack.append("either")
                i += 6
                continue

            if group_stack:
                top = group_stack[-1]
                if top == "both" and re.match(r"^and\b", rem_low):
                    group_stack.pop()
                    i += 3
                    continue
                if top == "either" and re.match(r"^or\b", rem_low):
                    if not re.match(r"^or\s+(?:more|less|fewer|greater|higher|lower|null|absent)\b", rem_low):
                        group_stack.pop()
                        i += 2
                        continue

            if not group_stack:
                if mode == "and":
                    m = re.match(r"^and\s+", rem, re.IGNORECASE)
                    if m:
                        before_low = text[start:i].lower().rstrip()
                        after_low = rem[m.end() :].lower().lstrip()
                        if not _is_non_clause_and(before_low, after_low):
                            parts.append(text[start:i].strip(" ,;"))
                            i += m.end()
                            start = i
                            continue
                elif mode == "or":
                    m = re.match(r"^or\s+", rem, re.IGNORECASE)
                    if m:
                        after_low = rem[m.end() :].lower().lstrip()
                        if not _is_non_clause_or(after_low):
                            parts.append(text[start:i].strip(" ,;"))
                            i += m.end()
                            start = i
                            continue
                elif mode == "list":
                    m_kw = re.match(r"^(?:and|or)\s+", rem, re.IGNORECASE)
                    if m_kw:
                        before_low = text[start:i].lower().rstrip()
                        after_low = rem[m_kw.end() :].lower().lstrip()
                        kw = rem[: m_kw.end()].strip().lower()
                        if kw == "and" and not _is_non_clause_and(before_low, after_low):
                            parts.append(text[start:i].strip(" ,;"))
                            i += m_kw.end()
                            start = i
                            continue
                        if kw == "or" and not _is_non_clause_or(after_low):
                            parts.append(text[start:i].strip(" ,;"))
                            i += m_kw.end()
                            start = i
                            continue

        i += 1

    tail = text[start:].strip(" ,;")
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def _is_non_clause_and(before_low: str, after_low: str) -> bool:
    if before_low.endswith("between"):
        return True
    if after_low.startswith(
        (
            "mfs cash-out",
            "card payment",
            "bill payment",
            "transfer",
            "login",
            "device",
            "payee",
        )
    ) and not re.search(
        r"\b(?:is|was|are|were|has|have|had|equals?|contains?|made|sent|paid)\b",
        after_low,
    ):
        return True
    return False


def _is_non_clause_or(after_low: str) -> bool:
    if re.match(
        r"^(?:more|less|fewer|greater|higher|lower|null|absent|missing|equal|older|younger)\b",
        after_low,
    ):
        return True
    # e.g. 'transfers or MFS cash-outs of the same account' (inside feature description)
    if re.match(
        r"^(?:mfs\s+cash-?outs?|card\s+payments?|bill\s+payments?|transfers?|logins?)\b",
        after_low,
    ) and not re.match(
        r"^(?:transfers?|logins?|card\s+payments?|bill\s+payments?|mfs\s+cash-?outs?)\s+(?:is|are|was|equals?)\b",
        after_low,
    ):
        return True
    return False


def _is_non_clause_list_comma(before_low: str, after_low: str) -> bool:
    # Don't split 'is X, Y, or Z' inside inline value lists without ':'
    if re.search(
        r"\b(?:is\s+one\s+of|is\s+none\s+of|one\s+of\s+these|none\s+of\s+these|contains\s+any\s+of)\b",
        before_low,
    ) and not re.search(
        r"\b(?:is|was|are|were|has|have|had|equals?|contains?|made|sent)\b",
        after_low,
    ):
        return True
    return False


def _strip_filler_prefix(text: str) -> str:
    t = _strip_outer_punct(text)
    t = re.sub(
        r"^(?:on\s+top\s+of\s+(?:both\s+of\s+those|all\s+of\s+those|that)|in\s+addition\s+to\s+that|plus)\s*,?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )
    return _strip_outer_punct(t)


def _split_paired_both_or_either(text: str, keyword: str, sep: str) -> tuple[str, str] | None:
    """Split 'both A and B' or 'either A or B' when the keyword wraps the whole text."""
    low = text.lower()
    if not low.startswith(keyword + " "):
        return None
    rest = text[len(keyword) + 1 :].strip()
    paren_depth = 0
    stack: list[str] = [keyword]
    n = len(rest)
    i = 0
    while i < n:
        ch = rest[i]
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif paren_depth == 0 and (i == 0 or not rest[i - 1].isalnum()):
            rlow = rest[i:].lower()
            if re.match(r"^both\b(?!\s+of\b)", rlow):
                stack.append("both")
                i += 4
                continue
            if re.match(r"^either\b", rlow):
                stack.append("either")
                i += 6
                continue
            if stack[-1] == "both" and re.match(r"^and\b", rlow):
                stack.pop()
                if not stack and sep == "and":
                    left = rest[:i].strip(" ,;")
                    right = rest[i + 3 :].strip(" ,;")
                    return left, right
                i += 3
                continue
            if stack[-1] == "either" and re.match(r"^or\b", rlow):
                if not re.match(r"^or\s+(?:more|less|fewer|greater|higher|lower|null|absent)\b", rlow):
                    stack.pop()
                    if not stack and sep == "or":
                        left = rest[:i].strip(" ,;")
                        right = rest[i + 2 :].strip(" ,;")
                        return left, right
                i += 2
                continue
        i += 1
    return None


def _parse_condition(text: str, strings: list[str]) -> dict[str, Any]:
    t = _strip_filler_prefix(text)
    if not t:
        raise CompilationError("Empty condition clause")

    low = t.lower()

    # Empty condition lists (whole clause, not substring of compound)
    if re.match(
        r"^(?:all\s+of\s+an\s+empty\s+list\s+of\s+conditions(?:\s+are\s+met)?(?:\s*,\s*which\s+is\s+always\s+true)?|empty\s+all)$",
        low,
    ):
        return {"all": []}
    if re.match(
        r"^(?:any(?:\s+one)?\s+of\s+an\s+empty\s+list\s+of\s+conditions(?:\s+(?:is|are)\s+met)?(?:\s*,\s*which\s+is\s+never\s+true)?|empty\s+any)$",
        low,
    ):
        return {"any": []}

    # Check top-level 'and' / 'or' BEFORE unwrapping 'not' unless 'not' wraps the whole expression
    # First check explicit group introducers with ':'
    m_all_colon = re.match(
        r"^(?:all\s+of\s+these(?:\s+conditions)?|all\s+of\s+the\s+following(?:\s+conditions)?|(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+things(?:\s+come\s+together)?)\s*:\s*(.+)$",
        t,
        flags=re.IGNORECASE,
    )
    if m_all_colon:
        items = _split_top_level(m_all_colon.group(1), "list")
        if not items:
            return {"all": []}
        return {"all": [_parse_condition(it, strings) for it in items]}

    m_any_colon = re.match(
        r"^(?:any(?:\s+one)?\s+of\s+these(?:\s+conditions)?|any(?:\s+one)?\s+of\s+the\s+following(?:\s+conditions)?|at\s+least\s+one\s+of\s+these(?:\s+conditions)?)\s*:\s*(.+)$",
        t,
        flags=re.IGNORECASE,
    )
    if m_any_colon:
        items = _split_top_level(m_any_colon.group(1), "list")
        if not items:
            return {"any": []}
        return {"any": [_parse_condition(it, strings) for it in items]}

    # Check top-level 'and' splits (when not solely inside 'both ... and ...')
    and_parts = _split_top_level(t, "and")
    if len(and_parts) > 1:
        return {"all": [_parse_condition(p, strings) for p in and_parts]}

    # Check top-level 'or' splits (when not solely inside 'either ... or ...')
    or_parts = _split_top_level(t, "or")
    if len(or_parts) > 1:
        return {"any": [_parse_condition(p, strings) for p in or_parts]}

    # 'it is not the case that ...'
    m_not = re.match(
        r"^(?:it\s+is\s+not\s+the\s+case\s+that|it's\s+not\s+the\s+case\s+that)\s+(.+)$",
        t,
        flags=re.IGNORECASE,
    )
    if m_not:
        return {"not": _parse_condition(m_not.group(1), strings)}

    # 'both A and B'
    both_pair = _split_paired_both_or_either(t, "both", "and")
    if both_pair is not None:
        return {
            "all": [
                _parse_condition(both_pair[0], strings),
                _parse_condition(both_pair[1], strings),
            ]
        }

    # 'either A or B'
    either_pair = _split_paired_both_or_either(t, "either", "or")
    if either_pair is not None:
        return {
            "any": [
                _parse_condition(either_pair[0], strings),
                _parse_condition(either_pair[1], strings),
            ]
        }

    # Leaf condition
    return _parse_leaf(t, strings)


def _restore_strings(val_str: str, strings: list[str]) -> str:
    return _STR_TOKEN_RE.sub(lambda m: strings[int(m.group(1))], val_str)


def _parse_single_value(raw: str, strings: list[str], fact_name: str | None = None) -> Any:
    s = _strip_outer_punct(raw)

    # Explicit typed wrappers from Rule Language §1.7
    m_num_type = re.match(r"^(?:the\s+)?number\s+(-?\d+)$", s, re.IGNORECASE)
    if m_num_type:
        return int(m_num_type.group(1))

    m_str_type = re.match(r"^(?:the\s+)?string\s+\x00STR(\d+)\x00$", s, re.IGNORECASE)
    if m_str_type:
        return strings[int(m_str_type.group(1))]

    m_bool_type = re.match(r"^(?:the\s+)?boolean\s+(true|false)$", s, re.IGNORECASE)
    if m_bool_type:
        return m_bool_type.group(1).lower() == "true"

    # Quoted string literal
    m_str = re.fullmatch(r"\x00STR(\d+)\x00", s)
    if m_str:
        return strings[int(m_str.group(1))]

    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None

    # Number with optional unit
    m_int = re.match(
        r"^(-?\d+)(?:\s*(?:taka|bdt|minutes?|mins?|days?|times?|hours?|%|percent))?$",
        s,
        re.IGNORECASE,
    )
    if m_int:
        return int(m_int.group(1))

    # Strip trailing unit words for word numbers if needed
    if low in _WORD_NUMBERS:
        return _WORD_NUMBERS[low]

    # Enum mappings
    cleaned = re.sub(r"^(?:a|an|the)\s+", "", low).strip()
    if cleaned in _ENUM_WORD_MAP:
        return _ENUM_WORD_MAP[cleaned]
    for phrase, code in _EVENT_TYPE_WORDS:
        if cleaned == phrase or cleaned == phrase + "s":
            return code
    if fact_name == "event.customer.age_band":
        if "60" in cleaned and ("more" in cleaned or "+" in cleaned or "older" in cleaned):
            return "60+"

    # Uppercase exact enum tokens (e.g., NPSB, ONLINE, GROCERY)
    if s in {"NPSB", "BEFTN", "RTGS", "INTERNAL", "ONLINE", "POS", "FRAUD", "LEGIT", "STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}:
        return s

    return _restore_strings(s, strings)


def _parse_value_list(raw: str, strings: list[str], fact_name: str | None = None) -> list[Any]:
    s = _strip_outer_punct(raw)
    low = s.lower()
    if "empty list" in low:
        return []

    # Split on commas and trailing ', or ' / ' or ' / ', and ' / ' and '
    items: list[str] = []
    # First split by comma
    comma_parts = [p.strip() for p in s.split(",") if p.strip()]
    for idx, part in enumerate(comma_parts):
        # Last part or single part may have 'A or B' / 'or B' / 'and B'
        p_clean = re.sub(r"^(?:or|and)\s+", "", part, flags=re.IGNORECASE).strip()
        if idx == len(comma_parts) - 1 and re.search(r"\s+(?:or|and)\s+", p_clean, re.IGNORECASE):
            # Split on ' or ' / ' and ' only if multiple items
            sub = re.split(r"\s+(?:or|and)\s+", p_clean, flags=re.IGNORECASE)
            items.extend([x.strip() for x in sub if x.strip()])
        elif p_clean:
            items.append(p_clean)

    return [_parse_single_value(it, strings, fact_name) for it in items]


def _extract_window_minutes(low: str) -> int | None:
    m = re.search(r"\b(?:in\s+the\s+|within\s+the\s+|last\s+|past\s+)(\d+)\s+minutes?\b", low)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d+)\s+minutes?\s+before\s+this\b", low)
    if m2:
        return int(m2.group(1))
    return None


def _identify_fact(subject_raw: str, strings: list[str]) -> str:
    """Map an English fact/feature description to its exact Keyword Table name (or unknown.*)."""
    s = _clean_ws(_restore_strings(subject_raw, strings)).lower()
    # Strip trailing filler like 'of this event', 'for this event'
    s_norm = re.sub(r"\s+", " ", s).strip()

    # Direct keyword if somehow present
    if s_norm.startswith(("event.", "f.", "account.", "txn.", "counterparty.")):
        return s_norm

    # Check explicit window features FIRST (most specific)
    win = _extract_window_minutes(s_norm)
    includes_current = any(
        k in s_norm
        for k in (
            "including this",
            "also counts",
            "this event counts",
            "with this one",
        )
    )

    if win is not None:
        # Distinct agents: f.agents_90m (90m, MFS, account, incl)
        if ("agent" in s_norm) and ("different" in s_norm or "distinct" in s_norm or "unique" in s_norm):
            if win == 90:
                return "f.agents_90m"
            return f"unknown.agents_{win}m"

        # Bill payments count: f.bills_20m
        if "bill payment" in s_norm or "bill pay" in s_norm or "bills" in s_norm:
            if "outgoing payment" not in s_norm:
                if win == 20:
                    return "f.bills_20m"
                return f"unknown.bills_{win}m"

        # Card features
        if "card payment" in s_norm or "card transaction" in s_norm or "same card" in s_norm:
            if "outgoing payment" not in s_norm:
                if "largest" in s_norm or "highest" in s_norm or "max" in s_norm:
                    if win == 120:
                        return "f.card_max_120m"
                    if win == 30:
                        return "f.card_max_30m"
                    return f"unknown.card_max_{win}m"
                if "100" in s_norm and ("at most" in s_norm or "or less" in s_norm or "small" in s_norm):
                    if win == 10:
                        return "f.small_card_10m"
                    return f"unknown.small_card_{win}m"
                card_cnt_map = {
                    5: "f.card_cnt_5m",
                    10: "f.card_count_10m",
                    15: "f.card_txn_15m",
                    30: "f.card_30m",
                }
                return card_cnt_map.get(win, f"unknown.card_cnt_{win}m")

        # MFS cash-out features
        if ("mfs" in s_norm or "cash-out" in s_norm or "cashout" in s_norm) and "outgoing payment" not in s_norm:
            if "largest" in s_norm or "highest" in s_norm or "max" in s_norm:
                if win == 45:
                    return "f.cash_max_45m"
                return f"unknown.cash_max_{win}m"
            if "device" in s_norm and ("10000" in s_norm or "big" in s_norm or "at least 10000" in s_norm):
                if win == 60:
                    return "f.dev_big_60m"
                return f"unknown.dev_big_{win}m"
            if "customer" in s_norm and win == 60:
                return "f.cash_count_60m"
            if "account" in s_norm and win == 10:
                return "f.cashouts_10m"
            if win == 60:
                return "f.cash_count_60m"
            if win == 10:
                return "f.cashouts_10m"
            return f"unknown.cash_{win}m"

        # Device features
        if re.search(r"\b(?:different|distinct|unique)\s+(?:values\s+of\s+)?(?:event\.)?device", s_norm):
            return "f.devices_60m" if win == 60 else f"unknown.devices_{win}m"

        if re.search(r"\b(?:different|distinct|unique)\s+(?:values\s+of\s+)?(?:event\.)?(?:customer|people)", s_norm) and "device" in s_norm:
            return "f.dev_people_60m" if win == 60 else f"unknown.dev_people_{win}m"

        if "same device" in s_norm or "this device" in s_norm or "device" in s_norm:
            if "10000" in s_norm:
                return "f.dev_big_60m" if win == 60 else f"unknown.dev_big_{win}m"
            if "failed" in s_norm or "fail" in s_norm or "success equals false" in s_norm or "success is false" in s_norm or "unsuccessful" in s_norm:
                return "f.dev_fail_30m" if win == 30 else f"unknown.dev_fail_{win}m"
            if "customer" in s_norm or "people" in s_norm:
                return "f.dev_people_60m" if win == 60 else f"unknown.dev_people_{win}m"

        # Customer amount over transfers or logins
        if ("sum" in s_norm or "total" in s_norm) and "login" in s_norm and "transfer" in s_norm:
            return "f.cust_amt_60m" if win == 60 else f"unknown.cust_amt_{win}m"

        # Payee senders (distinct sending accounts to same payee)
        if ("payee" in s_norm or "counterparty" in s_norm) and (
            "different" in s_norm or "distinct" in s_norm or "unique" in s_norm or "sender" in s_norm or "payer" in s_norm
        ) and "sum" not in s_norm and "total" not in s_norm:
            if win == 15:
                return "f.senders_15m"
            if win == 30:
                return "f.cp_senders_30m"
            if win == 60:
                if includes_current:
                    return "f.senders_to_cp_60m"
                return "f.payers_60m"
            return f"unknown.cp_senders_{win}m"

        # Failed logins
        if ("fail" in s_norm or "success is false" in s_norm or "success equals false" in s_norm or "unsuccessful" in s_norm) and "log" in s_norm:
            if win == 25:
                return "f.failed_25m"
            if win in {20, 30, 45, 60}:
                return f"f.failed_logins_{win}m"
            return f"unknown.failed_logins_{win}m"

        # Outgoing payments (4 kinds)
        if "outgoing payment" in s_norm or (
            "transfer" in s_norm and "cash-out" in s_norm and "card" in s_norm and "bill" in s_norm
        ):
            if "sum" in s_norm or "total" in s_norm:
                if win == 30 and includes_current:
                    return "f.out_sum_30m_inc"
                if win in {15, 30, 60, 90}:
                    return f"f.out_sum_{win}m"
                return f"unknown.out_sum_{win}m"
            cnt_map = {
                10: "f.out_count_10m",
                15: "f.out_count_15m",
                20: "f.out_count_20m",
                25: "f.out_count_25m",
                30: "f.out_count_30m",
                60: "f.out_cnt_60m",
            }
            return cnt_map.get(win, f"unknown.out_count_{win}m")

        # Transfers only: new sum 90m or tr_max_60m
        if "transfer" in s_norm:
            if ("never paid" in s_norm or "never been paid" in s_norm or "first_seen" in s_norm or "new payee" in s_norm) and (
                "sum" in s_norm or "total" in s_norm
            ):
                return "f.out_new_sum_90m" if win == 90 else f"unknown.out_new_sum_{win}m"
            if "largest" in s_norm or "highest" in s_norm or "max" in s_norm:
                return "f.tr_max_60m" if win == 60 else f"unknown.tr_max_{win}m"

        return f"unknown.window_{win}m"

    # Non-window features (latest / mins_since)
    if "minutes" in s_norm and ("since" in s_norm or "ago" in s_norm or "passed" in s_norm):
        if "beneficiary" in s_norm or "added this payee" in s_norm:
            return "counterparty.mins_since_beneficiary_add"
        if "sim" in s_norm and "swap" in s_norm:
            return "f.mins_since_sim_swap"
        if "device change" in s_norm or "changed device" in s_norm or "moved the account" in s_norm:
            return "f.mins_since_device_change"
        if "password reset" in s_norm or "reset their password" in s_norm or "latest password reset" in s_norm:
            return "f.mins_since_reset"
        if ("fail" in s_norm or "success is false" in s_norm or "success equals false" in s_norm or "unsuccessful" in s_norm) and "log" in s_norm:
            return "f.mins_since_fail"
        if "log" in s_norm:
            return "f.mins_since_login"
        if "outgoing payment" in s_norm or (
            "transfer" in s_norm and "cash-out" in s_norm
        ):
            return "f.mins_since_out"

    if ("latest" in s_norm or "last" in s_norm or "most recent" in s_norm):
        if "memo" in s_norm:
            if "cash-out" in s_norm or "outgoing" in s_norm:
                return "f.last_out_memo"
            return "f.last_memo"
        if "reset" in s_norm and "method" in s_norm:
            return "f.last_reset_method"
        if "new device" in s_norm or ("device" in s_norm and "device change" in s_norm):
            return "f.new_device"

    # Built-in facts
    if "available balance" in s_norm or "could still spend" in s_norm or "account balance" in s_norm:
        return "account.balance"
    if "hour" in s_norm and ("dhaka" in s_norm or "clock" in s_norm or "happened" in s_norm):
        return "txn.hour"
    if ("home city" in s_norm or "home district" in s_norm or "home_geo" in s_norm or "usual city" in s_norm) and (
        "whether" in s_norm or "same" in s_norm or "match" in s_norm or "place" in s_norm or "location" in s_norm or "event was made" in s_norm
    ):
        return "txn.geo_is_home"
    if ("percent" in s_norm or "percentage" in s_norm) and "monthly" in s_norm:
        return "txn.amount_pct_of_monthly_avg"
    if "confirmed" in s_norm and "fraud" in s_norm:
        return "counterparty.confirmed_fraud"
    if ("days ago" in s_norm or "how many days" in s_norm) and ("first paid" in s_norm or "payee" in s_norm):
        return "counterparty.first_seen_days"
    if ("payee" in s_norm or "counterparty" in s_norm) and ("never paid" in s_norm or "new" in s_norm):
        return "counterparty.is_new"

    # Event fields (event.<path>)
    if "event type" in s_norm or "type of event" in s_norm or "kind of event" in s_norm:
        return "event.type"
    if "average monthly outgoing" in s_norm or "monthly outgoing" in s_norm:
        return "event.customer.avg_monthly_out"
    if "account age" in s_norm or "days since the account was opened" in s_norm:
        return "event.customer.account_age_days"
    if "last active" in s_norm or "days since the customer was last active" in s_norm:
        return "event.customer.last_active_days"
    if "home city" in s_norm or "home district" in s_norm or "usual city" in s_norm:
        return "event.customer.home_geo"
    if "age band" in s_norm or "age group" in s_norm:
        return "event.customer.age_band"
    if "segment" in s_norm:
        return "event.customer.segment"
    if "customer's id" in s_norm or "customer id" in s_norm:
        return "event.customer.id"
    if "payee's account" in s_norm or "payee account" in s_norm:
        return "event.counterparty.account_id"
    if "payee's bank" in s_norm or "payee bank" in s_norm:
        return "event.counterparty.bank"
    if "payee's name" in s_norm or "payee name" in s_norm:
        return "event.counterparty.name"
    if "first paid" in s_norm or "first_seen" in s_norm:
        return "event.counterparty.first_seen"
    if "beneficiary's account" in s_norm or "saved payee's account" in s_norm or "beneficiary account" in s_norm:
        return "event.beneficiary.account_id"
    if "beneficiary's bank" in s_norm or "saved payee's bank" in s_norm:
        return "event.beneficiary.bank"
    if "beneficiary's name" in s_norm or "saved payee's name" in s_norm:
        return "event.beneficiary.name"
    if "merchant's category" in s_norm or "merchant category" in s_norm or "what the merchant sells" in s_norm:
        return "event.merchant.category"
    if "merchant's country" in s_norm or "merchant country" in s_norm:
        return "event.merchant.country"
    if "merchant's id" in s_norm or "merchant id" in s_norm or s_norm in {"the merchant", "merchant"}:
        return "event.merchant.id"
    if "entry mode" in s_norm or "how the card was used" in s_norm:
        return "event.entry_mode"
    if "biller category" in s_norm or "kind of bill" in s_norm:
        return "event.biller_category"
    if "source country" in s_norm or "where the remittance came from" in s_norm:
        return "event.source_country"
    if "salary source" in s_norm or "who paid the salary" in s_norm:
        return "event.source"
    if "reset method" in s_norm or "how the password was reset" in s_norm:
        return "event.method"
    if "old device" in s_norm:
        return "event.old_device_id"
    if "new device" in s_norm:
        return "event.new_device_id"
    if "agent" in s_norm:
        return "event.agent_id"
    if "card" in s_norm:
        return "event.card_id"
    if "rail" in s_norm:
        return "event.rail"
    if "memo" in s_norm:
        return "event.memo"
    if "account id" in s_norm or "customer's own account" in s_norm or "the account id" in s_norm:
        return "event.account_id"
    if "device" in s_norm:
        return "event.device_id"
    if "geo" in s_norm or "city" in s_norm or "district" in s_norm or "place" in s_norm:
        return "event.geo"
    if "login worked" in s_norm or "login succeeded" in s_norm or "whether the login" in s_norm:
        return "event.success"
    if "amount" in s_norm:
        return "event.amount"
    if "ref_seq" in s_norm or "earlier event the verdict is about" in s_norm:
        return "event.ref_seq"
    if "verdict" in s_norm:
        return "event.verdict"

    slug = re.sub(r"[^a-z0-9]+", "_", s_norm).strip("_")
    return f"unknown.{slug or 'fact'}"


def _parse_leaf(clause: str, strings: list[str]) -> dict[str, Any]:
    s = _strip_outer_punct(clause)
    low = s.lower()

    # 1. Special idiomatic clauses (no explicit op word)
    # e.g. "it's a transfer to a payee they have never paid before"
    if re.search(
        r"\b(?:a\s+)?transfer\s+to\s+a\s+payee\s+(?:they|the\s+customer|this\s+customer)\s+(?:have|has)\s+never\s+paid\s+before\b",
        low,
    ):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    if re.search(
        r"\b(?:the\s+)?(?:payee|counterparty)\s+(?:has\s+been|is)\s+(?:a\s+)?confirmed\s+fraud(?:ster)?\b",
        low,
    ):
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

    if re.match(r"^(?:the\s+)?(?:payee|counterparty)\s+is\s+new$", low):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}
    if re.match(r"^(?:the\s+)?(?:payee|counterparty)\s+is\s+not\s+new$", low):
        return {"fact": "counterparty.is_new", "op": "eq", "value": False}

    m_rail_short = re.search(
        r"\b(?:sent\s+by|over|via)\s+(npsb|beftn|rtgs|internal)\b", low
    )
    if m_rail_short:
        return {"fact": "event.rail", "op": "eq", "value": m_rail_short.group(1).upper()}

    if re.search(r"\b(?:used\s+online|entry\s+mode\s+is\s+online)\b", low):
        return {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"}
    if re.search(r"\b(?:at\s+a\s+point\s+of\s+sale|entry\s+mode\s+is\s+pos)\b", low):
        return {"fact": "event.entry_mode", "op": "eq", "value": "POS"}
    if re.search(r"\b(?:the\s+login\s+succeeded|the\s+login\s+worked)\b", low):
        return {"fact": "event.success", "op": "eq", "value": True}
    if re.search(r"\b(?:the\s+login\s+failed|the\s+login\s+did\s+not\s+work)\b", low):
        return {"fact": "event.success", "op": "eq", "value": False}

    # "the customer's SIM was swapped 60 minutes ago or less"
    m_ago = re.match(
        r"^(.+?)\s+(was\s+(?:swapped|reset|changed|made|done|sent)|was|is|happened)\s+(\d+)\s+minutes?\s+ago\s+or\s+(less|more)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_ago:
        fact = _identify_fact(f"{m_ago.group(1)} {m_ago.group(2)} minutes ago", strings)
        op = "lte" if m_ago.group(4).lower() == "less" else "gte"
        return {"fact": fact, "op": op, "value": int(m_ago.group(3))}

    m_ago_more_less = re.match(
        r"^(.+?)\s+(was\s+(?:swapped|reset|changed|made|done|sent)|was|is|happened)\s+(more|less)\s+than\s+(\d+)\s+minutes?\s+ago$",
        s,
        flags=re.IGNORECASE,
    )
    if m_ago_more_less:
        fact = _identify_fact(f"{m_ago_more_less.group(1)} {m_ago_more_less.group(2)} minutes ago", strings)
        op = "gt" if m_ago_more_less.group(3).lower() == "more" else "lt"
        return {"fact": fact, "op": op, "value": int(m_ago_more_less.group(4))}

    m_ago_at_least_most = re.match(
        r"^(.+?)\s+(was\s+(?:swapped|reset|changed|made|done|sent)|was|is|happened)\s+(at\s+least|at\s+most|no\s+more\s+than)\s+(\d+)\s+minutes?\s+ago$",
        s,
        flags=re.IGNORECASE,
    )
    if m_ago_at_least_most:
        fact = _identify_fact(f"{m_ago_at_least_most.group(1)} {m_ago_at_least_most.group(2)} minutes ago", strings)
        phrase = m_ago_at_least_most.group(3).lower()
        op = "gte" if phrase == "at least" else "lte"
        return {"fact": fact, "op": op, "value": int(m_ago_at_least_most.group(4))}

    # e.g. "the customer has failed to log in 2 or more times in the 45 minutes before this event"
    m_verb_count = re.match(
        r"^(.+?)\s+(\d+|at\s+least\s+\d+|at\s+most\s+\d+|no\s+more\s+than\s+\d+|more\s+than\s+\d+|less\s+than\s+\d+|\d+\s+or\s+more|\d+\s+or\s+less)\s+(?:times?|outgoing\s+payments?|transfers?|mfs\s+cash-?outs?|card\s+payments?|bill\s+payments?)(?:\s*\([^)]*\))?\s+(in\s+the\s+\d+\s+minutes?.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_verb_count:
        subj_part = f"{m_verb_count.group(1)} {m_verb_count.group(3)}"
        # Include noun type if present between count and window
        between = s[m_verb_count.start(2) + len(m_verb_count.group(2)) : m_verb_count.start(3)]
        fact = _identify_fact(f"{m_verb_count.group(1)} {between} {m_verb_count.group(3)}", strings)
        op, val = _parse_numeric_comparison_phrase(m_verb_count.group(2))
        return {"fact": fact, "op": op, "value": val}

    # 2. Explicit operators (ordered from most specific to general)
    # is_missing
    m_miss = re.match(
        r"^(.+?)\s+(?:is\s+missing\s+or\s+null|is\s+missing|is\s+null)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_miss:
        fact = _identify_fact(m_miss.group(1), strings)
        return {"fact": fact, "op": "is_missing", "value": None}

    # contains_any
    m_ca = re.match(
        r"^(.+?)\s+contains?\s+any\s+of(?:\s+these)?(?:\s*,\s*ignoring\s+case)?\s*:?\s*(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_ca:
        fact = _identify_fact(m_ca.group(1), strings)
        vals = _parse_value_list(m_ca.group(2), strings, fact)
        return {"fact": fact, "op": "contains_any", "value": [str(v) for v in vals]}

    # in / not_in
    m_not_in = re.match(
        r"^(.+?)\s+(?:is\s+none\s+of(?:\s+these|\s+the\s+following)?|none\s+of(?:\s+these)?)\s*:?\s*(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_not_in:
        fact = _identify_fact(m_not_in.group(1), strings)
        vals = _parse_value_list(m_not_in.group(2), strings, fact)
        return {"fact": fact, "op": "not_in", "value": vals}

    m_in = re.match(
        r"^(.+?)\s+(?:is\s+one\s+of(?:\s+these|\s+the\s+following)?|equals?\s+one\s+of)\s*:?\s*(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_in:
        fact = _identify_fact(m_in.group(1), strings)
        vals = _parse_value_list(m_in.group(2), strings, fact)
        return {"fact": fact, "op": "in", "value": vals}

    # neq
    m_neq = re.match(
        r"^(.+?)\s+(?:is\s+not\s+equal\s+to|does\s+not\s+equal|is\s+something\s+other\s+than)\s+(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_neq:
        fact = _identify_fact(m_neq.group(1), strings)
        val = _parse_single_value(m_neq.group(2), strings, fact)
        return {"fact": fact, "op": "neq", "value": val}

    # Numeric boundary operators: anchored at end so inner 'whose amount is at most 100...' doesn't hijack
    _unit_pat = r"(?:\s*(?:taka|bdt|minutes?|mins?|days?|times?|%|percent))?"
    m_num_rhs = re.match(
        rf"^(.+)\s+(?:is|are|was|were|equals?)\s+((?:at\s+least|at\s+most|no\s+more\s+than|more\s+than|greater\s+than|less\s+than|fewer\s+than)\s+-?\d+{_unit_pat}|-?\d+{_unit_pat}\s+or\s+(?:more|less))$",
        s,
        flags=re.IGNORECASE,
    )
    if m_num_rhs:
        fact = _identify_fact(m_num_rhs.group(1), strings)
        op, val = _parse_numeric_comparison_phrase(m_num_rhs.group(2))
        return {"fact": fact, "op": op, "value": val}

    # Explicit 'X is equal to Y' / 'X equals Y' before generic 'is/are/was/were'
    m_eq_explicit = re.match(
        r"^(.+)\s+(?:is\s+equal\s+to|equals)\s+(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_eq_explicit:
        lhs = m_eq_explicit.group(1).strip()
        rhs = m_eq_explicit.group(2).strip()
        fact = _identify_fact(lhs, strings)
        val = _parse_single_value(rhs, strings, fact)
        return {"fact": fact, "op": "eq", "value": val}

    # Generic 'X is Y' (greedy LHS so inner 'whose ... is ...' stays in LHS)
    m_eq = re.match(
        r"^(.+)\s+(?:is|are|was|were)\s+(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_eq:
        lhs = m_eq.group(1).strip()
        rhs = m_eq.group(2).strip()
        # Handle "the customer is aged 60 or more" -> age_band eq "60+"
        if re.match(r"^aged\s+60\s+or\s+more$", rhs, re.IGNORECASE):
            return {"fact": "event.customer.age_band", "op": "eq", "value": "60+"}
        if lhs.lower() in {"it", "it's", "this", "this event", "the event"}:
            # e.g., "it is a card payment"
            rhs_val = _parse_single_value(rhs, strings, "event.type")
            if rhs_val in {
                "LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET",
                "BENEFICIARY_ADD", "TRANSFER", "MFS_CASHOUT", "CARD_TXN",
                "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN", "ANALYST_VERDICT",
            }:
                return {"fact": "event.type", "op": "eq", "value": rhs_val}
        fact = _identify_fact(lhs, strings)
        val = _parse_single_value(rhs, strings, fact)
        return {"fact": fact, "op": "eq", "value": val}

    # Plain shorthand phrases
    if re.search(r"\b(?:sent\s+by|over|via)\s+(npsb|beftn|rtgs|internal)\b", low):
        m_rail = re.search(r"\b(npsb|beftn|rtgs|internal)\b", low)
        assert m_rail is not None
        return {"fact": "event.rail", "op": "eq", "value": m_rail.group(1).upper()}

    if "elderly customer" in low:
        return {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"}

    if "login succeeded" in low or "login worked" in low:
        return {"fact": "event.success", "op": "eq", "value": True}
    if "login failed" in low:
        return {"fact": "event.success", "op": "eq", "value": False}

    if "home city" in low or "home district" in low or "home geo" in low:
        return {"fact": "txn.geo_is_home", "op": "eq", "value": True}

    raise CompilationError(f"Cannot parse leaf condition: {clause}")


def _parse_numeric_comparison_phrase(phrase: str) -> tuple[str, int]:
    p = _clean_ws(phrase).lower()
    m = re.match(r"^at\s+least\s+(-?\d+)\b", p)
    if m:
        return "gte", int(m.group(1))
    m = re.match(r"^(?:at\s+most|no\s+more\s+than)\s+(-?\d+)\b", p)
    if m:
        return "lte", int(m.group(1))
    m = re.match(r"^(?:more|greater)\s+than\s+(-?\d+)\b", p)
    if m:
        return "gt", int(m.group(1))
    m = re.match(r"^(?:less|fewer)\s+than\s+(-?\d+)\b", p)
    if m:
        return "lt", int(m.group(1))
    m = re.match(r"^(-?\d+)(?:\s*(?:taka|minutes?|days?|times?|%|percent))?\s+or\s+more\b", p)
    if m:
        return "gte", int(m.group(1))
    m = re.match(r"^(-?\d+)(?:\s*(?:taka|minutes?|days?|times?|%|percent))?\s+or\s+less\b", p)
    if m:
        return "lte", int(m.group(1))
    m = re.match(r"^(-?\d+)\b", p)
    if m:
        return "eq", int(m.group(1))
    raise CompilationError(f"Cannot parse numeric comparison: {phrase}")


def compile_rule(raw_rule: dict[str, Any]) -> CompiledRule:
    masked, strings = _extract_quoted_strings(raw_rule["text"])
    cond_text, decision, reason, freeze, stop = _parse_outcome_and_stop(masked)
    when = _parse_condition(cond_text, strings)
    return CompiledRule(
        id=raw_rule["id"],
        priority=raw_rule["priority"],
        enabled=raw_rule["enabled"],
        when=when,
        decision=decision,
        reason=reason,
        freeze=freeze,
        stop=stop,
    )


def compile_ruleset(raw_ruleset: dict[str, Any]) -> CompiledRuleset:
    compiled_rules = [compile_rule(r) for r in raw_ruleset.get("rules", [])]
    return CompiledRuleset(
        version=raw_ruleset["version"],
        default=raw_ruleset["default"],
        rules=compiled_rules,
    )

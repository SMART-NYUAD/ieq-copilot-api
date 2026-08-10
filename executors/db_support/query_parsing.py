"""Query parsing helpers for DB executor.

This module contains parsing/resolution utilities extracted from the monolithic
DB executor to keep query preparation logic cohesive and reusable.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import calendar
import re
from typing import Any, Dict, List, Optional, Tuple

from core_settings import max_query_window_days
from query_routing.intent_classifier import IntentType
from executors.db_support import time_windows as db_time_windows
from executors.metric_registry import METRIC_COLUMN_MAP, CANONICAL_METRIC_COLUMN_MAP

_SPACE_TOKEN_RE = re.compile(r"\b([a-z0-9]+_lab)\b")
_CORRELATION_HINTS = (
    "correlation",
    "correlate",
    "relationship",
    "associated",
    "association",
    "related",
)
_BASELINE_REFERENCE_HINTS = (
    "baseline",
    "normal",
    "usual",
    "typical",
    "expected",
    "reference",
    "deviation",
)
_TEMPORAL_CURRENT_PATTERNS = (
    r"\btoday\b",
    r"\bthis\s+week\b",
    r"\bthis\s+month\b",
)
_TEMPORAL_REFERENCE_PATTERNS = (
    r"\byesterday\b",
    r"\blast\s+week\b",
    r"\blast\s+month\b",
    r"\blast\s+\d+\s+days?\b",
    r"\blast\s+\d+\s+hours?\b",
)
_TIME_HINT_RE = re.compile(
    r"\b("
    r"today|yesterday|tomorrow|this week|last week|this month|last month|"
    r"last\s+\d+\s+(hour|hours|day|days|week|weeks|month|months)|"
    r"past\s+\d+\s+(hour|hours|day|days|week|weeks|month|months)|"
    r"next\s+\d+\s+(hour|hours|day|days|week|weeks|month|months)|"
    r"last\s+(hour|day|week|month|hours|days|weeks|months)|"
    r"past\s+(hour|day|week|month|hours|days|weeks|months)|"
    r"next\s+(hour|day|week|month)|"
    r"this\s+(hour|morning|afternoon|evening)|"
    r"recent\s+(hour|hours|day|days)|"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"january|february|march|april|june|july|august|september|october|november|december)"
    r")\b"
)

# Generic relative windows introduced by a determiner ("for the week",
# "over the past month", "the day"). These are *not* the calendar-anchored
# phrases above ("this week"/"last week"); they read as plain rolling windows.
# Without this, a follow-up like "show me for the week" matches no time phrase
# and silently collapses to the default 24h window — looking like the prior
# turn's range was carried over.
_GENERIC_RELATIVE_WINDOW_RE = re.compile(
    r"\b(?:the|a|an|this|that|over|for|past|current|recent|whole|entire|each|every|per)\s+"
    r"(?:the\s+|a\s+|past\s+|last\s+|current\s+|whole\s+|entire\s+|few\s+)?"
    r"(?P<unit>hour|day|week|month|year)s?\b"
)
_GENERIC_RELATIVE_WINDOW_SPEC = {
    "hour": (timedelta(hours=1), "last 1 hour"),
    "day": (timedelta(hours=24), "last 24 hours"),
    "week": (timedelta(days=7), "last 7 days"),
    "month": (timedelta(days=30), "last 30 days"),
    "year": (timedelta(days=365), "last 365 days"),
}

def resolve_lab_alias(raw_lab: Optional[str]) -> Optional[str]:
    """Normalize a client-provided lab slug without remote validation."""
    raw = str(raw_lab or "").strip().lower()
    if not raw:
        return None
    token = re.sub(r"[^a-z0-9_\s]", "", raw)
    token = re.sub(r"\s+", " ", token).strip()
    if not token:
        return None
    return token.replace(" ", "_")


def resolve_labs_from_question(question: str) -> List[str]:
    q = (question or "").lower()
    ordered_unique: List[str] = []

    def _append(lab: Optional[str]) -> None:
        if lab and lab not in ordered_unique:
            ordered_unique.append(lab)

    for match in _SPACE_TOKEN_RE.finditer(q):
        _append(resolve_lab_alias(match.group(1)))

    for match in re.finditer(r"\b([a-z0-9]+)\s+lab\b", q):
        _append(resolve_lab_alias(f"{match.group(1)}_lab"))

    return ordered_unique


def extract_compared_spaces(question: str) -> List[str]:
    q = question.lower()
    resolved_labs = resolve_labs_from_question(q)
    if len(resolved_labs) >= 2:
        return resolved_labs[:2]

    explicit_space_tokens = re.findall(r"\b([a-z0-9]+_lab)\b", q)
    if len(explicit_space_tokens) >= 2:
        deduped: List[str] = []
        for token in explicit_space_tokens:
            if token not in deduped:
                deduped.append(token)
            if len(deduped) == 2:
                break
        if len(deduped) == 2:
            return deduped

    patterns = [
        r"\b([a-z0-9_ ]+?)\s+(?:vs|versus)\s+([a-z0-9_ ]+?)\b",
        r"\bcompare\s+([a-z0-9_ ]+?)\s+(?:and|to|with)\s+([a-z0-9_ ]+?)\b",
        r"\bin(?:\s+the)?\s+([a-z0-9_ ]+?)\s+(?:and|to|with)\s+(?:the\s+)?([a-z0-9_ ]+?)\b",
    ]

    def _normalize_space_token(raw: str) -> str:
        token = (raw or "").strip().strip("?.!,;:")
        token = re.sub(r"\s+", " ", token)
        if token.endswith("_lab"):
            return token
        if token.endswith(" lab"):
            return token.replace(" ", "_")
        if " " in token:
            return token.replace(" ", "_")
        return token

    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            left = _normalize_space_token(match.group(1))
            right = _normalize_space_token(match.group(2))
            if left and not left.endswith("_lab") and len(left) >= 3:
                left = f"{left}_lab"
            if right and not right.endswith("_lab") and len(right) >= 3:
                right = f"{right}_lab"
            if left and right and left != right:
                left_resolved = resolve_lab_alias(left)
                right_resolved = resolve_lab_alias(right)
                if left_resolved and right_resolved and left_resolved != right_resolved:
                    return [left_resolved, right_resolved]
                return [left, right]
    return []


def extract_space_from_question(question: str) -> Optional[str]:
    q = question.lower()
    resolved_labs = resolve_labs_from_question(q)
    if resolved_labs:
        return resolved_labs[0]

    m = _SPACE_TOKEN_RE.search(q)
    if m:
        return resolve_lab_alias(m.group(1))

    phrase_match = re.search(r"\b([a-z0-9]+)\s+lab\b", q)
    if phrase_match:
        return resolve_lab_alias(f"{phrase_match.group(1)}_lab")

    fallback = re.search(r"\b(?:in|for|at)\s+([a-z0-9_]+)\b", q)
    if fallback:
        candidate = fallback.group(1).strip("?.!,;:")
        if "_" in candidate and len(candidate) >= 4:
            return resolve_lab_alias(candidate)
    return None


def pick_metric(question: str) -> Tuple[str, str]:
    q = question.lower()
    q = re.sub(r"pm\s*2\.?\s*5", "pm2.5", q)
    first_match: Optional[Tuple[int, str, str]] = None
    for alias, column in METRIC_COLUMN_MAP.items():
        match = re.search(rf"\b{re.escape(alias)}\b", q)
        if match and (first_match is None or match.start() < first_match[0]):
            first_match = (match.start(), alias, column)
    if first_match is not None:
        return first_match[1], first_match[2]
    return "ieq", "index_value"


def extract_metric_aliases(question: str) -> List[str]:
    q = (question or "").lower()
    q = re.sub(r"pm\s*2\.?\s*5", "pm2.5", q)
    canonical_by_column = {
        "contri_air": "air_contribution",
        "pm25_avg": "pm25",
        "co2_avg": "co2",
        "voc_avg": "voc",
        "temp_avg": "temperature",
        "humidity_avg": "humidity",
        "light_avg": "light",
        "sound_avg": "sound",
        "index_value": "ieq",
    }
    ordered: List[str] = []
    for alias, column in METRIC_COLUMN_MAP.items():
        if re.search(rf"\b{re.escape(alias)}\b", q):
            canonical = canonical_by_column.get(column, alias)
            if canonical not in ordered:
                ordered.append(canonical)
    return ordered


def is_baseline_reference_query(question: str) -> bool:
    q = str(question or "").strip().lower()
    if not q:
        return False
    return any(token in q for token in _BASELINE_REFERENCE_HINTS)


def is_temporal_period_comparison(question: str) -> bool:
    """Return True when the question compares within the same lab across two explicit time periods."""
    q = str(question or "").strip().lower()
    has_current = any(re.search(pat, q) is not None for pat in _TEMPORAL_CURRENT_PATTERNS)
    has_reference = any(re.search(pat, q) is not None for pat in _TEMPORAL_REFERENCE_PATTERNS)
    return has_current and has_reference


def extract_temporal_comparison_windows(
    question: str,
) -> Optional[Tuple[datetime, datetime, str, datetime, datetime, str]]:
    """
    Extract both time windows for a temporal period comparison query.
    Returns (current_start, current_end, current_label, ref_start, ref_end, ref_label)
    or None if both periods cannot be resolved.
    """
    q = str(question or "").strip().lower()
    now = db_time_windows.now()

    current_start: Optional[datetime] = None
    current_end: Optional[datetime] = None
    current_label: str = ""

    if re.search(r"\btoday\b", q):
        current_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        current_end = now
        current_label = "today"
    elif re.search(r"\bthis\s+week\b", q):
        current_start = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        current_end = now
        current_label = "this week"
    elif re.search(r"\bthis\s+month\b", q):
        current_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        current_end = now
        current_label = "this month"

    if current_start is None:
        return None

    ref_start: Optional[datetime] = None
    ref_end: Optional[datetime] = None
    ref_label: str = ""

    if re.search(r"\byesterday\b", q):
        ref_start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        ref_end = ref_start + timedelta(days=1)
        ref_label = "yesterday"
    elif re.search(r"\blast\s+week\b", q):
        start_of_week = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        ref_start = start_of_week - timedelta(days=7)
        ref_end = start_of_week
        ref_label = "last week"
    elif re.search(r"\blast\s+month\b", q):
        this_month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if now.month == 1:
            ref_start = this_month_start.replace(year=now.year - 1, month=12)
        else:
            ref_start = this_month_start.replace(month=now.month - 1)
        ref_end = this_month_start
        ref_label = "last month"
    else:
        days_m = re.search(r"\blast\s+(\d+)\s+days?\b", q)
        if days_m:
            days = max(1, min(int(days_m.group(1)), 366))
            ref_start = now - timedelta(days=days)
            ref_end = now
            ref_label = f"last {days} days"
        else:
            hours_m = re.search(r"\blast\s+(\d+)\s+hours?\b", q)
            if hours_m:
                hours = max(1, min(int(hours_m.group(1)), 24 * 31))
                ref_start = now - timedelta(hours=hours)
                ref_end = now
                ref_label = f"last {hours} hours"

    if ref_start is None:
        return None

    return (current_start, current_end, current_label, ref_start, ref_end, ref_label)


def normalize_metric_alias(metric: str) -> Optional[str]:
    m = str(metric or "").strip().lower().replace(" ", "_")
    if m == "air":
        m = "air_contribution"
    if m in ("pm2.5", "pm_2.5", "pm2_5"):
        m = "pm25"
    if m in CANONICAL_METRIC_COLUMN_MAP:
        return m
    return None


def planner_metrics(planner_hints: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(planner_hints, dict):
        return []
    raw = planner_hints.get("metrics_priority")
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    for item in raw:
        normalized = normalize_metric_alias(item)
        if normalized and normalized not in out:
            out.append(normalized)
    return out


def planner_card_controls(planner_hints: Optional[Dict[str, Any]]) -> Tuple[bool, List[str], int]:
    if not isinstance(planner_hints, dict):
        return False, [], 2
    raw_needs_cards = planner_hints.get("needs_cards")
    raw_topics = planner_hints.get("card_topics")
    raw_max_cards = planner_hints.get("max_cards")
    needs_cards = bool(raw_needs_cards) if isinstance(raw_needs_cards, bool) else False
    card_topics: List[str] = []
    if isinstance(raw_topics, list):
        for item in raw_topics:
            topic = str(item or "").strip().lower().replace(" ", "_")
            if topic and topic not in card_topics:
                card_topics.append(topic)
    try:
        max_cards = int(raw_max_cards)
    except (TypeError, ValueError):
        max_cards = 2
    max_cards = max(1, min(4, max_cards))
    return needs_cards, card_topics, max_cards


def has_explicit_time_hint(question: str) -> bool:
    """Return True if the question contains an explicit time window reference."""
    q = str(question or "").lower()
    return (
        _TIME_HINT_RE.search(q) is not None
        or _GENERIC_RELATIVE_WINDOW_RE.search(q) is not None
    )


def wants_correlation(question: str) -> bool:
    q = (question or "").lower()
    return any(hint in q for hint in _CORRELATION_HINTS)


def _resolve_year_for_month(month: int, explicit_year: Optional[int], now: datetime) -> int:
    if explicit_year:
        return explicit_year
    return now.year if month <= now.month else now.year - 1


def _latest_user_question(question: str) -> str:
    """Return the current turn question text only."""
    return str(question or "").strip()


def _month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1, tzinfo=db_time_windows.target_tz())


def _shift_month(year: int, month: int, delta_months: int) -> Tuple[int, int]:
    absolute = (year * 12 + (month - 1)) + delta_months
    shifted_year = absolute // 12
    shifted_month = (absolute % 12) + 1
    return shifted_year, shifted_month


# Month-name → month-number lookup (full names and 3-letter abbreviations).
_MONTH_NAME_LOOKUP: Dict[str, int] = {}
for _m_idx, _m_name in enumerate(calendar.month_name):
    if _m_name:
        _MONTH_NAME_LOOKUP[_m_name.lower()] = _m_idx
for _m_idx, _m_name in enumerate(calendar.month_abbr):
    if _m_name:
        _MONTH_NAME_LOOKUP[_m_name.lower()] = _m_idx

_WEEK_OF_MONTH_ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}

# Ordinal words for days of the month, so "the second of June" parses like "June 2".
_ORDINAL_DAY_WORDS: Dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}
for _tens_word, _tens_val, _max_ones in (("twenty", 20, 9), ("thirty", 30, 1)):
    for _ones_word, _ones_val in (
        ("first", 1), ("second", 2), ("third", 3), ("fourth", 4), ("fifth", 5),
        ("sixth", 6), ("seventh", 7), ("eighth", 8), ("ninth", 9),
    ):
        if _ones_val > _max_ones:
            continue
        _combined = _tens_val + _ones_val
        _ORDINAL_DAY_WORDS[f"{_tens_word}-{_ones_word}"] = _combined
        _ORDINAL_DAY_WORDS[f"{_tens_word} {_ones_word}"] = _combined

# Longest phrases first so "twenty-first" is replaced before "first".
_ORDINAL_DAY_WORDS_ORDERED = sorted(_ORDINAL_DAY_WORDS, key=len, reverse=True)


def _normalize_ordinal_day_words(text: str) -> str:
    """Rewrite spelled-out ordinal days ("the second of June") to digits ("the 2 of June")
    so the numeric date regexes can match them."""
    for word in _ORDINAL_DAY_WORDS_ORDERED:
        text = re.sub(rf"\b{re.escape(word)}\b", str(_ORDINAL_DAY_WORDS[word]), text)
    return text


def _parse_date_token(token: str, now: datetime, explicit_year: Optional[int] = None) -> Optional[datetime]:
    """Parse a single date expression ("July 1", "1st of July", "the second of July",
    "2026-07-01", "July") into a start-of-day datetime, or None when no date is recognized.

    A year written inside the token wins over ``explicit_year`` (the first year seen
    anywhere in the question). Each bound of a range must be free to carry its own year:
    applying the question-level year to both turned "from January 1 2015 to June 1 2026"
    into a range ending in 2015.
    """
    t = str(token or "").strip().lower().strip(".,?!")
    if not t:
        return None
    t = _normalize_ordinal_day_words(t)
    months = "|".join(_MONTH_NAME_LOOKUP.keys())

    token_year_match = re.search(r"\b(20\d{2}|19\d{2})\b", t)
    if token_year_match:
        explicit_year = int(token_year_match.group(1))

    iso = re.search(r"\b(20\d{2}|19\d{2})-(\d{1,2})-(\d{1,2})\b", t)
    if iso:
        try:
            return datetime(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)), tzinfo=db_time_windows.target_tz())
        except ValueError:
            return None

    day_month = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?(?:\s+of)?\s+(" + months + r")\b", t)
    if day_month:
        day = int(day_month.group(1))
        month = _MONTH_NAME_LOOKUP[day_month.group(2)]
        year = _resolve_year_for_month(month, explicit_year, now)
        try:
            return datetime(year, month, day, tzinfo=db_time_windows.target_tz())
        except ValueError:
            return None

    month_day = re.search(r"\b(" + months + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b", t)
    if month_day:
        month = _MONTH_NAME_LOOKUP[month_day.group(1)]
        day = int(month_day.group(2))
        year = _resolve_year_for_month(month, explicit_year, now)
        try:
            return datetime(year, month, day, tzinfo=db_time_windows.target_tz())
        except ValueError:
            return None

    bare_month = re.search(r"\b(" + months + r")\b", t)
    if bare_month:
        month = _MONTH_NAME_LOOKUP[bare_month.group(1)]
        year = _resolve_year_for_month(month, explicit_year, now)
        return datetime(year, month, 1, tzinfo=db_time_windows.target_tz())
    return None


def _next_month_start(year: int, month: int) -> datetime:
    if month == 12:
        return datetime(year + 1, 1, 1, tzinfo=db_time_windows.target_tz())
    return datetime(year, month + 1, 1, tzinfo=db_time_windows.target_tz())


# Range connectors that do NOT require a "from"/"between" lead. Word connectors need
# surrounding whitespace (so "total" never matches "to"); dashes allow optional spaces.
# "and" is intentionally excluded here — too ambiguous without a "between" lead.
_RANGE_CONNECTOR = r"(?:\s+(?:to|until|through|thru|till)\s+|\s*[-–—]\s*)"


def _range_window(
    start_dt: datetime, end_dt: datetime, now: datetime
) -> Optional[Tuple[datetime, datetime, str]]:
    """Build an inclusive day-range window from two parsed bounds.

    The end day is covered in full (window end = end day + 1 day). Returns ``None``
    for a reversed range (end before start). A range reaching into the future is capped
    by ``_cap_window_end_at_future`` in ``extract_time_window``, not here — see its
    docstring for why every trim lives in one place.
    """
    if end_dt < start_dt:
        return None
    end_inclusive = end_dt + timedelta(days=1)
    label = f"{start_dt.strftime('%b %d, %Y')} – {end_dt.strftime('%b %d, %Y')}"
    return start_dt, end_inclusive, label


def _same_month_range(
    month_token: str, day_start: str, day_end: str, now: datetime, explicit_year: Optional[int]
) -> Optional[Tuple[datetime, datetime, str]]:
    """Resolve a same-month day range ("May 1-7") into a window."""
    month = _MONTH_NAME_LOOKUP[month_token]
    year = _resolve_year_for_month(month, explicit_year, now)
    try:
        start_dt = datetime(year, month, int(day_start), tzinfo=db_time_windows.target_tz())
        end_dt = datetime(year, month, int(day_end), tzinfo=db_time_windows.target_tz())
    except ValueError:
        return None
    return _range_window(start_dt, end_dt, now)


def _parse_date_range(
    q: str, now: datetime, explicit_year: Optional[int]
) -> Optional[Tuple[datetime, datetime, str]]:
    """Parse a bounded date range that does NOT require a "from"/"between" lead.

    Handles the shorthand forms users type directly, each of which otherwise
    collapses to a single day via the single-date parsers further down:

    * full date – full date : ``1 May - 7 May``, ``May 1 to May 7``,
      ISO ``2026-05-01 to 2026-05-07``
    * month day – day       : ``May 1-7``, ``May 1 to 7``
    * day – day month       : ``1-7 May``, ``1 to 7 May``
    """
    month_alt = "|".join(_MONTH_NAME_LOOKUP.keys())
    full_date = (
        r"(?:\d{4}-\d{1,2}-\d{1,2}"
        r"|\d{1,2}(?:st|nd|rd|th)?(?:\s+of)?\s+(?:" + month_alt + r")"
        r"|(?:" + month_alt + r")\s+\d{1,2}(?:st|nd|rd|th)?)"
    )

    # Form C: two fully-qualified dates joined by a connector.
    m = re.search(r"\b(" + full_date + r")" + _RANGE_CONNECTOR + r"(" + full_date + r")\b", q)
    if m:
        start_dt = _parse_date_token(m.group(1), now, explicit_year)
        end_dt = _parse_date_token(m.group(2), now, explicit_year)
        if start_dt and end_dt:
            window = _range_window(start_dt, end_dt, now)
            if window:
                return window

    # Form A: "month day - day" (same month).
    m = re.search(
        r"\b(" + month_alt + r")\s+(\d{1,2})(?:st|nd|rd|th)?"
        + _RANGE_CONNECTOR + r"(\d{1,2})(?:st|nd|rd|th)?\b",
        q,
    )
    if m:
        window = _same_month_range(m.group(1), m.group(2), m.group(3), now, explicit_year)
        if window:
            return window

    # Form B: "day - day month" (same month).
    m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?"
        + _RANGE_CONNECTOR + r"(\d{1,2})(?:st|nd|rd|th)?\s+(" + month_alt + r")\b",
        q,
    )
    if m:
        window = _same_month_range(m.group(3), m.group(1), m.group(2), now, explicit_year)
        if window:
            return window

    return None


def extract_time_window(question: str, default_hours: int = 24) -> Tuple[datetime, datetime, str]:
    """Resolve the question's time window, then apply every guard that can trim it.

    Two guards trim a resolved window, and BOTH belong here, together, because both change
    what the answer is entitled to claim. ``_clamp_window_span`` bounds the fan-out of
    hourly buckets; ``_cap_window_end_at_future`` refuses to query past the present.

    They used to live in different layers — the span clamp here, the future cap scattered
    across six parsing branches — and only one of them annotated the label. So a question
    about a week still in progress came back labelled as the whole week: asked on August
    10th, "the second week of August" resolved to Aug 8-15, was silently cut to Aug 8-10,
    and handed the answer LLM the label "second week of August 2026" for two days of data.
    That is the ``_clamp_window_span`` docstring's own warning ("the answer claims a range
    it never read") reproduced by the guard that did not follow its rule, and it is the
    same defect as the May 7th snapshot in CLAUDE.md: a window and its label decided in
    different places.
    """
    start, end, label = _resolve_time_window(question, default_hours)
    start, end, label = _cap_window_end_at_future(start, end, label)
    return _clamp_window_span(start, end, label)


def _cap_window_end_at_future(
    start: datetime, end: datetime, label: str
) -> Tuple[datetime, datetime, str]:
    """Trim a window that reaches into the future, and say so in the label.

    A named period that has not finished yet is not the period the user named — it is its
    completed prefix — and the label is what tells the answer which of the two it is
    holding. "(so far)" is the whole annotation: it reads correctly on every label that
    can reach it ("August 2026 (so far)", "second week of August 2026 (so far)") and it
    costs one clause.

    Labels that already end at the present ("today", "this week", the relative windows)
    never reach the cap — their branches build ``end`` as now, so there is no future to
    trim and no annotation to add.
    """
    moment = db_time_windows.now()
    if not start <= moment < end:
        return start, end, label
    return start, moment, f"{label} (so far)"


def _clamp_window_span(
    start: datetime, end: datetime, label: str
) -> Tuple[datetime, datetime, str]:
    """Trim an over-long window, and say so in the label.

    The label reaches the answer LLM and the response metadata, so it must describe the
    data actually queried. Keeping the user's original phrasing on a trimmed window makes
    the answer claim a range it never read — worse than the slow query the clamp prevents.
    """
    max_days = max_query_window_days()
    max_span = timedelta(days=max_days)
    if end - start <= max_span:
        return start, end, label
    return end - max_span, end, f"{label} (limited to the last {max_days} days)"


def _resolve_time_window(question: str, default_hours: int = 24) -> Tuple[datetime, datetime, str]:
    q = _latest_user_question(question).lower()
    now = db_time_windows.now()
    month_names = [m.lower() for m in calendar.month_name if m]
    month_abbr = [m.lower() for m in calendar.month_abbr if m]
    month_lookup = {name: idx + 1 for idx, name in enumerate(month_names)}
    month_lookup.update({name: idx + 1 for idx, name in enumerate(month_abbr)})
    months_alt = "|".join(_MONTH_NAME_LOOKUP.keys())
    year_match = re.search(r"\b(20\d{2}|19\d{2})\b", q)
    explicit_year = int(year_match.group(1)) if year_match else None

    # Explicit bounded range: "from X to Y" / "between X and Y".
    range_match = re.search(
        r"\b(?:from|between)\s+(.+?)\s+(?:to|until|through|thru|till|and|[-–—])\s+(.+?)(?:[?.!,]|$)",
        q,
    )
    if range_match:
        start_dt = _parse_date_token(range_match.group(1), now, explicit_year)
        end_dt = _parse_date_token(range_match.group(2), now, explicit_year)
        if start_dt and end_dt:
            window = _range_window(start_dt, end_dt, now)
            if window:
                return window

    # Lead-optional bounded ranges users type directly ("May 1-7", "1 May - 7 May",
    # "May 1 to May 7", "1-7 May", ISO "2026-05-01 to 2026-05-07"). Without this they
    # collapse to a single day via the single-date parsers below.
    lead_optional_range = _parse_date_range(q, now, explicit_year)
    if lead_optional_range:
        return lead_optional_range

    # "first/second/third/fourth/last week of <month>".
    week_of_month = re.search(
        r"\b(first|second|third|fourth|fifth|last)\s+week\s+of\s+(" + months_alt + r")\b",
        q,
    )
    if week_of_month:
        ordinal = week_of_month.group(1)
        month = _MONTH_NAME_LOOKUP[week_of_month.group(2)]
        year = _resolve_year_for_month(month, explicit_year, now)
        month_start = datetime(year, month, 1, tzinfo=db_time_windows.target_tz())
        month_end = _next_month_start(year, month)
        if ordinal == "last":
            start = month_end - timedelta(days=7)
        else:
            start = month_start + timedelta(days=7 * _WEEK_OF_MONTH_ORDINALS[ordinal])
        end = min(start + timedelta(days=7), month_end)
        label = f"{ordinal} week of {month_start.strftime('%B %Y')}"
        return start, end, label

    # Rewrite spelled-out ordinal days ("on the second of June") to digits so the
    # numeric date regexes below can match them. Done after the week-of-month check,
    # which relies on the ordinal words ("first week"/"last week") being intact.
    q = _normalize_ordinal_day_words(q)

    day_month_re = r"\b(\d{1,2})(?:st|nd|rd|th)?(?:\s+of)?\s+(" + "|".join(month_lookup.keys()) + r")\b"
    day_month_match = re.search(day_month_re, q)
    if day_month_match:
        day = int(day_month_match.group(1))
        month = month_lookup[day_month_match.group(2)]
        year = _resolve_year_for_month(month, explicit_year, now)
        try:
            start = datetime(year, month, day, tzinfo=db_time_windows.target_tz())
            end = start + timedelta(days=1)
            return start, end, start.strftime("%B %d, %Y")
        except ValueError:
            pass

    month_day_re = r"\b(" + "|".join(month_lookup.keys()) + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b"
    month_day_match = re.search(month_day_re, q)
    if month_day_match:
        month = month_lookup[month_day_match.group(1)]
        day = int(month_day_match.group(2))
        year = _resolve_year_for_month(month, explicit_year, now)
        try:
            start = datetime(year, month, day, tzinfo=db_time_windows.target_tz())
            end = start + timedelta(days=1)
            return start, end, start.strftime("%B %d, %Y")
        except ValueError:
            pass

    iso_match = re.search(r"\b(20\d{2}|19\d{2})-(\d{1,2})-(\d{1,2})\b", q)
    if iso_match:
        year = int(iso_match.group(1))
        month = int(iso_match.group(2))
        day = int(iso_match.group(3))
        try:
            start = datetime(year, month, day, tzinfo=db_time_windows.target_tz())
            end = start + timedelta(days=1)
            return start, end, start.strftime("%B %d, %Y")
        except ValueError:
            pass

    month_pattern = r"\b(" + "|".join(month_lookup.keys()) + r")\b"
    month_match = re.search(month_pattern, q)
    if month_match:
        month_token = month_match.group(1)
        month = month_lookup[month_token]
        year = _resolve_year_for_month(month, explicit_year, now)
        start = datetime(year, month, 1, tzinfo=db_time_windows.target_tz())
        month_end = datetime(year + 1, 1, 1, tzinfo=db_time_windows.target_tz()) if month == 12 else datetime(
            year, month + 1, 1, tzinfo=db_time_windows.target_tz()
        )
        end = month_end
        return start, end, start.strftime("%B %Y")

    if re.search(r"\b(last|past)\s+hour\b", q):
        return now - timedelta(hours=1), now, "last 1 hour"

    hour_match = re.search(r"\b(last|past)\s+(\d+)\s+hours?\b", q)
    if hour_match:
        hours = max(1, min(int(hour_match.group(2)), 24 * 31))
        return now - timedelta(hours=hours), now, f"last {hours} hours"

    day_match = re.search(r"\b(last|past)\s+(\d+)\s+days?\b", q)
    if day_match:
        days = max(1, min(int(day_match.group(2)), 366))
        return now - timedelta(days=days), now, f"last {days} days"

    if "last month" in q:
        this_month_start = _month_start(now.year, now.month)
        prev_year, prev_month = _shift_month(now.year, now.month, -1)
        prev_month_start = _month_start(prev_year, prev_month)
        return prev_month_start, this_month_start, "last month"
    if "this month" in q:
        this_month_start = _month_start(now.year, now.month)
        return this_month_start, now, "this month"
    months_match = re.search(r"\b(last|past)\s+(\d+)\s+months?\b", q)
    if months_match:
        months = max(1, min(int(months_match.group(2)), 12))
        start_year, start_month = _shift_month(now.year, now.month, -months)
        start = _month_start(start_year, start_month)
        return start, now, f"last {months} months"

    if "last week" in q:
        start_of_week = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        prev_week_start = start_of_week - timedelta(days=7)
        return prev_week_start, start_of_week, "last week"
    if "this week" in q:
        start_of_week = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        return start_of_week, now, "this week"
    if "yesterday" in q:
        start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return start, start + timedelta(days=1), "yesterday"
    if "today" in q:
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return start, now, "today"

    # Generic determiner-introduced windows ("for the week", "over the past
    # month", "the day") resolve to plain rolling windows. Calendar-anchored
    # phrases ("this week"/"last week"/"this month"/...) are handled above and
    # return before reaching here, so this only catches the leftovers.
    generic_match = _GENERIC_RELATIVE_WINDOW_RE.search(q)
    if generic_match:
        span, label = _GENERIC_RELATIVE_WINDOW_SPEC[generic_match.group("unit")]
        return now - span, now, label

    weekdays = list(calendar.day_name)
    weekdays_lower = [d.lower() for d in weekdays]
    weekday_pattern = r"\b(" + "|".join(weekdays_lower) + r")\b"
    weekday_match = re.search(weekday_pattern, q)
    if weekday_match:
        wd = weekdays_lower.index(weekday_match.group(1))
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        delta = (today_start.weekday() - wd) % 7
        if delta == 0:
            delta = 7
        if "last " in q:
            delta += 7
        start = today_start - timedelta(days=delta)
        end = start + timedelta(days=1)
        return start, end, f"{weekdays[wd]} ({start.date().isoformat()})"

    fallback_hours = max(1, min(int(default_hours or 24), 24 * 31))
    return now - timedelta(hours=fallback_hours), now, f"last {fallback_hours} hours"


def default_window_hours_for_intent(intent: IntentType) -> int:
    if intent in {IntentType.CURRENT_STATUS_DB, IntentType.POINT_LOOKUP_DB}:
        return 1
    if intent in {IntentType.AGGREGATION_DB, IntentType.COMPARISON_DB, IntentType.ANOMALY_ANALYSIS_DB}:
        return 24
    return 24


def format_display_datetime(dt: datetime) -> str:
    return db_time_windows.format_display_datetime(dt)


def format_display_window_bounds(window_start: datetime, window_end: datetime) -> Tuple[str, str]:
    return db_time_windows.format_display_window_bounds(window_start, window_end)


def wants_time_series(question: str) -> bool:
    return db_time_windows.wants_time_series(question)



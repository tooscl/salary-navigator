"""Schedule rules frozen from the M4 workload experiment. No language model."""
import re
from ML.text_features.redaction import remove_names, strict_redact
from ML.text_features.salary_leakage import CLAUSE, PAY, SPELLED, normalize
from ML.text_features.workload import workload_text


QUANTITY = r"(?:[0-9]|[12][0-9])(?:[.,]5)?"
SCHEDULE_NUMBER = re.compile(
    rf"\b{QUANTITY}(?:\s*[-–—]\s*{QUANTITY})?\s*(?:дн(?:я|ей)|день|смен[ауы]?|час(?:а|ов)?|раза?|ч\.)\b"
    r"|\b[1-7]\s*[/\\]\s*[1-7]\b"
    r"|\b(?:[01]?\d|2[0-3]):[0-5]\d\b"
    r"|\b0[,.][1257]\s*ставки\b",
    re.I,
)
DIGITS_OR_SCHEDULE = re.compile(rf"(?P<schedule>{SCHEDULE_NUMBER.pattern})|\d+", re.I)


def safe_fragments(value, employer):
    text = strict_redact(normalize(value))
    fragments = []
    for part in CLAUSE.split(text):
        if PAY.search(part) or SPELLED.search(part):
            continue
        part = DIGITS_OR_SCHEDULE.sub(lambda m: m["schedule"] or " ", part)
        part = " ".join(remove_names(part, employer).split())
        if part:
            fragments.append(part)
    return fragments


WORKLOAD = ["workload_"+k for k in ("days_low","days_high","hours_low","hours_high","half_day")]


def schedule(description, employer=""):
    cleaned = "\n".join(safe_fragments(description, employer))
    return dict(zip(WORKLOAD,workload_text(cleaned)))

"""Convert card data to M4 inputs. Amounts never become features."""
import re
import numpy as np
import pandas as pd

from ML.normalized_salary.data import BENEFITS, CARD_COLUMNS
from ML.text_features.conditions import condition_features
from .schedule import schedule, WORKLOAD
from ML.text_features.redaction import MONEY_LIKE, normalize_homoglyphs
from .format_meta import pay_format
from utils.salary_normalization import HOURS_COLUMN, _parse_hours

# Remove monetary spans first. Dropping the whole sentence loses working conditions.
NUMBER = r"\d+(?:[ \u00a0\u202f.,'’]\d+)*"
AMOUNT = re.compile(
    rf"(?:{NUMBER}\s*(?:[-–—]|до)\s*)?{NUMBER}\s*"
    r"(?:тыс(?:яч\w*)?\.?|[кkт]\b|руб\w*|[рp]\.|₽|rub\b|[$€])"
    r"(?:\s*(?:руб\w*|₽|[рp]\.))?", re.I)
LABELED = re.compile(rf"\b(?:з/?п|зарплата|ставка|оклад|доход|оплата)\s*[:—-]?\s*(?:от|до)?\s*{NUMBER}", re.I)
def clean(value):
    text = normalize_homoglyphs(value).lower().replace("ё", "е")
    text = MONEY_LIKE.sub(" ", LABELED.sub(" ", AMOUNT.sub(" ", text)))
    # Map synonyms to concepts already present in the trained schema.
    text = re.sub(r"оплачива\w* переезд\w*|компенсац\w* переезд\w*|переезд\w* за счет|оплат\w* переезд\w*",
                  "оплата дороги", text)
    return re.sub(r"дополнительн\w* выплат\w*|доплат\w*(?= за ночн)", "надбавка", text)


def text_block(frame):
    return condition_features(*(frame[k].map(clean) for k in ("title", "description", BENEFITS)))


def prepare(card, flags=None):
    """Only allowlisted structured fields, format categories and sparse text features."""
    if flags is None:
        frame = pd.DataFrame([{k: card.get(k, "") for k in ("title", "description", BENEFITS)}])
        flags = text_block(frame).iloc[0].to_dict()
    safe = {k: card[k] for k in CARD_COLUMNS + ["id", "observed_at", "military"] if card.get(k)}
    safe.update(pay_format(card.get("salary_raw", "")))
    if "workload_half_day" not in flags:
        flags.update(schedule(card.get("description",""),card.get("employer_key","")))
    safe["conditions"] = {k: float(v) for k, v in flags.items() if pd.notna(v) and v != 0}
    return safe


EMPTY = text_block(pd.DataFrame([{"title":"", "description":"", BENEFITS:""}])).iloc[0].to_dict()


def features(card):
    fields = {k: card.get(k) or "__MISSING__" for k in CARD_COLUMNS}
    fields.update({k: card[k] for k in ("salary_unit", "salary_tax", "salary_shape")})
    hours = []
    if card["salary_unit"] in ("shift", "day"):
        hours, _ = _parse_hours(card.get(HOURS_COLUMN))
    flags = EMPTY | dict.fromkeys(WORKLOAD, np.nan) | {"workload_half_day":0} | card["conditions"]
    return pd.DataFrame([fields | {"hours_variant": h} | flags for h in hours or [np.nan]])

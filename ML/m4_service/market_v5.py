"""Single-card adapter for the unchanged SSRTatarian inference package."""
from functools import lru_cache
import math
from pathlib import Path
import sys

import pandas as pd

# The upstream CLI uses sibling imports. Append, never prepend, so its
# bundled training copies of ML/ and utils/ cannot shadow application code.
PACKAGE = Path(__file__).resolve().parents[2] / "finally"
sys.path.append(str(PACKAGE))
try:
    import predict_market_status as predictor
finally:
    sys.path.remove(str(PACKAGE))


@lru_cache(maxsize=1)
def _models():
    return predictor.load_models(PACKAGE / "models")


def _infer_mode(card):
    fields = " ".join(str(card.get(k) or "") for k in (
        "График", "Занятость", "Формат работы", "Длительность вахты"
    )).casefold().replace("ё", "е")
    if "вахт" in fields or card.get("Длительность вахты"):
        return "rotation"
    if "удален" in fields or "дистанцион" in fields:
        return "remote"
    if any(word in fields for word in ("частичн", "подработ", "неполн", "совместительств")):
        return "part_time"
    return "regular"


def classify(card, monthly_net, mode=None, worksite=None):
    """Classify a monthly take-home offer independently of the gross quartiles."""
    try:
        amount = float(monthly_net)
    except (ValueError, TypeError, OverflowError):
        amount = math.nan
    if isinstance(monthly_net, bool) or not math.isfinite(amount) or amount <= 0:
        raise ValueError("Укажите положительную месячную сумму на руки.")
    if mode in (None, "", "auto"):
        mode = card.get("mode") or _infer_mode(card)
    if not isinstance(mode, str) or mode not in predictor.market.MODES:
        raise ValueError("Неизвестный режим работы.")
    warnings = []
    city = str(card.get("city_worksite") or "").strip() if worksite is None else str(worksite).strip()
    if mode == "remote":
        city = ""
    elif not city:
        warnings.append("Город работы неизвестен. Город размещения может отличаться от места работы.")
    description = str(card.get("description") or "").strip()
    if not description:
        warnings.append("Описание отсутствует. Классификатор не учитывает условия из текста.")
    profession = card.get("profession_resolved") or card.get("profession") or ""
    if not profession:
        warnings.append("Профессия неизвестна. Оценка статуса менее надёжна.")
    row = {key: card.get(key) or "" for key in predictor.market.RAW}
    row.update(source=str(card.get("source") or ("avito" if card.get("id") else "manual")),
               id=str(card.get("id") or "manual"), profession=profession,
               description=description, monthly_net_rub=amount, mode=mode, city_worksite=city)
    result = predictor.predict(pd.DataFrame([row]), _models()).iloc[0].to_dict()
    # The two independent boundaries do not produce an inside-class probability.
    for key in predictor.SCORE_COLUMNS:
        result[key] = None if pd.isna(result[key]) else float(result[key])
    return dict(result, mode=mode, city_worksite=city, monthly_net_rub=amount, warnings=warnings)

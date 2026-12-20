"""M4 service with snapshot, direct Avito and manual input."""
import json
import re
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from ML.normalized_salary.data import BENEFITS, CARD_COLUMNS
from utils.salary_normalization import TAX_BRACKETS
from .inputs import features, prepare
from .market_v5 import classify
from .offer import offers
from .avito import live, direct_url, parse, MAX_BYTES
from ML.text_features.redaction import strict_redact

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "bundle"


def monthly_take_home(gross):
    """Inverse of the training normalization, averaged over 12 equal months."""
    annual = gross * 12
    lower = 0
    net = 0
    for upper, rate in TAX_BRACKETS:
        net += (min(annual, upper) - lower) * (1 - rate)
        if annual <= upper:
            break
        lower = upper
    return round(net / 12)


def vacancy_id(value):
    value = str(value).strip()
    return value if re.fullmatch(r"[0-9]{1,20}", value) else direct_url(value)[0]


def lookup(value):
    key = vacancy_id(value)
    with sqlite3.connect((BUNDLE / "cards-v3.db").as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute("SELECT card FROM cards WHERE id=?", (key,)).fetchone()
    if not row:
        raise LookupError("Вакансии нет в локальном снимке. Заполните условия вручную.")
    return json.loads(row[0])


class Predictor:
    def __init__(self):
        self.model = CatBoostRegressor()
        self.model.load_model(str(BUNDLE / "model.cbm"))
        self.shifts = np.array(json.loads((BUNDLE / "shifts.json").read_text()))

        self.workload = CatBoostRegressor()
        self.workload.load_model(str(BUNDLE / "workload.cbm"))
        self.rules = json.loads((BUNDLE / "rules.json").read_text())

    def estimate(self, matrix):
        def branch(model, shifts):
            X = matrix[model.feature_names_]
            raw = model.predict(Pool(X, cat_features=model.get_cat_feature_indices()), thread_count=1)
            return np.sort(np.sort(raw, axis=1) + shifts, axis=1)
        alpha = self.rules["workload_weight"]
        log_q = (1-alpha)*branch(self.model, self.shifts) + alpha*branch(self.workload, self.rules["shifts"])
        return np.exp(log_q).round().astype(int)

    def predict(self, data):
        if not isinstance(data, dict):
            raise ValueError("Ожидается объект JSON.")
        description = ""
        offer = None
        if "query" in data or "html" in data:
            query = str(data.get("query","")).strip()
            if "html" not in data and (query.isdigit() or data.get("snapshot") is True):
                card = lookup(query)
                offer = offers().get(card["id"])
            else:
                if "html" in data:
                    if not isinstance(data["html"],str):
                        raise ValueError("Нужен HTML страницы.")
                    raw = parse(data["html"].encode("utf-8"),query or None)
                else:
                    raw = live(query)
                description = raw.get("description", "")
                offer = raw.get("net_offer")
                card = prepare(raw)
                for key in ("salary_shape","salary_unit","salary_tax"):
                    card[key] = raw[key]
                card["description_read"] = bool(raw.get("description"))
                card["display_title"] = strict_redact(raw["title"])
        else:
            card = {k: str(data.get(k) or "").strip() for k in CARD_COLUMNS + [BENEFITS, "description", "title", "salary_raw"]}
            if not card["city_resolved"] or not card["profession_resolved"]:
                raise ValueError("Укажите город и профессию.")
            description = card["description"]
            card = prepare(card)
        if card.get("military") == "True":
            raise ValueError("Категория вне области применения M4.")
        warnings = []
        if card.get("График") == "Вахта" or "Удал" in card.get("Формат работы", ""):
            warnings.append("На вахте и удалённой работе M4 не обучалась.")
        if not card.get("profession_resolved"):
            warnings.append("M4 не распознала профессию. Оценка по общим условиям может сильно отличаться от рынка этой специальности.")
        if not card.get("city_resolved"):
            warnings.append("Не удалось определить город.")
        if card.get("salary_unit") == "piecework":
            warnings.append("Сдельная оплата вне области обучения M4.")
        if card.get("description_read") is False:
            warnings.append("На странице нет доступного описания.")
        if (re.search(r"каждый день|ежедневн",card.get("display_title",""),re.I)
                and re.search(r"з/?п|выплат|оплат",card.get("display_title",""),re.I)
                and card.get("Частота выплат") in ("Раз в неделю","Дважды в месяц","Раз в месяц")):
            warnings.append("В заголовке указаны ежедневные выплаты. В поле «Частота выплат» указано «"+card["Частота выплат"]+"». Использовали поле карточки.")
        X = features(card)
        values = self.estimate(X)
        scenarios = []
        for h, row in zip(X.hours_variant, values):
            gross = dict(zip(("p25", "p50", "p75"), row.tolist()))
            net = {key: monthly_take_home(value) for key, value in gross.items()}
            scenarios.append(dict(hours=None if pd.isna(h) else h, gross=gross, **net))
        if len(scenarios) > 1:
            warnings.append("Несколько вариантов смены. Основной прогноз для первого варианта.")
        if card["salary_unit"] in ("day","shift") and X.hours_variant.isna().any():
            warnings.append("Неизвестна длительность смены.")
        supplied = data.get("monthly_net_rub")
        if supplied not in (None, ""):
            offer = dict(amounts=[supplied], bound=None, assumed_month=False)
        market = []
        if offer:
            market_card = card | {"description": description}
            market = [classify(market_card, amount, data.get("mode"), data.get("city_worksite"))
                      for amount in offer["amounts"]]
        return dict(classification=market, offer=offer,
                    offer_source="manual" if supplied not in (None, "") else ("advert" if offer else None),
                    model="blend_rules", unit="RUB/month net", id=card.get("id"), observed_at=card.get("observed_at"),
                    title=card.get("display_title"), city=card.get("city_resolved"), profession=card.get("profession_resolved"),
                    warnings=warnings, scenarios=scenarios, **scenarios[0],
                    inputs={k:v for k,v in card.items() if k not in ("id","observed_at","military","display_title","description_read")})


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (HERE / "index.html").read_bytes(), "text/html")
        elif self.path == "/dom.js":
            self.reply(200, (HERE / "dom.js").read_bytes(), "text/javascript")
        elif self.path == "/health":
            self.reply(200, {"status": "ok", "model":"blend_rules", "reader":"html+dom", "classifier":"market_status"})
        else:
            self.reply(404, {"error": "Нет такого пути"})

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "Нет такого пути"})
        if self.headers.get_content_type() != "application/json" or self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self.reply(403, {"error":"Требуется локальный запрос JSON."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2*MAX_BYTES:
                raise ValueError("Ожидается JSON до 20 МБ.")
            data = json.loads(self.rfile.read(length))
            if length > 65536 and (not isinstance(data,dict) or "html" not in data):
                raise ValueError("Запрос без HTML должен быть не больше 64 КиБ.")
            result = self.server.predictor.predict(data)
        except RuntimeError as exc:
            return self.reply(503, {"error": str(exc)})
        except LookupError as exc:
            return self.reply(404, {"error": str(exc)})
        except ValueError as exc:
            return self.reply(400, {"error": str(exc)})
        self.reply(200, result)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    server.predictor = Predictor()
    lookup("1012505611")
    server.predictor.predict({"query": "1012505611", "monthly_net_rub": 60000})
    server.serve_forever()

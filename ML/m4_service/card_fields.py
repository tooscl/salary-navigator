"""Project-compatible fields derived from one public vacancy."""
import csv
from pathlib import Path
from utils.title_flags import military_flags
from utils.vacancy_labels import vacancy_labels
from .format_meta import pay_format
from .avito import direct_url


def region_for(city):
    with (Path(__file__).resolve().parents[2] / "utils/data/russian_cities.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["city"] == city]
    if len(rows) != 1:
        return ""
    name, kind = rows[0]["region"], rows[0]["region_type"]
    return {"г": name, "обл": name+" область", "край": name+" край", "Респ": "Республика "+name}.get(kind, "")


def _observed(raw):
    if (raw.get("state") != "DETAIL" or not raw.get("parameter_audit", {}).get("rendered_complete")
            or direct_url(raw["source_url"])[0] != raw["id"]):
        raise ValueError("Неполная карточка или неверный ID.")
    fields = {" ".join(f["name"].split()): " ".join(f["value"].split()) for f in raw["fields"]}
    row = dict(fields, title=raw["title"], location_observed=", ".join(raw.get("location_raw") or []),
               description=raw.get("description") or "",
               id=raw["id"], observed_at=raw["observed_at"])
    row.update(vacancy_labels(row))
    row.update(military_flags(row["title"]))
    row["region"] = region_for(row["city_resolved"])
    return row


# Explicit list from the shared CSV schema. Unknown fields, including new pay
# fields, are private by default. Keep the projector independent of CatBoost.
LIVE_FIELDS = frozenset("""
График|Занятость|Способ оформления|Количество рабочих часов в день|Частота выплат
Сфера деятельности компании|Что получают работники|Смены|Ассортимент|Опыт работы
В том числе для кандидатов|Медкнижка|Объект|Количество рабочих дней в неделю
Тип предприятия|Длительность вахты|Инструменты|Тип работ|Можно заканчивать в 17:00
Формат работы|Режим работы|Навык ремонта техники|Способ доставки|Тип организации
Где предстоит работать|Форма собственности организации|Специализация|Медицинское образование
Стажировка|Формат заведения|Цех|Кухня|Компания предоставляет|Категория водительских прав
Общение с клиентами|Стаж вождения|Уровень образования|Вид доставки|Статус самозанятости
Бренд автомобиля|Возраст автомобиля|Навык мелкого ремонта автомобиля|Автомобиль|С чем надо работать
Разряд|Техника|Возраст техники|Рабочее место|Модель продаж|Портфолио|Тип хозяйства
Знание английского языка|Тип продаж|Работа с материалами|Канал коммуникации|Пациенты
Оборудование|Тип клиентов|Категория|Отрасль права|Направление образования|Линия|Квалификация
Образование|Вид сварки|Уровень|Выезд на дом|С кем предстоит работать|Медицинская специализация
Бренд техники|Тип рекламы|Знание графических программ|Площадки|Грейд|Выезд к клиенту
Языки программирования|Категория прав тракториста-машиниста|Тип токарного станка|Учёная степень
id|observed_at|title|description|city_resolved|profession_resolved|region|military|location_observed
""".strip().replace("\n", "|").split("|"))


def convert_live(raw):
    """Send unprocessed text to the local container for its training-time cleanup."""
    row = _observed(raw)
    public = {k: v for k, v in row.items() if k in LIVE_FIELDS}
    return public | pay_format(raw.get("salary_raw") or "")

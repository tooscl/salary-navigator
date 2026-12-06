"""Правила извлечения признаков из описаний вахтовых и удалённых вакансий, версия 2.1.
Результат: предсказания по тексту объявления, не проверенные условия работы."""
import re, html, json, unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser

VERSION = "vahta-remote-2.1"
APPROACHES = ["A_naive", "B_context"]          # A_naive: ключевые слова без контекста (база для оценки прироста); B_context: рабочие правила
BASE_FEATURES = {
 "Вахта": ["vahta__is_vahta", "vahta__rotation_pattern", "vahta__shift_hours", "vahta__accommodation",
           "vahta__meals", "vahta__travel", "vahta__payment_frequency", "vahta__advance"],
 "Удалёнка": ["remote__work_mode", "remote__equipment", "remote__schedule_type",
              "remote__location_scope", "remote__pay_scheme", "remote__shift_hours"],
}
EXT_FEATURES = {"Вахта": ["vahta__income", "vahta__duration"], "Удалёнка": ["remote__income", "remote__role", "remote__geo_place"]}
FEATURES = {c: BASE_FEATURES[c] + EXT_FEATURES[c] for c in BASE_FEATURES}
ALL_FEATURES = [f for fs in FEATURES.values() for f in fs]
BOOLEAN_FEATURES = {"vahta__is_vahta", "vahta__advance"}
NUMERIC_FEATURES = {"vahta__shift_hours", "remote__shift_hours"}
ITEM_FEATURES = {"vahta__accommodation": "accommodation", "vahta__meals": "meals", "vahta__travel": "travel"}
DATA_FEATURES = {"vahta__income", "vahta__duration", "remote__income"}

# ---------- очистка текста и фрагменты ----------
class _TextParser(HTMLParser):
    def __init__(self): super().__init__(); self.parts = []; self.hidden = 0
    def handle_starttag(self, t, a):
        if t in {"script", "style"}: self.hidden += 1
        elif t in {"br", "p", "div", "li", "h1", "h2", "h3"}: self.parts.append("\n")
    def handle_endtag(self, t):
        if t in {"script", "style"}: self.hidden = max(0, self.hidden - 1)
        elif t in {"p", "div", "li", "h1", "h2", "h3"}: self.parts.append("\n")
    def handle_data(self, s):
        if not self.hidden: self.parts.append(s)

_HOMO = str.maketrans("ABCEHKMOPTXYabceopxy", "АВСЕНКМОРТХУавсеорху")

def clean_text(value):
    if value is None or (isinstance(value, float) and value != value): return ""
    text = unicodedata.normalize("NFKC", str(value)).replace("\\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    if re.search(r"</?[a-zA-Z][^>]*>", text):
        p = _TextParser(); p.feed(text); text = "".join(p.parts)
    text = html.unescape(text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    def fix(m):
        w = m.group()
        return w.translate(_HOMO) if re.search(r"[а-яА-ЯёЁ]", w) and re.search(r"[a-zA-Z]", w) else w
    text = re.sub(r"[a-zA-Zа-яА-ЯёЁ]+", fix, text)
    return re.sub(r"[ \t\f\v\u00a0]+", " ", text).strip()

def norm(s): return re.sub(r"[«»“”\"]", " ", s.lower().replace("ё", "е"))

@dataclass(frozen=True)
class Fragment:
    raw: str
    text: str
    header: str = ""

_BUL = " \t•▪●*-✅📋🔹🔸➡✔+#"
def fragments(clean):
    out, header = [], ""
    for line in clean.splitlines():
        line = line.strip(_BUL)
        if not line: continue
        if line.endswith(":") and len(line) < 140:
            out.append(Fragment(line.rstrip(":"), norm(line.rstrip(":")), header)); header = norm(line); continue
        line = re.sub(r"(?i)\b(руб|тыс|тр|р)\.(?=\s)", r"\1", line)
        for part in re.split(r";|(?<!\d)\.(?=\s|$)|[!?](?:\s+|$)", line):
            part = part.strip(_BUL)
            if part: out.append(Fragment(part, norm(part), header))
    return out

# ---------- условность, отрицание, агрегирование ----------
CONDITIONAL = re.compile(r"\b(?:возможн(?:о|а|ы|ен)\b|по\s+желанию|при\s+желании|по\s+согласованию|по\s+договоренности|после\s+испытательн\w*|через\s+\d+\s*(?:мес|недел)\w*|в\s+перспективе|периодически|минимальн\w*\s+оплат\w*)")
_NEG_BLOCK = re.compile(r"без\s+(?:задерж|опыт|проблем|посредник|штраф|комисси|оформлен|собеседован)\w*\s*(?:[а-я]+\s+){0,1}$")

def is_negated(text, m):
    left = text[max(0, m.start() - 45):m.start()]
    left = re.split(r"\b(?:но|а|зато|однако)\b", left)[-1]
    if re.search(r"не\s+(?:только|просто)\s+$", left): return False
    if _NEG_BLOCK.search(left): return False
    if re.search(r"(?:\bбез|\bне|\bнет|\bотсутствует|\bотсутствуют)\s+(?:[а-я]+\s+){0,2}$", left): return True
    right = text[m.end():m.end() + 60]
    return bool(re.match(r"\s*(?:[-,:]\s*)?(?:не\s+(?:нуж\w*|треб\w*|предусмотр\w*|предоставля\w*|возможн\w*)|отсутств\w*|нет\b)", right))

def is_conditional(text, m):
    left = re.split(r"[,(]", text[max(0, m.start() - 40):m.start()])[-1]
    right = re.split(r"[,()]|\s+(?:и|но|а|или)\s+", text[m.end():m.end() + 25])[0]
    return bool(CONDITIONAL.search(left + text[m.start():m.end()] + right))

def state_of(text, m):
    return "negative" if is_negated(text, m) else "conditional" if is_conditional(text, m) else "positive"

def make_result(value=None, status="not_stated", evidence=(), rules=(), candidates=(), negatives=(), ignored=()):
    return {"value": value, "status": status, "evidence": list(dict.fromkeys(evidence)),
            "rule_ids": list(dict.fromkeys(rules)), "candidates": sorted(set(candidates), key=str),
            "negated_values": sorted(set(negatives), key=str), "ignored": list(dict.fromkeys(ignored))}

def aggregate(hits, exclusive=(), mode="set", ignored=()):
    pos = {v for v, s, _, _ in hits if s == "positive"}
    neg = {v for v, s, _, _ in hits if s == "negative"}
    cond = {v for v, s, _, _ in hits if s == "conditional"}
    kw = dict(evidence=[e for _, _, e, _ in hits], rules=[r for _, _, _, r in hits],
              candidates=pos | cond, negatives=neg, ignored=ignored)
    if pos & neg or (cond - pos and not pos) or any(len(pos & set(g)) > 1 for g in exclusive):
        return make_result(status="ambiguous", **kw)
    if not pos:
        return make_result(status="explicit_negative" if neg else "not_stated", **kw)
    if mode == "one" and len(pos) != 1: return make_result(status="ambiguous", **kw)
    return make_result(" | ".join(sorted(map(str, pos))), "resolved", **kw)

def as_boolean(res):
    if res["status"] == "resolved": res["value"] = "yes"
    elif res["status"] == "explicit_negative": res["value"], res["status"] = "no", "resolved"
    return res

# ---------- словари категориальных признаков ----------
def _c(p): return re.compile(p)
CAT = {
 "vahta__is_vahta": {"yes": [_c(r"\bвахт(?!ер|овк)\w*|ротационн\w*\s+(?:метод|график)")]},
 "vahta__payment_frequency": {
   "daily": [_c(r"ежедневн\w*|кажд\w+\s+(?:день|смен\w*)|по\s+окончани\w*\s+смен\w*|в\s+конце\s+(?:каждой\s+)?смен\w*")],
   "weekly": [_c(r"еженедельн\w*|кажд\w+\s+недел\w*|раз\s+в\s+недел\w*")],
   "twice_month": [_c(r"(?:2|два|дважды)\s*(?:раза?)?\s+в\s+месяц|аванс\w*\s+и\s+(?:зарплат|расчет|окончательн)\w*|\b\d{1,2}\s*(?:и|,)\s*\d{1,2}\s+числ[ао]")],
   "monthly": [_c(r"(?<!\d\s)(?<!два\s)\bраз\s+в\s+месяц|ежемесячн\w*\s+(?:выплат|оплат|зарплат)\w*|(?:зарплат|выплат|оплат)\w*\s+ежемесячно")],
   "other": [_c(r"(?:по\s+окончани|после\s+окончани|по\s+завершени|в\s+конце|в\s+крайний\s+день|за\s+день\s+до\s+окончани)\w*\s+(?:\w+\s+){0,2}вахт\w*|расчет\w*\s+(?:сразу\s+)?(?:после|по\s+окончани\w*)\s+вахт\w*|(?:3|три)\s+раза\s+в\s+месяц|раз\s+в\s+(?:2|две)\s+недел\w*|кажд\w+\s+(?:2|две)\s+недел\w*")]},
 "vahta__advance": {"yes": [_c(r"\bаванс\w*")]},
 "remote__work_mode": {
   "full_remote": [_c(r"\bудаленн\w*|удаленк\w*|работ\w*\s+(?:на\s+дому|из\s+дома)|из\s+дома|дистанционн\w*|\bremote\b|\bhome\s*office\b|домашн\w*\s+офис\w*")],
   "hybrid": [_c(r"гибридн\w*|частично\s+удаленн\w*|смешанн\w*\s+формат\w*|(?:1|2|3|4|один|два|три|четыре)\s*(?:дн\w+|дня)\s+(?:в\s+неделю\s+)?(?:из\s+дома|удаленно|в\s+офисе)")],
   "onsite_required": [_c(r"только\s+в\s+офисе|работ\w*\s+(?:только\s+)?в\s+офисе|очн\w*\s+формат\w*|офисн\w*\s+формат\w*|без\s+удаленк\w*|удаленк\w*\s+не\s+(?:предусмотр|возможн)\w*|не\s+удаленн\w*")]},
 "remote__schedule_type": {
   "flexible": [_c(r"свободн\w*\s+(?:график|расписание)\w*|гибк\w*\s+(?:график|расписание|начало)\w*|график\s+(?:свободный|гибкий|на\s+ваш\s+выбор)|(?:сам\w*|самостоятельно)\s+(?:выбира|планир|определя|регулиру)\w*\s+(?:\w+\s+){0,2}(?:график|врем|нагрузк|расписан)\w*|в\s+удобное\s+(?:для\s+вас\s+)?врем\w*|расписание\s+согласовыва\w*|согласовать\s+индивидуально|в\s+свободное\s+врем\w*|решаешь\s+сам|решаете\s+сами|сам\s+решаешь|свой\s+график|сам\w*\s+договарива\w*\s+(?:\w+\s+){0,3}врем\w*|согласовать\s+(?:\w+\s+)?график")],
   "fixed_hours": [_c(r"(?<![\d:/.])(?:с\s+)?(\d{1,2})[:.](\d{2})\s*(?:до|по|-)\s*(\d{1,2})[:.](\d{2})(?![\d:/.])"),
                   _c(r"\bс\s+(\d{1,2})\s+до\s+(\d{1,2})(?![\d:.]|\s*(?:лет|год|час|%|руб|тыс|чел|мин))"),
                   _c(r"(?<![\d/])[5-7]\s*/\s*[0-2](?![\d/])|\bпн\s*-\s*пт\b|по\s+будням|пятидневк\w*|\bс\s+понедельника\s+по\s+пятницу")],
   "shift_pattern": [_c(r"сменн\w*\s+график\w*|посменн\w*|(?<![\d/])[1-4]\s*/\s*[1-4](?![\d/])|сутки\s+через")]},
 "remote__location_scope": {
   "any_location": [_c(r"из\s+любого\s+(?:города|региона|места|уголка)|(?:в|из)\s+любой\s+(?:точк|страны|регион)\w*|в\s+любом\s+(?:городе|регионе)|без\s+привязки\s+к\s+(?:региону|городу|офису|месту)|откуда\s+угодно|где\s+угодно|вне\s+зависимости\s+от\s+(?:региона|места|города)|из\s+любого\s+удобного\s+места|любой\s+регион")],
   "restricted": [_c(r"только\s+(?:для\s+)?(?:жителей|граждан|резидентов)|гражданств\w*\s+(?:рф|россии)|(?:для\s+)?граждан\w*\s+(?:рф|россии)|проживани\w*\s+(?:в|на\s+территории)\s+(?:рф|россии|москв|спб|санкт)\w*|регистраци\w*\s+(?:в|на\s+территории)\s+(?:рф|москв|санкт)\w*|(?:обязательно\s+)?проживающ\w*\s+в\s+\w+|для\s+кандидатов\s+из\s+\w+|из\s+\w+\s+федеральн\w*\s+округ\w*|из\s+[а-я\-]+(?:ой|ей)\s+област\w*|(?:администратор|менеджер|специалист|юрист|бухгалтер|оператор)\w*\s+из\s+[а-я\-]+(?:\s+[а-я\-]+)?|в\s+городе\s+[а-я\-]+|проживани\w*\s+в\s+(?!общежит|хостел|вагон|гостиниц|квартир|отел|номер|комфорт|благоустро)[а-я\-]{4,}")]},
 "remote__pay_scheme": {
   "fixed_salary": [_c(r"\bоклад\w*|фиксированн\w*\s+(?:оплат|ставк|зарплат|част|выплат)\w*|гарантированн\w*\s+(?:оплат|зарплат|выплат|минимум)\w*|фиксированн\w*\s+\d|оплат\w*\s*-?\s*(?:от\s+)?\d[\d\s]*\s*(?:₽|руб\w*)\s+(?:за|в)\s+месяц")],
   "piecework": [_c(r"сдельн\w*|оплат\w*\s+(?:\w+\s+)?за\s+(?:каждый|каждое|каждую|выполненн\w*|результат|объем|единиц)\w*|за\s+(?:каждый|каждое|каждую|каждого|первого|одного|проведенн\w*|выполненн\w*|обработанн\w*|привлеченн\w*|просчитанн\w*)\s+(?:\w+\s+){0,1}(?:заказ|звонок|проект|диалог|отчет|единиц|заявк|анкет|задани|клиент|занят|тендер|лид|обращени|сотрудник|доставк|контакт)\w*|за\s+количеств\w*\s+доставок|количеств\w*\s+(?:\w+\s+){0,2}(?:занят|заказ|доставок|сделок)\w*|за\s+каждого\s+пришедш\w*|после\s+каждой\s+выполненн\w*\s+работ\w*|по\s+этапам|за\s+обработанн\w*\s+обращени\w*|руб\w*\s+(?:/\s*)?км\b|собранн\w*\s+позици\w*|исключительно\s+за\s+результат")],
   "commission": [_c(r"процент\w*\s+(?:от|с)\s+(?:\w+\s+){0,2}(?:продаж|выручк|сделк|оборот|заказ|прибыл|контракт|счет|тариф|подключ|марж|стоимост)\w*|(?<!\d)%\s+(?:от|с)\s+(?:\w+\s+){0,2}(?:продаж|выручк|сделк|оборот|заказ|прибыл|счет|тариф|подключ|платеж|марж|стоимост)\w*|доход\w*\s+с\s+(?:\w+\s+){0,2}(?:клиент|продаж)\w*|\d+\s*%\s+(?:\w+\s+)?(?:от|с)\s+(?:\w+\s+){0,2}(?:продаж|выручк|сделок|сделк|оборот|заказ|прибыл|счет|контракт|тариф|подключ|марж|стоимост)\w*|комисси\w*|бонус\w*\s+за\s+продаж\w*|процентн\w*\s+(?:систем|вознагражд)\w*|\d+\s*%\s+прибыл\w*|доход\w*\s+за\s+рекомендаци\w*|премия\s+\d[\d\s]*₽?\s*за\s+каждого\s+клиента")],
   "hourly": [_c(r"почасов\w*|оплат\w*\s+за\s+час\b|\d+\s*(?:руб\w*|₽|[рp]\b)\s*(?:/|в|за)\s*час\b|ставк\w*\s+за\s+час|фиксированн\w*\s+часов\w*\s+ставк\w*")]},
}
NAIVE_CAT_OVERRIDE = {
 "vahta__is_vahta": {"yes": [_c(r"вахт")]},
 "remote__work_mode": {"full_remote": [_c(r"удален|дистанц|из\s+дома|на\s+дому|remote|home\s*office|домашн\w*\s+офис")],
                       "hybrid": [_c(r"гибрид|частично\s+удален")]},
}
PAY_GATE = _c(r"плат(?:им|ит|ят)|выплат|оплат|зарплат|заработн|расчет|аванс|получк|\bзп\b|з/п")
PAY_SKIP = _c(r"не\s+подойд|не\s+подходит|если\s+(?:вам|вы)\s+(?:нужен|нужна|нужно|ждете|ищете|хотите|боитесь|бросаете)")
CONTACT_WORDS = _c(r"звонит|пишит|на\s+связи|отклик|позвонить|свяжемся|звонок|перезвон")
EXCLUSIVE = {"remote__work_mode": [("full_remote", "hybrid", "onsite_required")]}
REMOTE_PROCESS = _c(r"собеседован|интервью|трудоустр|оформлен|подписан|документ|отклик|созвон|видеосвяз|кандидат|подключ|регистрац|активаци|анкет|проверк|безопасност|\bсб\b|осмотр|заселен|стартов\w*\s+обучени")
REMOTE_TRAINING = _c(r"обучени|стажиров|адаптац|тренинг|вводн")
REMOTE_NOISE = _c(r"удаленност|удаленн\w*\s+(?:от\s|склад|объект|локаци|территори|филиал|точк|район|подраздел|магазин|населенн|участ|мест[аоы]|регион\w*(?!\s+росси))|выходя\s+из\s+дома|корпоративн\w*\s+транспорт")
WINDOW_PREFIX = _c(r"(?:в\s+промежуток|в\s+промежутк\w*|в\s+интервал\w*|окно\s+доступности|не\s+ранее|в\s+период)\W+(?:\w+\W+){0,2}$")
COND_AS_POSITIVE = {("vahta__advance", "yes"), ("remote__schedule_type", "flexible"), ("remote__location_scope", "any_location")}

def hours_ok(m):
    nums = [int(g) for g in m.groups() if g and g.isdigit()]
    if len(nums) == 4: a, b = nums[0], nums[2]
    elif len(nums) == 2: a, b = nums
    else: return True
    return 0 <= a <= 24 and 0 <= b <= 24 and a != b

# ---------- ротация, часы смены ----------
def rotation_hits(text, naive=False):
    found = []
    if naive:
        for m in re.finditer(r"(?<![\d/])(\d{1,3})\s*[/хx]\s*(\d{1,3})(?![\d/])", text): found.append((m, f"{int(m[1])}/{int(m[2])}"))
        return found
    ctx = bool(re.search(r"вахт|ротац|график|смен|дн(?:я|ей|и)\b|сут|мес", text))
    strong = bool(re.search(r"вахт|ротац|дн\w*|сут\w*", text))
    for m in re.finditer(r"(?<![\d/.,:])(\d{1,3})\s*(?:дн\w*|сут\w*)?\s*(/|\\|х|x|×|на|через)\s*(\d{1,3})(?![\d/.,:]\d)(?!\s*(?:т\b|тыс|к\b|%|руб|₽|р\b|лет|чел|шт|час))", text):
        a, sep, b = int(m[1]), m[2], int(m[3])
        if sep in ("на", "через") and not ctx: continue
        if re.match(r"\s*/\s*\d", text[m.end():]) or re.search(r"\d\s*/\s*$", text[max(0, m.start()-4):m.start()]): continue
        if not (7 <= a <= 120 and 7 <= b <= 120): continue
        if (a, b) in ((24, 7), (7, 24)): continue
        if a <= 24 and b <= 24:
            after_graph = bool(re.search(r"график\w*\s*(?:работы)?\s*:?\s*$", text[max(0, m.start()-25):m.start()]))
            if not strong and not after_graph: continue
            if a == b == 12 and not strong: continue
        found.append((m, f"{a}/{b}"))
    for m in re.finditer(r"(?<![\d.,])(\d{1,2}(?:[.,]\d)?)\s*мес\w*\s*(?:работы\s*)?(/|через|на|х|x)\s*(\d{1,2}(?:[.,]\d)?)\s*(?:мес\w*)?|(?<![\d/.,])(\d{1,2})\s*/\s*(\d{1,2})\s*мес\w*", text):
        a = m[1] or m[4]; b = m[3] or m[5]
        if a and b: found.append((m, f"{round(float(a.replace(',', '.'))*30)}/{round(float(b.replace(',', '.'))*30)}"))
    for m in re.finditer(r"\bмесяц\s+через\s+месяц", text): found.append((m, "30/30"))
    for m in re.finditer(r"(\d)\s*недел\w*\s+через\s+(\d)\s*недел\w*", text): found.append((m, f"{int(m[1])*7}/{int(m[2])*7}"))
    return found

def extract_rotation(frags, naive=False):
    hits = []
    for f in frags:
        for m, value in rotation_hits(f.text, naive):
            hits.append((value, "positive" if naive else state_of(f.text, m), f.raw, "rotation"))
    return aggregate(hits)

SHIFT_PATTERNS = [
 r"смен\w*\s*(?:по|длительностью|продолжительностью|до|[-:]|не\s+менее|от)?\s*(\d{1,2}(?:[,.]\d+)?)\s*(?:час\w*|ч\b)",
 r"\b(\d{1,2}(?:[,.]\d+)?)\s*[- ]?часов\w*\s+(?:смен|рабоч|график)\w*",
 r"рабоч\w*\s+(?:день|дн\w*|смен\w*)\s*(?:[-:]|по|до)?\s*(\d{1,2}(?:[,.]\d+)?)\s*(?:час\w*|ч\b)",
 r"\bпо\s+(\d{1,2}(?:[,.]\d+)?)\s*(?:час\w*|ч\b)(?!\s+в\s+(?:недел|месяц|сутки))",
 r"\(\s*(\d{1,2})\s*ч\s*\)",
 r"(?<![\d/])[5-7]\s*/\s*[0-2]\s*(?:,|по|-)?\s*(\d{1,2})\s*(?:час\w*|ч\b)",
]
SHIFT_RANGE = re.compile(r"смен\w*\s*(?:по|-|:)?\s*(\d{1,2})\s*-\s*(\d{1,2})\s*час")
def extract_shift_hours(frags, naive=False):
    hits = []
    for f in frags:
        pats = [r"\b(\d{1,2}(?:[,.]\d+)?)\s*час\w*"] if naive else SHIFT_PATTERNS
        for p in pats:
            for m in re.finditer(p, f.text):
                v = float(m[1].replace(",", "."))
                if not 2 <= v <= 24: continue
                if not naive:
                    left = f.text[max(0, m.start(1)-16):m.start(1)]; right = f.text[m.end():m.end()+12]
                    if re.search(r"(?:обед\w*|перерыв\w*)\s*[-:]?\s*(?:по\s+)?$", left) or re.match(r"\s*(?:на\s+)?(?:обед|перерыв)", right): continue
                hits.append((v, "positive" if naive else state_of(f.text, m), f.raw, "shift_hours"))
        if not naive:
            for m in SHIFT_RANGE.finditer(f.text):
                for g in (m[1], m[2]): hits.append((float(g), "positive", f.raw, "shift_range"))
    res = aggregate(hits, mode="one")
    if res["status"] == "resolved": res["value"] = float(res["value"])
    return res

def extract_categories_A(text, feature):
    t = norm(text); hits = []
    spec = NAIVE_CAT_OVERRIDE.get(feature, CAT[feature])
    for value, pats in spec.items():
        for p in pats:
            for m in p.finditer(t):
                if value == "fixed_hours" and not hours_ok(m): continue
                hits.append((value, "positive", m.group(), "naive."+value))
    return hits

def extract_categories_B(frags, feature):
    hits, ignored = [], []
    for f in frags:
        if feature == "vahta__payment_frequency" and not PAY_GATE.search(f.text + " " + f.header): continue
        if feature == "remote__pay_scheme" and PAY_SKIP.search(f.text): ignored.append("contrast: "+f.raw); continue
        local = []
        for value, pats in CAT[feature].items():
            for p in pats:
                for m in p.finditer(f.text):
                    if value == "fixed_hours" and (not hours_ok(m) or WINDOW_PREFIX.search(f.text[max(0, m.start()-35):m.start()]) or CONTACT_WORDS.search(f.text)): continue
                    if feature == "vahta__payment_frequency" and value in ("daily", "weekly"):
                        near = f.text[max(0, m.start()-40):m.end()+20]
                        if re.search(r"аванс|суточн", near + " " + f.header): continue
                    if feature == "remote__work_mode":
                        around = f.text[max(0, m.start()-25):m.end()+25]
                        if REMOTE_NOISE.search(around): ignored.append("noise: "+f.raw); continue
                        title_like = bool(re.match(r"удаленн\w*\s+(?:сотрудник|специалист|менеджер|оператор|вакан|работ|формат|занятост)", f.text[m.start():]) or re.search(r"работ\w*\s+$", f.text[max(0, m.start()-12):m.start()]) or re.match(r"(?:полностью|100\s*%)", f.text[max(0, m.start()-12):m.start()].strip()))
                        if value == "full_remote" and not title_like and REMOTE_PROCESS.search(f.text): ignored.append("process: "+f.raw); continue
                    if feature == "vahta__is_vahta":
                        neg = re.search(r"(?:\bбез|\bне|\bнет)\s+$", f.text[max(0, m.start()-8):m.start()]) or re.match(r"вахт(?:а|ы|у|ой)\s+не\s+(?:предусмотр|нужн|треб)", f.text[m.start():m.end()+25])
                        st = "negative" if neg else ("conditional" if is_conditional(f.text, m) else "positive")
                    else: st = state_of(f.text, m)
                    if st == "conditional" and (feature, value) in COND_AS_POSITIVE: st = "positive"
                    v_out = "training_only" if (feature == "remote__work_mode" and value == "full_remote" and st == "positive" and REMOTE_TRAINING.search(f.text[max(0, m.start()-30):m.end()+30])) else value
                    local.append((v_out, st, f.raw, "ctx."+v_out))
        if feature == "remote__schedule_type":
            for m, _ in rotation_hits(f.text):
                local.append(("shift_pattern", state_of(f.text, m), f.raw, "ctx.rotation_formula"))
        if feature == "remote__work_mode" and any(v == "hybrid" for v, _, _, _ in local):
            local = [h for h in local if h[0] != "full_remote"]
        hits.extend(local)
    if feature == "remote__work_mode" and any(v == "full_remote" and s == "positive" for v, s, _, _ in hits):
        hits = [h for h in hits if h[0] != "training_only"]
    return hits, ignored

# ---------- оборудование (удалёнка) ----------
EQ_COMP = _c(r"(?<![а-я])(?:компьютер\w*|ноутбук\w*|\bпк\b)")
EQ_INET = _c(r"(?<![а-я])интернет(?!\s*-\s*(?!соединен|канал|подключ))\w*|подключени\w*\s+к\s+сети")
EQ_SKILL = _c(r"владени|навык|знани|умени|опыт\s+работы|пользовател|уверенн\w*\s+польз|работ\w*\s+с\s+(?:пк|компьютер)|на\s+компьютере")
EQ_EMP = _c(r"(?:предоставля\w*|предоставим|выда\w*|выдадим|дадим|даем|даём|обеспечива\w*|обеспечим|корпоративн\w*)\s+(?:\w+\s+){0,3}(?:(?:ноутбук|компьютер|оборудован|техник|гарнитур|телефон(?!и))\w*|пк\b)|рабоч\w*\s+(?:ноутбук|компьютер|телефон(?!и))\w*|(?:ноутбук|компьютер|оборудование|техника|телефон)\s+(?:для\s+работы\s+)?(?:от\s+компании|предоставля\w*|выдает\w*|выдается)|если\s+(?:вам\s+)?(?:(?:нужн\w*|необходим\w*)\s+техник\w*|техник\w*\s+(?:нужн|необходим)\w*)[^.]{0,40}(?:предостав|выда|обеспеч)\w*")
EQ_INET_Q = _c(r"(?:стабильн\w*|высокоскоростн\w*|свой|собственн\w*|личн\w*|хорош\w*|наличие|доступ\w*\s+(?:в|к))\s+(?:\w+\s+){0,1}$")

def extract_equipment(frags):
    hits = []
    for f in frags:
        t = f.text
        for m in EQ_EMP.finditer(t): hits.append(("employer_provided", state_of(t, m), f.raw, "eq.employer"))
        emp_spans = [(m.start(), m.end()) for m in EQ_EMP.finditer(t)]
        skill = bool(EQ_SKILL.search(t)); has_dev = False; comp = []
        for m in EQ_COMP.finditer(t):
            if any(s <= m.start() < e for s, e in emp_spans): continue
            if skill and EQ_SKILL.search(t[max(0, m.start()-40):m.end()+10]): continue
            has_dev = True; comp.append(state_of(t, m))
        if comp:
            st = "negative" if "negative" in comp else ("conditional" if "conditional" in comp and "positive" not in comp else "positive")
            hits.append(("own_computer", st, f.raw, "eq.own_computer"))
        for m in EQ_INET.finditer(t):
            if re.search(r"в\s+интернете|через\s+интернет|по\s+интернет", t[max(0, m.start()-12):m.end()+3]): continue
            if any(s <= m.start() < e for s, e in emp_spans): continue
            q = bool(EQ_INET_Q.search(t[max(0, m.start()-30):m.start()]))
            if q or has_dev or re.search(r"смартфон|телефон|гарнитур", t):
                hits.append(("own_internet", state_of(t, m), f.raw, "eq.own_internet"))
    return aggregate(hits)

# ---------- жильё, питание, проезд: кто платит ----------
ITEM_PATTERNS = {
 "accommodation": _c(r"проживани\w*|общежити\w*|жиль[еяю]\w*|койко\w*|вагон-?дом\w*|вагончик\w*|гостиниц\w*|хостел\w*|квартир\w*|размещени\w*|поселим|заселим|общаг\w*"),
 "meals": _c(r"(?<!продуктов\s)(?<!общественного\s)(?<!организации\s)питани\w*|кормим|обед(?!енн)\w*|завтрак\w*|ужин\w*|\b3\s*-?\s*х?\s*разов\w*|трехразов\w*|столов\w*"),
 "travel": _c(r"проезд\w*|(?<!военный\s)(?<!военного\s)билет\w*|трансфер\w*|бесплатн\w*\s+рейс\w*|перелет\w*|переезд\w*|доезд\w*|довоз\w*|развозк\w*|(?:оплат|компенс)\w*\s+(?:(?!платн)\w+\s+){0,2}дорог\w*|дорог\w*\s+(?:до|из)\s|доставк\w*\s+до\s+(?:места|объект)\w*|вахтов\w*\s+автобус\w*|\bтакси\b"),
}
CUE_NONE = _c(r"\bбез\s+(?:питани|проживани|проезд|жиль|оплат)\w*|\bне\s+(?:предоставля|обеспечива|оплачива|предусмотр|включ|компенсир)\w*|\bнет\s+(?:питани|проживани)\w*|самостоятельн\w*\s+(?:оплач|снима|найт|наход|добира|питаете|питани)\w*|\bсами\s+(?:снима|добира|питаетесь)\w*|\bсвоими\s+силами")
CUE_WORKER = _c(r"за\s+(?:свой|ваш|собственный|сотрудник\w*|работник\w*)\s+счет|за\s+счет\s+(?:сотрудник|работник|рабоч)\w*|удерж\w*|вычет\w*|вычита\w*|из\s+(?:заработн\w*\s+плат\w*|зарплат\w*|оклад\w*)|\bплатн\w*|за\s+плату|оплачива\w*\s+(?:сам\w*|сотрудник\w*|работник\w*)|\d+\s*(?:руб\w*|₽|р\b)\s*(?:/|в|за)\s*(?:сут\w*|день|месяц|мес\w*)")
CUE_DISC = _c(r"частичн\w*|скидк\w*|50\s*%|субсид\w*|софинанс\w*|доплат\w*|лимит\w*|\bдо\s+\d[\d\s]*(?:₽|руб\w*|тр\b|т\.?\s*р)(?!\s*(?:за\s+(?:\d+\s*)?(?:смен|вахт|месяц|день|сут|час)|в\s+(?:месяц|день|сутки|час)|/))")
CUE_FULL = _c(r"полн\w+\s+пакет\w*\s+компенсац\w*|оплата\s+(?:проезда|проживания|питания)|полностью\s+(?:компенс|оплач|оплат)\w*|(?:компенс|оплат)\w*\s+полностью|полная\s+оплата")
CUE_COMP = _c(r"компенс\w*|возмещ\w*|оплат\w*\s+по\s+чек\w*")
CUE_EMP = _c(r"бесплатн\w*|безвозмездн\w*|за\s+счет\s+(?:средств\s+)?(?:компани\w*|работодател\w*|предприяти\w*|организаци\w*|заказчик\w*|нашего?|нас\b|фирм\w*)|за\s+наш\s+счет|оплачива\w*|оплат(?:им|ит|ят)\b|покупаем|купим|приобретаем|оплата\s+(?:компани|работодател)\w*|\b100\s*%|не\s+тратите\s+деньги")
CUE_PROV = _c(r"предоставля\w*|обеспечива\w*|обеспечим|выда\w*|организу\w*|организова\w*|предоставим|предлага\w*|включен\w*|имеется|\bесть\b|гарантир\w*|кормим|поселим|заселим|размещаем")
CUE_EMP_STRONG = _c(r"бесплатн\w*|без\s+(?:\w+\s+){0,2}(?:вычет|удержани)\w*|никаких\s+вычет\w*|не\s+тратите\s+деньги|за\s+наш\s+счет|за\s+счет\s+(?:средств\s+)?(?:компани|работодател|организаци|предприяти)\w*")
LOCAL_TRANSFER = _c(r"(?:трансфер|такси|автобус|развозк\w*)\s+(?:до|от)\s+(?:склад|производств|завод|хостел|общежити|места\s+работ|объект|смен|работ)|корпоративн\w*\s+(?:автобус|развозк|транспорт)|такси\s+при\s+заселени|транспорт\s+от\s+места\s+проживани|служебн\w*\s+транспорт")
EMP_REMOVE = _c(r"(?:без|никаких|нет|не\s+будет)\s+(?:\w+\s+){0,2}(?:вычет|удержани)\w*(?:\s+из\s+(?:заработн\w*\s+плат\w*|зарплат\w*|оклад\w*))?|(?:вычет|удержани)\w*\s+(?:нет|отсутствуют)|не\s+(?:вычита|удержива)\w*")

def payer_cue(clause):
    override = bool(EMP_REMOVE.search(clause)); t = EMP_REMOVE.sub(" ", clause)
    if CUE_NONE.search(t): return "not_provided"
    if CUE_WORKER.search(t): return "paid_by_worker_or_deduction"
    if CUE_DISC.search(t): return "discount_or_partial"
    if CUE_FULL.search(t): return "free_or_employer_paid"
    if CUE_COMP.search(t): return "compensation_terms_unspecified"
    for m in CUE_EMP.finditer(t):
        if re.search(r"\bне\s+(?:\w+\s+)?$", t[max(0, m.start()-14):m.start()]): return "not_provided"
        return "free_or_employer_paid"
    if override: return "free_or_employer_paid"
    if CUE_PROV.search(t): return "provided_terms_unspecified"
    return None

def extract_item_A(text, item):
    t = norm(text); m = ITEM_PATTERNS[item].search(t)
    if not m: return make_result()
    return make_result(payer_cue(t) or "mentioned_terms_unclear", "resolved", evidence=[m.group()], rules=["naive.item_global_cue"])

def extract_item_B(frags, item):
    hits = []; pat = ITEM_PATTERNS[item]
    for f in frags:
        clauses = [c.strip() for c in re.split(r"\s*[,|]\s*|\s+-\s+", f.text) if c.strip()]
        if item == "travel": clauses = [c for c in clauses if not LOCAL_TRANSFER.search(c)]
        label = [None] * len(clauses); pending = []
        for i, c in enumerate(clauses):
            m = pat.search(c); cue = payer_cue(c)
            if m and item == "meals" and re.search(r"продукт\w*[^,;.]{0,40}питани", c): continue
            if m and cue == "provided_terms_unspecified": cue = None
            if m:
                if cue is None: pending.append(i)
                else:
                    label[i] = cue
                    if cue == "free_or_employer_paid" and CUE_EMP_STRONG.search(c):
                        for j in pending: label[j] = cue
                        pending = []
            elif cue == "free_or_employer_paid" and pending and CUE_EMP_STRONG.search(c):
                for j in pending: label[j] = cue
                pending = []
        header_free = bool(f.header) and CUE_EMP_STRONG.search(f.header) and not CUE_NONE.search(f.header)
        for i in range(len(clauses) - 1):
            if label[i] in ("compensation_terms_unspecified", "free_or_employer_paid") and not pat.search(clauses[i+1]) and payer_cue(clauses[i+1]) == "discount_or_partial" and CUE_COMP.search(clauses[i]):
                label[i] = "discount_or_partial"
        for i in pending: label[i] = "free_or_employer_paid" if header_free else "provided_terms_unspecified"
        for i, c in enumerate(clauses):
            if label[i]:
                st = "conditional" if CONDITIONAL.search(c) else "positive"
                hits.append((label[i], st, f.raw, "payer."+label[i]))
    labels = {v for v, s, _, _ in hits if s == "positive"}
    if len(labels) > 1: labels.discard("provided_terms_unspecified")
    hits = [h for h in hits if h[0] in labels or h[1] != "positive"]
    return aggregate(hits, mode="one")

# ---------- доход, длительность вахты, роль, место ----------
_NUM = r"(\d{1,3}(?:[ ]\d{3})+|\d{1,3}(?:\.\d{3})+|\d+(?:[.,]\d+)?)"
MONEY = re.compile(r"(?<![\d.,/:])" + _NUM + r"(?:\s*(?:-|до)\s*" + _NUM + r")?\s*(₽|руб\w*|[рp]\b|тр\b|тыс\w*|т\.\s*р\w*|т\s*руб\w*|k\b|к\b|(?=\s*[/\\]\s*(?:смен|час|день|сутки|мес)|\s+за\s+(?:вахт|смен|месяц|день|час)\w*))")
def _to_num(s):
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s): return float(s.replace(".", ""))
    return float(s.replace(" ", "").replace(",", "."))
RIGHT_UNITS = [
 ("per_km", re.compile(r"^\s*(?:/|за)?\s*км\b")),
 ("per_hour", re.compile(r"^\s*(?:на\s+руки\s*)?(?:[/\\]|в|за)\s*час")),
 ("per_shift", re.compile(r"^\s*(?:на\s+руки\s*)?(?:/|в|за|на)?\s*(?:одну\s+|каждую\s+|1\s+)?смен")),
 ("per_day", re.compile(r"^\s*(?:на\s+руки\s*)?(?:[/\\]|в|за)\s*(?:день|сутки|сут\b|дн)")),
 ("per_month", re.compile(r"^\s*(?:на\s+руки\s*)?(?:[/\\]|в|за)\s*(?:первый\s+)?мес|^\s*[-–]?\s*ежемесячн")),
 ("per_trip", re.compile(r"^\s*(?:на\s+руки\s+)?(?:/\s*)?(?:за\s+)?(?:вахт|заезд|рейс)")),
 ("per_unit", re.compile(r"^\s*(?:/|за)\s*(?:каждого|клиент|заказ|звонок|единиц|сделк|лид|занят|тендер|проект)")),
]
LEFT_TRIP = re.compile(r"за\s+(?:месяц\s+)?вахт\w*\s*(?:\d+\s*(?:смен|дн)\w*)?\s*:?\s*$|за\s+\d+\s*(?:смен|дн)\w*\s*(?:вахт\w*)?\s*:?\s*$")
OTHER_PAY = re.compile(r"компенс|аванс|лимит|подъем|суточн|премия|премии|бонус|штраф|залог|депозит|вычет|стоимость|взнос|за\s+проживани|за\s+питани|друг|рекомендац|приглаш|было|раньше|ранее|стипенд|обучени|перевахт|продлени|единовремен|на\s+старте|надбавк|самый\s+высок")
LEFT_UNITS = [
 ("per_hour", re.compile(r"(?:за|в|/)\s*час\w*\W{0,12}(?:от\W+|до\W+)?$|почасов\w*\W{0,12}(?:от\W+|до\W+)?$")),
 ("per_day", re.compile(r"ежедневн\w*[^.]{0,18}$")),
 ("per_shift", re.compile(r"(?:за|в|/)\s*(?:одну\s+|каждую\s+)?смен\w*[^.]{0,18}$|(?:ставк\w*|оплат\w*)\s+смен\w*\W{0,10}(?:от\W+|до\W+)?$")),
 ("per_day", re.compile(r"(?:за|в|/)\s*(?:день|сутки|сут\b)\W{0,12}(?:от\W+|до\W+)?$")),
 ("per_month", re.compile(r"(?:за|в|/)\s*месяц\w*\W{0,12}(?:от\W+|до\W+)?$|ежемесячн\w*\W{0,12}(?:от\W+|до\W+)?$")),
 ("per_trip", re.compile(r"за\s+(?:месяц\s+)?(?:вахт|заезд|рейс)\w*\W{0,12}(?:от\W+|до\W+)?$")),
 ("per_unit", re.compile(r"за\s+(?:каждого|каждый|каждую|первого)\s[^.]{0,60}$")),
]
PERIOD_LEFT = re.compile(r"за\s+(?:вахт\w*\s+(?:продолжительностью\s+)?)?(\d+)\s*(смен|дн|недел)\w*\W{0,6}(?:от\W+|до\W+)?$|(?:^|[\s(])(\d+)\s*(смен|дн|недел)\w*\W{0,6}(?:от\W+|до\W+)?$")
PERIOD_RIGHT = re.compile(r"^\s*(?:/|за)\s*(\d+)\s*(смен|дн|недел)")

def extract_income(frags):
    data, evid, ignored = [], [], []
    for f in frags:
        t = f.text
        for m in MONEY.finditer(t):
            lo = _to_num(m[1]); hi = _to_num(m[2]) if m[2] else None
            cur = m[3]
            if cur.startswith(("тыс", "т.", "т ", "k", "к", "тр")) and lo < 1000: lo *= 1000; hi = hi * 1000 if hi else hi
            left = t[max(0, m.start()-34):m.start()].split(",")[-1]
            right = re.sub(r"^\s*(?:руб\w*|[рp]\b|₽)?[\s.]*", " ", t[m.end():m.end()+60])
            if OTHER_PAY.search(left) or OTHER_PAY.search(right.split("(")[0][:24]) or re.search(r"(?:друг|приглаш|рекоменд|привед)", right[:45]) or re.search(r"=\s*$", t[max(0, m.start()-4):m.start()]):
                ignored.append("other_payment: " + f.raw); continue
            unit = next((u for u, p in RIGHT_UNITS if p.match(right)), None)
            lt = t[max(0, m.start()-44):m.start()]
            period = None
            pr = PERIOD_RIGHT.match(right) or PERIOD_LEFT.search(lt)
            if pr:
                unit = "per_period"
                period = f"{pr.group(1) or pr.group(3)} {pr.group(2) or pr.group(4)}" if pr.re is PERIOD_LEFT else f"{pr[1]} {pr[2]}"
            if unit is None and LEFT_TRIP.search(t[max(0, m.start()-34):m.start()]): unit = "per_trip"
            if unit is None: unit = next((u for u, p in LEFT_UNITS if p.search(lt)), None)
            if unit is None: unit = "per_month" if re.search(r"оклад\w*\s*(?:от|до)?\s*$", left) else "unspecified"
            if unit not in ("per_km", "per_unit") and max(lo, hi or 0) < 100: continue
            if unit == "per_unit" and lo < 5: continue
            pref = t[max(0, m.start()-5):m.start()]
            kind = "from" if re.search(r"от\s*$", pref) else "up_to" if re.search(r"до\s*$", pref) else "exact"
            if hi is not None: kind = "range"
            amt = {"unit": unit, "min": lo if kind != "up_to" else None, "max": hi if hi else (lo if kind in ("up_to", "exact") else None), "kind": kind}
            if amt["min"] is None and kind == "exact": amt["min"] = lo
            amt["text"] = f.raw[:120]
            if period: amt["period"] = period
            if amt not in data: data.append(amt); evid.append(f.raw)
    if not data: return make_result(ignored=ignored, evidence=[])
    res = make_result(" | ".join(sorted({d["unit"] for d in data})), "resolved", evidence=evid, rules=["income"], ignored=ignored)
    res["data"] = data; return res

DUR_RE = re.compile(r"(\d{1,3}(?:\s*(?:/|,|-|или|до)\s*\d{1,3})*)\s*(?:и\s+более\s+)?(смен\w*|дн\w*)")
DUR_RE2 = re.compile(r"смен\w*\s+на\s+вахте\W{0,3}(\d{1,3}(?:\s*(?:/|,|или)\s*\d{1,3})*)")
DUR_BAD_AFTER = re.compile(r"^\s*(?:в\s+месяц|в\s+неделю|отпуск|выходн|отдых|испытательн|календарн|работы\s*/\s*отдых|в\s+рейс)")
DUR_BAD_BEFORE = re.compile(r"(?:отпуск|выходн|испытательн|срок\s+выплат|задержк)\w*\s*(?:\w+\s+){0,2}$")
def extract_duration(frags):
    found = {"shifts": [], "days": []}; evid = []
    doc_vahta = any("вахт" in f.text or "вахт" in f.header for f in frags)
    for f in frags:
        t = f.text
        if not doc_vahta: break
        has_v = "вахт" in t or "вахт" in f.header
        rot = rotation_hits(t)
        for m in DUR_RE2.finditer(t):
            found["shifts"] += [int(x) for x in re.findall(r"\d+", m[1]) if 5 <= int(x) <= 365]; evid.append(f.raw)
        for m in DUR_RE.finditer(t):
            nums = [int(x) for x in re.findall(r"\d+", m[1])]
            if not has_v and not (len(nums) >= 2 or re.search(r"(?:на|от|минимум)\s+$", t[max(0, m.start()-9):m.start()])): continue
            right = t[m.end():m.end()+22]
            if DUR_BAD_AFTER.match(right) or DUR_BAD_BEFORE.search(t[max(0, m.start()-26):m.start()]): continue
            if rot and len(nums) == 2 and re.search(r"/", m[1]) and any(m.start() <= r.start() < m.end() for r, _ in rot): continue
            if "/" in m[1] and len(nums) == 2 and m[2].startswith("дн") and 7 <= nums[0] <= 120 and 7 <= nums[1] <= 120 and rot: continue
            nums = [n for n in nums if 5 <= n <= 365]
            if not nums: continue
            unit = "shifts" if m[2].startswith("смен") else "days"
            found[unit] += nums; evid.append(f.raw)
    data = [{"unit": u, "min": min(v), "max": max(v), "values": sorted(set(v))} for u, v in found.items() if v]
    if not data: return make_result()
    res = make_result(" | ".join((f"{d['min']}" if d["min"] == d["max"] else f"{d['min']}-{d['max']}") + f" {d['unit']}" for d in data), "resolved", evidence=evid, rules=["duration"])
    res["data"] = data; return res

ROLE_PATTERNS = {
 "sales": re.compile(r"(?<!без\s)продаж|\bsales\b|торгов\w*\s+представител|\bb2b\b|менеджер\w*\s+по\s+(?:работе\s+с\s+клиент|развитию)|продавец|привлечени\w*\s+клиент"),
 "call_center": re.compile(r"колл-?\s?центр|контакт-?\s?центр|контактн\w*\s+центр|клиентск\w*\s+поддержк|специалист\w*\s+(?:клиентск\w*\s+)?поддержк|\bcall\s*-?\s*cent|горяч\w*\s+лини|оператор\w*\s+(?:чат|поддержк|call|колл|на\s+телефон|входящ)|служб\w*\s+поддержки|входящ\w*\s+(?:звонк|обращени)|исходящ\w*\s+звонк|(?<!без\s)холодн\w*\s+звонк"),
 "recruiting": re.compile(r"рекрутер|рекрутинг|подбор\w*\s+персонал|специалист\w*\s+по\s+подбору|\bhr\b|\bрекрут"),
}
def extract_role(frags, title=None):
    t_title = norm(clean_text(title)) if title else ""
    head = " ".join(f.text for f in frags[:6])[:400]
    hits = []
    for role, p in ROLE_PATTERNS.items():
        if t_title and p.search(t_title): hits.append((role, "positive", t_title, "role.title"))
    if not hits:
        for role, p in ROLE_PATTERNS.items():
            m = p.search(head)
            if m: hits.append((role, "positive", m.group(), "role.head"))
    if not hits: return make_result()
    return aggregate(hits)

PLACE_PATTERNS = [
 re.compile(r"из\s+([а-я\-]+(?:ой|ей)\s+област\w*)"),
 re.compile(r"в\s+городе\s+([а-я\-]+)"),
 re.compile(r"(?:администратор|менеджер|специалист|юрист|бухгалтер|оператор)\w*\s+из\s+([а-я\-]+(?:\s+[а-я\-]+)?)"),
 re.compile(r"проживани\w*\s+в\s+((?!общежит|хостел|вагон|гостиниц|квартир|отел|номер|комфорт|благоустро)[а-я\-]{4,})"),
 re.compile(r"для\s+кандидатов\s+из\s+([а-я\-]+(?:\s+[а-я\-]+){0,2})"),
 re.compile(r"проживающ\w*\s+(?:в|на)\s+([а-я\-]+(?:\s+[а-я\-]+){0,2})"),
 re.compile(r"(?:только\s+)?(?:для\s+)?жител\w+\s+([а-я\-]+(?:\s+[а-я\-]+){0,1})"),
 re.compile(r"из\s+([а-я\-]+\s+федеральн\w*\s+округ\w*)"),
 re.compile(r"(?:работа|работать|трудоустройство)\s+(?:только\s+)?(?:в|из)\s+(москв\w*|санкт-петербург\w*|спб|екатеринбург\w*|[а-я\-]+(?:ск|цк)\w*)(?=\s|,|\.|$)"),
]
def extract_geo_place(frags):
    hits = []
    for f in frags:
        for p in PLACE_PATTERNS:
            for m in p.finditer(f.text):
                place = re.sub(r"\s+(?:и|или|на|для|с|по|в)$", "", m[1]).strip()
                if place in {"любого", "любой", "любом", "россии", "рф", "удаленно"} or len(place) < 3: continue
                hits.append((place, state_of(f.text, m), f.raw, "geo"))
    return aggregate(hits)

# ---------- единая точка входа ----------
def extract_base_feature(frags, text, feature, approach):
    naive = approach == "A_naive"
    if feature == "vahta__rotation_pattern": return extract_rotation(frags, naive)
    if feature in NUMERIC_FEATURES: return extract_shift_hours(frags, naive)
    if feature in ITEM_FEATURES:
        return extract_item_A(text, ITEM_FEATURES[feature]) if naive else extract_item_B(frags, ITEM_FEATURES[feature])
    if feature == "remote__equipment" and not naive: return extract_equipment(frags)
    if naive:
        if feature == "remote__equipment":
            t = norm(text); return aggregate([("own_computer", "positive", m.group(), "naive") for m in EQ_COMP.finditer(t)])
        res = aggregate(extract_categories_A(text, feature), exclusive=EXCLUSIVE.get(feature, ()))
    else:
        hits, ignored = extract_categories_B(frags, feature)
        res = aggregate(hits, exclusive=EXCLUSIVE.get(feature, ()), ignored=ignored)
    return as_boolean(res) if feature in BOOLEAN_FEATURES else res

def extract_feature(frags, text, feature, approach, title=None):
    if feature in ("vahta__income", "remote__income"): return extract_income(frags)
    if feature == "vahta__duration": return extract_duration(frags)
    if feature == "remote__role": return extract_role(frags, title)
    if feature == "remote__geo_place": return extract_geo_place(frags)
    return extract_base_feature(frags, text, feature, approach)

def extract_description(description, cohort=None, approach="B_context", title=None):
    """Вход: текст вакансии (и заголовок). Выход: {признак: {value, status, evidence, candidates, ...}}."""
    if approach not in APPROACHES: raise ValueError("Unknown approach: " + str(approach))
    if cohort is not None and cohort not in FEATURES: raise ValueError("Unknown cohort: " + str(cohort))
    clean = clean_text(description)
    t_clean = clean_text(title) if isinstance(title, str) else ""
    if t_clean: clean = t_clean + "\n" + clean
    frags = fragments(clean)
    feats = ALL_FEATURES if cohort is None else FEATURES[cohort]
    return {f: extract_feature(frags, clean, f, approach, title) for f in feats}

PRIORITY = {"Вахта": ["per_month", "per_shift", "per_day", "per_trip", "per_period", "per_hour", "unspecified"],
            "Удалёнка": ["per_month", "per_hour", "per_day", "per_shift", "per_period", "per_unit", "per_km", "unspecified"]}
def primary_income(res, cohort):
    data = res.get("data") or []
    for u in PRIORITY[cohort]:
        for d in data:
            if d["unit"] == u: return d
    return None

def flatten(results, prefix, cohort=None):
    """Плоская строка для таблицы: значение, статус, цитата, кандидаты (+ JSON для дохода и длительности)."""
    row = {}
    for f, r in results.items():
        b = f"{prefix}__{f}"
        row[b] = r["value"]; row[b + "__status"] = r["status"]
        row[b + "__evidence"] = " || ".join(r["evidence"]) or None
        row[b + "__candidates"] = " | ".join(map(str, r["candidates"])) or None
        if f in DATA_FEATURES: row[b + "__data"] = json.dumps(r.get("data"), ensure_ascii=False) if r.get("data") else None
        if f.endswith("__income") and cohort:
            p = primary_income(r, cohort)
            row[b + "__primary_unit"] = p["unit"] if p else None
            row[b + "__primary_min"] = p["min"] if p else None
            row[b + "__primary_max"] = p["max"] if p else None
    return row

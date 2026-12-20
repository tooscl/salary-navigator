"""Read a single public Avito job page. No browser profile or external worker."""
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
from threading import Lock
from time import monotonic
from urllib.parse import urljoin, urlsplit, quote
import json
import re
import ssl
from lxml import etree
from pathlib import Path
import tempfile

MAX_BYTES = 10 * 1024 * 1024
LOCK = Lock()
CACHE = {}
BLOCKED = "Авито ограничило доступ или запросило проверку. Загрузите сохранённую страницу HTML."
UNAVAILABLE = "Вакансия удалена, закрыта или недоступна."
INCOMPLETE = "Не удалось прочитать поля вакансии в HTML. Сохраните открытую карточку в браузере и загрузите файл."


def direct_url(value):
    url = urlsplit(value.strip())
    match = re.fullmatch(r"/(?:[\w.-]+/)?vakansii/[\w.%-]+_([0-9]{1,20})/?",url.path)
    if (url.scheme != "https" or url.netloc not in ("www.avito.ru","avito.ru","m.avito.ru")
            or not match or ".." in url.path or re.search(r"%2f|%5c|%2e",url.path,re.I)
            or len(url.path)>2048):
        raise ValueError("Нужна прямая HTTPS-ссылка на вакансию Авито.")
    return match[1], f"https://{url.netloc}{quote(url.path.rstrip('/'),safe='/%')}"


def download(value):
    key, url = direct_url(value)
    deadline = monotonic()+24
    for _ in range(4):
        target = urlsplit(url)
        conn = HTTPSConnection(target.hostname, timeout=10)
        try:
            conn.request("GET",target.path,headers={"Accept":"text/html","Accept-Language":"ru-RU,ru;q=0.9",
                                                   "Accept-Encoding":"identity","User-Agent":"SalaryNavigator/5.0"})
            response = conn.getresponse()
            if response.status in (403,429,401):
                raise RuntimeError(f"HTTP {response.status}. {BLOCKED}")
            if response.status in (404,410):
                raise LookupError(UNAVAILABLE)
            if response.status in (301,302,303,307,308):
                location = response.getheader("Location","")
                if not location or re.search(r"captcha|blocked|challenge",location,re.I):
                    raise RuntimeError(BLOCKED)
                redirected, url = direct_url(urljoin(url,location))
                if redirected != key:
                    raise RuntimeError("При перенаправлении изменился ID карточки.")
                continue
            if response.status != 200:
                raise RuntimeError(f"Авито вернуло HTTP {response.status}. Загрузите сохранённую страницу HTML.")
            if response.headers.get_content_type() != "text/html":
                raise RuntimeError(INCOMPLETE)
            data = bytearray()
            while monotonic()<deadline:
                chunk = response.read1(65536)
                if not chunk:
                    return bytes(data),url
                data.extend(chunk)
                if len(data)>MAX_BYTES:
                    raise RuntimeError("HTML превышает 10 МБ.")
            raise TimeoutError()
        except ssl.SSLError as exc:
            raise RuntimeError("Не удалось проверить защищённое соединение с Авито.") from exc
        except TimeoutError as exc:
            raise RuntimeError("Истекло время ожидания ответа Авито. Используйте импорт DOM.") from exc
        except (ConnectionResetError, ConnectionAbortedError) as exc:
            raise RuntimeError("Соединение прервано до загрузки страницы. Причина неизвестна. Используйте импорт DOM.") from exc
        except (OSError,HTTPException) as exc:
            raise RuntimeError("Нет ответа Авито. Проверьте сеть Docker или загрузите HTML.") from exc
        finally:
            conn.close()
    raise RuntimeError("Слишком много перенаправлений Авито.")


def live(value):
    key,url = direct_url(value)
    with LOCK:
        now = monotonic()
        if key in CACHE and now-CACHE[key][0]<3600:
            return CACHE[key][1]
        try:
            html,final_url = download(url)
            card = parse(html, final_url)
        except (ValueError,RuntimeError,LookupError) as exc:
            record_failure(key,exc)
            raise
        if len(CACHE)>=64:
            CACHE.pop(next(iter(CACHE)))
        CACHE[key]=(now,card)
        return card


def record_failure(key, error):
    path = Path(tempfile.gettempdir()) / "failures.json"
    try:
        events = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        events.append(dict(id=key,error=str(error),at=datetime.now(timezone.utc).isoformat()))
        path.write_text(json.dumps(events,ensure_ascii=False),encoding="utf-8")
    except (OSError,ValueError,AttributeError):
        print("Could not write failures.json",flush=True)


def visible_text(node):
    """Preserve line boundaries for parameter rows without running JavaScript."""
    chunks = []
    for action, element in etree.iterwalk(node,events=("start","end")):
        if action=="start":
            if element.tag in ("br","p","li","div","tr","h2","h3","section"):
                chunks.append("\n")
            if element.text:
                chunks.append(element.text)
        elif element is not node:
            if element.tag in ("li","p","div","tr","h2","h3","section"):
                chunks.append("\n")
            if element.tail:
                chunks.append(element.tail)
    return "\n".join(filter(None,(" ".join(line.split()) for line in "".join(chunks).splitlines())))


def parse(data, expected_url=None):
    """Parse static HTML or a locally saved page. All external resources stay disabled."""
    from .card_fields import convert_live
    if not data or len(data)>MAX_BYTES:
        raise ValueError("Нужна непустая страница HTML размером до 10 МБ.")
    parser = etree.HTMLParser(encoding="utf-8",no_network=True,remove_comments=True,huge_tree=False)
    try:
        doc = etree.fromstring(data,parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError(INCOMPLETE) from exc
    if doc is None:
        raise ValueError(INCOMPLETE)
    if doc.xpath('//iframe[contains(@src,"captcha")]'):
        raise RuntimeError(BLOCKED)
    for el in doc.xpath('//style|//script|//noscript|//template|//svg|//*[@hidden or @aria-hidden="true" or @style]'):
        if el.tag in ("style","script","noscript","template","svg") or "hidden" in el.attrib or el.get("aria-hidden")=="true" or re.search(r"(display\s*:\s*none|visibility\s*:\s*hidden)",el.get("style",""),re.I):
            parent=el.getparent()
            if parent is not None:
                parent.remove(el)
    text = " ".join(doc.itertext())
    if re.search(r"доступ (?:ограничен|заблокирован)|проблема с IP|подтвердите.{0,30}(?:человек|робот)|проверка безопасности|слишком много запросов|captcha|капча|too many requests",text,re.I):
        raise RuntimeError(BLOCKED)
    if re.search(r"объявление (?:закрыто|снято с публикации|удалено|больше недоступно)",text,re.I):
        raise LookupError(UNAVAILABLE)

    def nodes(marker):
        return doc.xpath('//*[@data-marker=$marker]',marker="item-view/"+marker)

    def field(marker):
        return next((visible_text(n) for n in nodes(marker) if visible_text(n)),"")

    title=field("title-info")
    description=field("item-description")
    if not title or not description:
        raise ValueError(INCOMPLETE)
    ids = set()
    for link in doc.xpath('//link[@rel="canonical"]/@href | //meta[@property="og:url"]/@content'):
        ids.add(direct_url(urljoin("https://www.avito.ru",link))[0])
    marked = re.search(r"\d{1,20}",field("item-id"))
    if marked:
        ids.add(marked[0])
    if not ids:
        raise ValueError("Не найден ID в самой карточке. Откройте полную страницу вакансии.")
    if expected_url:
        ids.add(direct_url(expected_url)[0])
    if len(ids)!=1:
        raise ValueError("Не удалось подтвердить ID. Проверьте ссылку и файл вакансии.")
    key=ids.pop()
    address=field("item-address") or field("address") or field("location")
    if not address:
        for h in doc.xpath("//h2|//h3"):
            if visible_text(h)=="Расположение":
                block=h.getnext()
                if block is not None and block.tag not in ("h1","h2","h3") and not block.xpath('descendant-or-self::*[@data-marker="item-view/item-description" or @data-marker="item-view/item-params"]'):
                    for button in block.xpath('.//button|.//*[@role="button"]|.//*[starts-with(@data-marker,"item-map")]'):
                        button.getparent().remove(button)
                    address=visible_text(block)
                break
    fields={}
    for section in nodes("item-params"):
        if any(re.match(r"^(?:ещ[её]|показать|раскрыть)\b",visible_text(button),re.I)
               for button in section.xpath('.//button|.//*[@role="button"]')):
            raise ValueError("Раскройте параметры на странице Авито и сохраните HTML заново.")
        # A site's parameter labels and values can be adjacent inline elements.
        for label in section.xpath(".//span|.//strong|.//dt"):
            if (label.text or "").rstrip().endswith(":"):
                label.tail = " " + (label.tail or "")
        lines=visible_text(section).splitlines()
        for i,line in enumerate(lines):
            pair=re.split(r":\s+|:(?=$)",line,maxsplit=1)
            if len(pair)!=2:
                continue
            name,value=pair
            if not value and i+1<len(lines):
                value=lines[i+1]
            if name and value:
                if name in fields and fields[name]!=value:
                    raise ValueError("В карточке противоречивые параметры.")
                fields[name]=value
    if not fields or not fields.keys() & {"График","Занятость","Опыт работы","Формат работы","Способ оформления"}:
        raise ValueError(INCOMPLETE)
    from .offer import net_offer
    price = field("item-price-container") or field("item-price")
    card = convert_live(dict(state="DETAIL",id=key,source_url=expected_url or f"https://www.avito.ru/vakansii/job_{key}",
                             observed_at=datetime.now(timezone.utc).isoformat(),title=title,description=description,
                             salary_raw=price,
                             parameter_audit={"rendered_complete":True},location_raw=[address] if address else [],
                             fields=[dict(name=k,value=v) for k,v in fields.items()]))
    card["net_offer"] = net_offer(price)
    return card

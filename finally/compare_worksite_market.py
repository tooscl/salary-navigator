"""Audit workplace and route of closed offers, then compare frozen market fixtures."""

import argparse
import json
from pathlib import Path
import re

import pandas as pd

import market_classifier as market
from market_reference import DRIVER, Q, legacy_quantiles, status
from retrain_clean_market import prepare, summarize
from rules_source.kostya_rules import clean_description, normalize_fragment


MAJOR_CITIES = {
    "Москва": r"москв(?:а|е|у|ы)|зеленоград\w*|внуково",
    "Санкт-Петербург": r"(?:санкт[ -]?)?петербург\w*|спб|питер\w*|шушар\w*|красное село|колпино|пушкин(?!ск)\b|парголово",
    "Екатеринбург": r"екатеринбург\w*|екб",
}
SUBURBS = {
    "Томилино": r"томилин[оеа]",
    "Чехов": r"чехов(?:е|а)?",
    "Вешки": r"вешк(?:и|ах)",
    "Балашиха": r"балаших[аеуи]",
    "Люберцы": r"люберц(?:ы|ах|ев)",
    "Котельники": r"котельник(?:и|ах|ов)",
    "Видное": r"видн(?:ое|ом|ого)",
    "Всеволожск": r"всеволожск\w*",
    "Кудрово": r"кудров[ое]",
    "Мурино": r"мурин[ое]",
    "Янино-1": r"янино(?:[ -]1)?",
    "Рассколово": r"рассколов[ое]",
    "Верхняя Пышма": r"верхн(?:яя|ей|юю) пышм[аеуы]",
}
PLACE = re.compile(r"\b(?:место\s+(?:работы|объекта|склада)|локация|территориально|"
                   r"адрес(?:\s+(?:работы|объекта|склада))?|"
                   r"база\s+и\s+стоянка|расположение\s+автобазы|"
                   r"(?:авто)?база\s+(?:находится|расположена)|(?:работа(?:ть)?|склад|объект)\s+"
                   r"(?:(?:предстоит|находится|расположен\w*)\s+)?(?:в\s+|на\s+))\s*[:–—-]?\s*", re.I)
LOCAL_CONTEXT = re.compile(r"\b(?:склад\w*|магазин\w*|объект\w*|гипермаркет\w*|работ\w*|производств\w*)"
                           r"[^.!?\n]{0,35}\b(?:в|на)\s+", re.I)
NON_SITE = re.compile(r"\b(?:собеседован\w*|офис\w*|отдел\s+кадров|трансфер\w*|развозк\w*|"
                      r"маршрут\w*|переезд\w*|пропис\w*|регистрац\w*|патент\w*|по\s+желанию)\b", re.I)
ADDRESS = re.compile(r"\b(?:ул\.|улиц\w*|проспект\w*|пр-т|пр\.|наб\.|набережн\w*|шоссе|ш\.|проезд\w*|"
                     r"переул\w*|бульвар\w*|б-р|мкр\.|микрорайон\w*|квартал\w*)[\s,]+[^;\n]{0,65}\d", re.I)
ROUTE_LONG = re.compile(r"\b(?:межгород\w*|междугород\w*|межрегион\w*|дальн(?:ие|их|его|ими)\s+рейс\w*|"
                        r"длинн(?:ые|ых|ом|ыми)\s+рейс\w*|по\s+россии|по\s+уральскому\s+региону)\b|"
                        r"\b(?:москва\s*[-–—]\s*(?:китай|спб|санкт[- ]петербург)|"
                        r"(?:спб|санкт[- ]петербург)\s*[-–—]\s*москва)\b|"
                        r"\bкуда\s+вез[её]м\b[^.\n]*\b(?:великий\s+новгород|псков)\b", re.I)
ROUTE_LOCAL = re.compile(r"\b(?:городск\w+\s+(?:рейс\w*|маршрут\w*|доставк\w*)|"
                         r"в\s+пределах\s+города|по\s+городу|внутри\s+города|"
                         r"по\s+(?:(?:г\.|городу|сетевым\s+магазинам)\s+)?"
                         rf"(?:{'|'.join(MAJOR_CITIES.values())})|"
                         rf"(?:достав\w*|клиент\w*)[^.!?\n]{{0,100}}\bв\s+г\.\s*(?:{'|'.join(MAJOR_CITIES.values())}))\b", re.I)
ROUTE_REGIONAL = re.compile(r"\b(?:и\s+(?:по\s+)?(?:области|[мm][оo]|[лl][оo]|регионам|"
                            r"(?:московской|ленинградской|свердловской)\s+области)|"
                            r"пригород\w*|по\s+(?:московской|ленинградской|свердловской)\s+области|"
                            r"москва\s*[-–—]\s*(?:балашиха|котельники|люберцы|химки))\b", re.I)
OTHER_DRIVER = re.compile(r"\b(?:помощник\s+водителя|перронн\w*\s+техник\w*|терминальн\w*\s+тягач\w*)\b", re.I)


def job_lines(description):
    return [normalize_fragment(line).strip() for line in re.split(
        r"\n+|(?<=[!?])\s+(?=[А-ЯA-Z])|(?<!\b[а-яА-Яa-zA-Z]\.)(?<=\.)\s+(?=[А-ЯA-Z])",
        clean_description(description),
    ) if line.strip()]


def gazetteer(cities):
    places = {name: re.escape(normalize_fragment(name)) for name in cities if len(name) >= 4}
    places.update(MAJOR_CITIES | SUBURBS)
    for name in ("Шушары", "Красное Село", "Колпино", "Парголово", "Зеленоград", "Внуково"):
        places.pop(name, None)
    return {name: re.compile(rf"(?<![\w-])(?:{alias})(?![\w-])", re.I) for name, alias in places.items()}


def named_places(text, places):
    text = re.split(r"\b\d+\s*км\s+от\b", text, maxsplit=1)[0]
    found = {name for name, pattern in places.items() if any(
        not re.match(r"\s+район\w*\b", text[match.end():]) for match in pattern.finditer(text)
    )}
    if "Москва" in found and found & {"Томилино", "Чехов", "Вешки", "Балашиха", "Люберцы", "Котельники", "Видное"}:
        found.discard("Москва")
    return found


def route_kind(title, lines):
    if OTHER_DRIVER.search(title):
        return "other_duties", title
    long = []
    local = []
    regional = []
    for line in [title, *lines]:
        actual = re.split(r"\b(?:опыт|требования|требуется опыт|например)\b", line, maxsplit=1)[0]
        long_match = ROUTE_LONG.search(actual)
        if long_match and not re.search(r"\b(?:без|нет)\s+(?:дальн\w*\s+|длинн\w*\s+)?$", actual[:long_match.start()]):
            long.append(actual)
        if ROUTE_LOCAL.search(actual):
            (regional if ROUTE_REGIONAL.search(actual) else local).append(actual)
        elif ROUTE_REGIONAL.search(actual) and re.search(r"достав|перевоз|рейс|маршрут", actual):
            regional.append(actual)
    if long and (local or regional):
        return "mixed_routes", " / ".join([long[0], (local or regional)[0]])
    if long:
        return "intercity", long[0]
    if regional:
        return "city_and_region", regional[0]
    if local:
        return "city", local[0]
    return "unknown", ""


def worksite(card, title, lines, places, route, route_evidence):
    explicit = []
    for i, line in enumerate(lines):
        for match in PLACE.finditer(line):
            if NON_SITE.search(line[:match.start()]):
                continue
            text = line[match.end():].strip()
            if not text and i + 1 < len(lines):
                text = lines[i + 1]
            text = re.split(r"[;!?]|\b(?:смен\w*|график|развозк\w*|собеседован\w*|трансфер\w*|из\s+москвы)\b", text)[0][:130]
            hits = named_places(text, places)
            if hits:
                explicit.append((hits, line))
    if not explicit and card.ref_profession != DRIVER:
        match = LOCAL_CONTEXT.search(title)
        if match:
            hits = named_places(title[match.end():], places)
            if hits:
                explicit.append((hits, title))
    if route == "city":
        hits = named_places(route_evidence, places)
        if len(hits) == 1:
            explicit.append((hits, route_evidence))
    if explicit:
        resolved = set().union(*(matches for matches, _ in explicit))
        if len(resolved) == 1:
            return next(iter(resolved)), "explicit_worksite_or_city_route", explicit[0][1]
        return "", "conflicting_worksites", " / ".join(evidence for _, evidence in explicit)
    address = normalize_fragment(card.location_observed)
    street_and_house = re.split(r"(?:\bот\s+|\bдо\s+)?\d+\s*(?:[-–]\s*\d+\s*)?мин\b", address, maxsplit=1)[0]
    # Proximity to a metro station alone does not supply a street number.
    street_and_house = re.sub(r"\b\d+(?:-я|-й)?\s+линия\b[^,]*", "", street_and_house)
    street = ADDRESS.search(street_and_house)
    if street:
        # The city and region precede the first street fragment in saved addresses.
        hits = named_places(street_and_house[:street.start()].rsplit(",", 1)[0], places)
        if len(hits) == 1:
            return next(iter(hits)), "specific_card_address", address
    return "", "unknown_worksite", ""


def audit(expanded, raw, cities=None):
    cards = expanded.merge(raw, on=market.KEY, validate="one_to_one")
    if len(cards) != len(expanded):
        raise ValueError("Source vacancy cards are missing from the audit")
    places = gazetteer(cards.ref_city.unique() if cities is None else cities)
    records = []
    for card in cards.itertuples():
        title = normalize_fragment(card.title)
        lines = job_lines(card.description)
        route, route_evidence = route_kind(title, lines) if card.ref_profession == DRIVER else ("", "")
        city, site_source, site_evidence = worksite(card, title, lines, places, route, route_evidence)
        records.append(dict(source=card.source, id=card.id, group=card.group, title=card.title,
                            mode=card.mode, city_old=card.ref_city, city_worksite=city,
                            profession=card.ref_profession, monthly_net_rub=card.monthly_net_rub,
                            route=route, route_evidence=route_evidence, site_source=site_source,
                            site_evidence=site_evidence[:400]))
    return pd.DataFrame(records)


def bands_for(cases, pool, use_routes, min_driver_groups=1):
    eligible = pool.loc[pool["mode"].eq("regular") & pool.city_worksite.ne("")]
    records = []
    for row in cases.itertuples():
        by_profession = eligible.loc[eligible.profession.eq(row.profession)]
        by_driver_route = use_routes and row.profession == DRIVER
        if by_driver_route:
            by_profession = by_profession.loc[by_profession.route.eq(row.route_kind)]
        local = by_profession.loc[by_profession.city_worksite.eq(row.city)]
        use_local = local.group.nunique() >= (min_driver_groups if by_driver_route else 1)
        rows = local if use_local else by_profession
        if rows.empty:
            raise ValueError(f"No observed workplace or route reference for {row.city}, {row.profession}")
        weights = 1 / rows.groupby("group").group.transform("size").to_numpy()
        quantiles = legacy_quantiles([(rows.monthly_net_rub.to_numpy(), weights / weights.sum())])
        records.append(dict(zip(Q, quantiles)) | dict(groups=rows.group.nunique(), local_groups=local.group.nunique(),
                                                      n=len(rows), scope="city" if use_local else "all_cities_same_role_and_route"))
    return pd.DataFrame(records, index=cases.index)


def run(args):
    calibration, train, holdout = prepare(args)
    expanded = pd.concat([calibration, train.loc[train.closed]], ignore_index=True)
    if len(expanded) != 895 or expanded.duplicated(market.KEY).any() or set(expanded.group) & set(holdout.group):
        raise ValueError("Calibration and held-out groups overlap")
    raw = market.read(args.raw, usecols=market.KEY + ["title", "description", "location_observed"], keep_default_na=False)
    reviewed = audit(expanded, raw)
    args.out.mkdir(exist_ok=True)
    reviewed.to_json(args.out / "worksite_audit.json", orient="records", force_ascii=False, indent=2)
    if args.audit_only:
        return
    fixtures = pd.DataFrame(json.loads(args.fixture.read_text(encoding="utf-8")))
    old = pd.DataFrame(json.loads(args.baseline.read_text(encoding="utf-8")))
    keys = market.KEY + ["expected_status", "monthly_net_rub"]
    previous = ["local_expanded_ref_p25", "local_expanded_ref_p75", "local_expanded_status"]
    cases = fixtures.merge(old[keys + previous], on=keys, validate="one_to_one")
    if not (len(cases) == len(old) == len(fixtures) == 108):
        raise ValueError("The test must match the previous 108 fixtures")
    cases["route_kind"] = [route_kind("", job_lines(text))[0] if job == DRIVER else ""
                           for job, text in zip(cases.profession, cases.description)]
    if not cases.loc[cases.profession.eq(DRIVER), "route_kind"].eq("city").all():
        raise ValueError("The frozen synthetic driver listings specify city deliveries")
    for name, by_route in (("worksite", False), ("worksite_route", True)):
        bands = bands_for(cases, reviewed, by_route)
        cases[f"{name}_status"] = status(cases.join(bands))
        cases = cases.join(bands.add_prefix(f"{name}_"))
    sensitivity = bands_for(cases, reviewed, True, min_driver_groups=3)
    cases["worksite_route_min3_status"] = status(cases.join(sensitivity))
    cases = cases.join(sensitivity.add_prefix("worksite_route_min3_"))
    drivers = cases.loc[cases.profession.eq(DRIVER), ["city", "profession", "route_kind"]].drop_duplicates().reset_index(drop=True)
    driver_bands = pd.concat([drivers, drivers.assign(route_kind="intercity")], ignore_index=True)
    driver_bands = driver_bands.join(bands_for(driver_bands, reviewed, True))
    methods = ["local_expanded_status", "worksite_status", "worksite_route_status", "worksite_route_min3_status"]
    output = dict(synthetic=summarize(cases, methods, "expected_status"),
                  predicted_above={method: int(cases[method].eq("above").sum()) for method in methods},
                  site_sources=reviewed.site_source.value_counts().to_dict(),
                  moved=int((reviewed.city_worksite.ne("") & reviewed.city_worksite.ne(reviewed.city_old)).sum()),
                  route_counts=reviewed.loc[reviewed.profession.eq(DRIVER) & reviewed["mode"].eq("regular"),
                                            "route"].value_counts().to_dict(),
                  driver_bands=driver_bands.to_dict(orient="records"),
                  profiles=cases[["city", "profession", "reference_p75_rub", *previous[:2],
                                  *[col for col in cases if col.startswith("worksite_") and not col.endswith("_status")]]]
                  .drop_duplicates().to_dict(orient="records"))
    cases.to_json(args.out / "synthetic_comparison.json", orient="records", force_ascii=False, indent=2)
    (args.out / "summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "profiles"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "cohort", "roles", "clean", "fixture", "baseline", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

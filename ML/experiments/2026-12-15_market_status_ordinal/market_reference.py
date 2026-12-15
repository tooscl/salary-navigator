"""Shared calibration and salary distances for the market classifiers."""

import numpy as np
import pandas as pd


LEVELS = (.25, .50, .75)
Q = ["ref_p25", "ref_p50", "ref_p75"]
DISTANCE_COLUMNS = ["salary_minus_p25_rub", "salary_minus_p75_rub"]
CALIBRATION_COLUMNS = ["segment", "mode", "ref_profession", "ref_city", "reference_group", "target_value"]
WORKSITE_CALIBRATION_COLUMNS = CALIBRATION_COLUMNS + ["route_kind"]
REFINED_CALIBRATION_COLUMNS = WORKSITE_CALIBRATION_COLUMNS + ["vehicle_owner"]
DRIVER = "Водитель грузового транспорта"
FIELDS = {
    "regular": [(), ("mode",), ("mode", "ref_profession"), ("mode", "ref_profession", "ref_city")],
    "rotation": [(), ("ref_profession",), ("ref_profession", "ref_city")],
    "remote": [(), ("ref_profession",)],
}


def legacy_pools(frame, fields):
    """Original calibration strata with equal total weight per employer group."""
    result = {}
    for names in fields:
        groups = frame.groupby(list(names), sort=False) if names else [((), frame)]
        for values, rows in groups:
            values = values if isinstance(values, tuple) else (values,)
            count = rows.reference_group.nunique()
            if any(value == "" for value in values) or (names and count < 8):
                continue
            weights = 1 / rows.groupby("reference_group").reference_group.transform("size").to_numpy()
            result[names, values] = count, rows.target_value.to_numpy(), weights / weights.sum()
    return result


def legacy_quantiles(parts):
    values = np.concatenate([values for values, _ in parts])
    weights = np.concatenate([weight for _, weight in parts])
    order = np.argsort(values, kind="stable")
    ordered_weights = weights[order]
    result = []
    for q in LEVELS:
        cutoff = q * ordered_weights.sum()
        index = np.searchsorted(np.cumsum(ordered_weights), cutoff)
        result.append(values[order[index]])
    return result


class LegacyReference:
    def __init__(self, tune):
        self.pools = {seg: legacy_pools(tune.loc[tune.segment.eq(seg)], fields)
                      for seg, fields in FIELDS.items()}
        self.cache = {}

    def bands(self, rows):
        predictions = []
        fields = ["segment", "mode", "ref_profession", "ref_city"]
        for segment, mode, profession, city in rows[fields].itertuples(index=False, name=None):
            cache_key = segment, mode, profession, city
            if cache_key not in self.cache:
                row = dict(zip(fields, cache_key))
                parts = []
                for names in FIELDS[segment]:
                    pool = self.pools[segment].get((names, tuple(row[key] for key in names)))
                    if pool is None:
                        continue
                    count, values, weights = pool
                    local_weight = count / (count + 30) if names else 1.
                    parts = [(v, w * (1 - local_weight)) for v, w in parts]
                    parts.append((values, weights * local_weight))
                if not parts:
                    raise ValueError(f"No archived reference for segment {segment}")
                self.cache[cache_key] = legacy_quantiles(parts)
            predictions.append(self.cache[cache_key])
        return pd.DataFrame(predictions, columns=Q, index=rows.index)


class CityProfessionReference:
    """Group-weighted local bands with the original hierarchy as a fallback."""

    KEYS = ["mode", "ref_city", "ref_profession"]

    def __init__(self, calibration):
        on_site = calibration.loc[calibration["mode"].ne("remote")]
        self.local = on_site.groupby(self.KEYS, sort=False)
        self.cache = {}
        self.calibration = calibration
        self.fallback = None

    def bands(self, rows):
        values = []
        for key in rows[self.KEYS].itertuples(index=False, name=None):
            if key not in self.cache:
                if all(key) and key in self.local.groups:
                    group = self.local.get_group(key)
                    weights = 1 / group.groupby("reference_group").reference_group.transform("size").to_numpy()
                    self.cache[key] = legacy_quantiles([(group.target_value.to_numpy(), weights / weights.sum())])
                else:
                    self.cache[key] = [np.nan] * len(Q)
            values.append(self.cache[key])
        bands = pd.DataFrame(values, columns=Q, index=rows.index)
        missing = bands.ref_p25.isna()
        if missing.any():
            if self.fallback is None:
                self.fallback = LegacyReference(self.calibration)
            bands.loc[missing, Q] = self.fallback.bands(rows.loc[missing])
        return bands


class WorksiteRouteReference:
    """Use audited worksites and keep confirmed city and intercity routes apart."""

    def __init__(self, calibration):
        self.calibration = calibration
        eligible = calibration.loc[calibration["mode"].ne("remote") & calibration.ref_city.ne("")]
        self.city = eligible.groupby(["mode", "ref_profession", "route_kind", "ref_city"], sort=False)
        self.profession = eligible.groupby(["mode", "ref_profession", "route_kind"], sort=False)
        self.drivers = eligible.loc[eligible.ref_profession.eq(DRIVER)].groupby("route_kind", sort=False)
        self.fallback = None
        self.cache = {}

    def bands(self, rows):
        fields = ["mode", "ref_profession", "route_kind", "ref_city"]
        values = []
        for key in rows[fields].itertuples(index=False, name=None):
            if key not in self.cache:
                mode, profession, route, _ = key
                candidates = [(self.city, key), (self.profession, key[:3])]
                if profession == DRIVER and mode != "remote" and route in {"city", "intercity"}:
                    candidates.append((self.drivers, route))
                band = [np.nan] * len(Q)
                for pool, lookup in candidates:
                    if lookup in pool.groups:
                        selected = pool.get_group(lookup)
                        weights = 1 / selected.groupby("reference_group").reference_group.transform("size").to_numpy()
                        band = legacy_quantiles([(selected.target_value.to_numpy(), weights / weights.sum())])
                        break
                self.cache[key] = band
            values.append(self.cache[key])
        bands = pd.DataFrame(values, index=rows.index, columns=Q)
        missing = bands.ref_p25.isna()
        if missing.any():
            if self.fallback is None:
                self.fallback = LegacyReference(self.calibration)
            bands.loc[missing, Q] = self.fallback.bands(rows.loc[missing])
        return bands


class RefinedWorksiteReference:
    """Pool small cells across cities without merging driver routes or ownership."""

    KEYS = ["mode", "ref_profession", "route_kind", "vehicle_owner", "ref_city"]

    def __init__(self, calibration):
        eligible = calibration.loc[calibration["mode"].ne("remote") & calibration.ref_city.ne("")]
        self.city = eligible.groupby(self.KEYS, sort=False)
        self.pooled = eligible.groupby(self.KEYS[:-1], sort=False)
        self.drivers = eligible.loc[eligible.ref_profession.eq(DRIVER)].groupby(["route_kind", "vehicle_owner"], sort=False)
        self.calibration = calibration
        self.fallback = None
        self.cache = {}

    def bands(self, rows):
        values = []
        for key in rows[self.KEYS].itertuples(index=False, name=None):
            if key not in self.cache:
                mode, profession, route, owner, _ = key
                candidates = [(self.city, key, 3), (self.pooled, key[:-1], 1)]
                if profession == DRIVER and mode != "remote":
                    candidates.append((self.drivers, (route, owner), 1))
                band = [np.nan] * len(Q)
                for pool, lookup, minimum in candidates:
                    if lookup not in pool.groups:
                        continue
                    selected = pool.get_group(lookup)
                    if selected.reference_group.nunique() < minimum:
                        continue
                    weights = 1 / selected.groupby("reference_group").reference_group.transform("size").to_numpy()
                    band = legacy_quantiles([(selected.target_value.to_numpy(), weights / weights.sum())])
                    break
                self.cache[key] = band
            values.append(self.cache[key])
        bands = pd.DataFrame(values, index=rows.index, columns=Q)
        fallback = bands.ref_p25.isna() & (rows["mode"].eq("remote") | rows.ref_profession.ne(DRIVER))
        if fallback.any():
            if self.fallback is None:
                self.fallback = LegacyReference(self.calibration.assign(ref_city=""))
            bands.loc[fallback, Q] = self.fallback.bands(rows.loc[fallback])
        return bands


PROFILE_BAND_COLUMNS = [*RefinedWorksiteReference.KEYS, "ref_p25", "ref_p75"]


def overlay_profile_bands(bands, keys, profiles):
    fixed = profiles.set_index(RefinedWorksiteReference.KEYS, verify_integrity=True)
    if not (fixed.ref_p25.gt(0) & fixed.ref_p75.ge(fixed.ref_p25)).all():
        raise ValueError("Invalid fixed market bands")
    matched = fixed.reindex(pd.MultiIndex.from_frame(keys[RefinedWorksiteReference.KEYS]))
    matched.index = keys.index
    active = matched.ref_p25.notna()
    updated = bands.copy()
    updated.loc[active, ["ref_p25", "ref_p75"]] = matched.loc[active, ["ref_p25", "ref_p75"]]
    profile = updated.loc[active]
    median = profile.ref_p50.fillna((profile.ref_p25 + profile.ref_p75) / 2)
    updated.loc[active, "ref_p50"] = median.clip(lower=profile.ref_p25, upper=profile.ref_p75)
    return updated


def status(rows):
    salary = rows.monthly_net_rub
    return np.select([salary.lt(rows.ref_p25), salary.gt(rows.ref_p75)], ["below", "above"], default="inside")


def salary_distances(rows, bands):
    return pd.DataFrame({
        DISTANCE_COLUMNS[0]: rows.monthly_net_rub - bands.ref_p25,
        DISTANCE_COLUMNS[1]: rows.monthly_net_rub - bands.ref_p75,
    }, index=rows.index)


def reference_keys(frame, prepared):
    keys = prepared[["mode"]].assign(segment=prepared["mode"].replace("part_time", "regular"))
    for field in ("profession", "city"):
        resolved = f"{field}_resolved"
        keys[f"ref_{field}"] = frame.get(resolved, prepared[field].replace("__MISSING__", "")).fillna("").astype(str)
    return keys


def worksite_keys(frame, prepared):
    keys = reference_keys(frame, prepared)
    keys["ref_city"] = frame["city_worksite"].fillna("").astype(str).str.strip()
    routes = frame.get("route_kind", pd.Series("", index=frame.index)).fillna("").astype(str).str.strip()
    keys["route_kind"] = routes.mask(routes.eq("") & keys.ref_profession.eq(DRIVER), "unknown")
    return keys


def refined_keys(frame, prepared):
    keys = worksite_keys(frame, prepared)
    owners = frame.get("vehicle_owner", pd.Series("", index=frame.index)).fillna("").astype(str).str.strip()
    keys["vehicle_owner"] = owners.where(owners.isin(["own", "company"]), "unknown").where(keys.ref_profession.eq(DRIVER), "")
    return keys

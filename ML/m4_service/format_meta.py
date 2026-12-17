"""Only non-monetary categories cross the Aside bridge."""
import re

UNITS = {"за смену":"shift","в смену":"shift","в час":"hour","за час":"hour",
         "в неделю":"week","за неделю":"week","за день":"day","в день":"day",
         "в месяц":"month","за месяц":"month","месяц":"month","сдельно":"piecework"}
UNIT = re.compile(r"\b(" + "|".join(map(re.escape, UNITS)) + r")\b")


def pay_format(raw):
    text = " ".join(raw.lower().split())
    match = UNIT.search(text)
    shape = "exact"
    if re.search(r"\d\s*(?:[—–-]|до)\s*\d", text):
        shape = "range"
    elif re.match(r"от\b", text):
        shape = "from"
    return dict(salary_unit=UNITS[match[1]] if match else "unspecified",
                salary_shape=shape, salary_tax="net" if re.search(r"на руки|\bnet\b", text) else "gross")

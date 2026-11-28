"""Answer metrics: correctness (gold facts present), faithfulness (no extra numbers or names), refusal.

The gold facts are the values of the item's `fields` in the first `rows` rows returned by the CORRECT template at
evaluation time (not hand-written numbers).
"""
import re
import unicodedata

INSUFFICIENT = re.compile(r"does not have the data|doesn't have the data|no data|not (in|contain(ed)?|available in) the (data|context|rows)|"
                          r"cannot answer|can't answer|insufficient|not enough (data|information)|does not (say|include|contain|cover)|"
                          # added in run4 after reading the outputs (refusals the first list missed):
                          r"(is|are) not (explicitly )?(mentioned|recorded|listed|available)|does not provide (any )?(information|data)", re.I)
NUM = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?(?![\w])")


DASHES = re.compile("[\u2010\u2011\u2012\u2013\u2014\u2212]")
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
# positions written as ordinals: "finished 11th", "qualified 1st", "came third"
ORDINAL = re.compile(r"(?<![\w.])(\d+)(?:st|nd|rd|th)\b")
ORDINAL_WORDS = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
                                                "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
                                                "nineteenth twentieth".split())}


def _n(s):
    s = DASHES.sub("-", str(s))                            # 1997\u201110\u201116 -> 1997-10-16
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def num_forms(v):
    """Accepted written forms of a number: 291.0 -> {'291', '291.0'}; 0.8313 -> {'0.8313', '83.13'}."""
    out = set()
    try:
        f = float(v)
    except (TypeError, ValueError):
        return out
    if f.is_integer():
        out |= {str(int(f)), f"{int(f):,}"}
    out |= {repr(f).rstrip("0").rstrip(".") if "." in repr(f) else repr(f), str(v)}
    if not f.is_integer():                                 # a context value quoted rounded: 27.6243 -> 27.6, 27.62
        out |= {f"{round(f, 1):g}", f"{round(f, 2):g}"}
    if 0 < abs(f) < 1:                                     # shares may be quoted as percentages
        pct = round(f * 100, 2)
        out |= {f"{pct:g}", f"{round(f * 100, 1):g}", f"{round(f * 100):g}"}
    if abs(f) >= 1000:                                     # milliseconds may be quoted as seconds
        out.add(f"{f / 1000:g}")
    return out


def fact_present(value, answer):
    a = _n(answer)
    if isinstance(value, list):
        names = [re.sub(r"\s*\(.*\)$", "", str(x)) for x in value]
        return all(_n(x) in a for x in names)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        nums = {x.replace(",", "") for x in NUM.findall(_n(answer))}
        nums |= {str(WORDS[w]) for w in re.findall(r"[a-z]+", _n(answer)) if w in WORDS}     # "six drivers"
        nums |= set(ORDINAL.findall(_n(answer)))                                              # "finished 11th"
        nums |= {str(ORDINAL_WORDS[w]) for w in re.findall(r"[a-z]+", _n(answer)) if w in ORDINAL_WORDS}  # "came third"
        return bool({x.replace(",", "") for x in num_forms(value)} & nums)
    s = _n(value)
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return fact_present(float(s), answer)
    return s in a


def gold_facts(rows, fields, n_rows):
    return [(f, r.get(f)) for r in rows[:n_rows] for f in fields if r.get(f) is not None]


def correctness(answer, facts):
    if not facts:
        return None
    return sum(fact_present(v, answer) for _, v in facts) / len(facts)


def allowed_numbers(rows, question, scope, extra=()):
    allowed = set()
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items(): walk(str(k)); walk(v)          # keys too: "Team mechanical failure rate, last 10"
        elif isinstance(x, list):
            for v in x: walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            allowed.update(f.replace(",", "") for f in num_forms(x) | num_forms(abs(x)))   # "lowered it by 1.4" for -1.4
        elif isinstance(x, str):
            allowed.update(n.replace(",", "") for n in NUM.findall(x))
    walk(rows)
    for t in (question, scope, *extra):
        allowed.update(n.replace(",", "") for n in NUM.findall(str(t)))
    allowed.update({"1", "2", "3", "one", "two", "three"})       # "top 3", "1-3 sentences" style wording
    return allowed


LIST_MARKER = re.compile(r"^\s*(?:[-*]\s*)?\(?\d{1,2}[.)](?=\s)", re.M)   # "4. Hamilton", "(2) ..." at a line start


def extra_numbers(answer, rows, question, scope, extra=()):
    ok = allowed_numbers(rows, question, scope, extra)
    return [n for n in NUM.findall(LIST_MARKER.sub(" ", answer)) if n.replace(",", "") not in ok]


def extra_names(answer, rows, question, gazetteer, extra=()):
    """Driver / constructor names in the answer that are not in the rows, the question or the entities."""
    ctx = _n(" ".join([str(rows), question, *map(str, extra)]))
    a = _n(answer)
    found = []
    for name in gazetteer:
        if len(name) > 3 and re.search(r"\b" + re.escape(name) + r"\b", a) and name not in ctx:
            found.append(name)
    # keep the longest matches only (e.g. "lewis hamilton" covers "hamilton")
    return sorted({f for f in found if not any(f != g and f in g for g in found)})


def faithful(answer, rows, question, scope, gazetteer, extra=()):
    en, nn = extra_numbers(answer, rows, question, scope, extra), extra_names(answer, rows, question, gazetteer, extra)
    return (not en and not nn), en, nn


def says_insufficient(answer):
    return bool(INSUFFICIENT.search(answer or ""))

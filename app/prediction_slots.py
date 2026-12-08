"""Extract prediction inputs explicitly supplied in a chat message."""
import re

from prediction.explainer import FEATURE_SPEC


_NUMBER = r"-?\d+(?:\.\d+)?"


def _words(text):
    return r"\s+".join(re.escape(word) for word in re.findall(r"[a-z0-9]+", text.lower()))


def _with_optional_suffix(feature, core):
    label = FEATURE_SPEC[feature]["label"].lower()
    suffix_match = re.search(r",?\s*(last\s+\d+)$", label)
    if suffix_match:
        core += r"(?:\s*,?\s+last\s+" + re.escape(suffix_match.group(1).split()[-1]) + r")?"
        core += r"(?!\s*,?\s+last\s+\d+)"
    return core + r"(?!\w)"


def _schema_phrase(feature, team=False, driver=False):
    label = FEATURE_SPEC[feature]["label"].lower()
    suffix_match = re.search(r",?\s*(last\s+\d+)$", label)
    if suffix_match:
        base = label[:suffix_match.start()].strip(" ,")
    else:
        base = label
    words = re.findall(r"[a-z0-9]+", base)
    if team and words and words[0] == "team":
        head = r"(?<!\w)(?:team|constructor)(?:'s)?"
        core = head + (r"\s+" + r"\s+".join(map(re.escape, words[1:])) if len(words) > 1 else "")
    elif driver and words and words[0] == "driver":
        core = r"(?<!\w)driver(?:'s)?" + (r"\s+" + r"\s+".join(map(re.escape, words[1:])) if len(words) > 1 else "")
    else:
        core = r"(?<!\w)" + _words(base)
    return _with_optional_suffix(feature, core)


def _phrase(text):
    return r"(?<!\w)" + _words(text) + r"(?!\w)"


def _phrase_with_suffix(feature, text):
    return _with_optional_suffix(feature, r"(?<!\w)" + _words(text))


def _team_phrase(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return r"(?!)"
    if words[0] in ("team", "constructor"):
        tail = r"\s+" + r"\s+".join(map(re.escape, words[1:])) if len(words) > 1 else ""
        return r"(?<!\w)(?:team|constructor)(?:'s)?" + tail + r"(?!\w)"
    return _phrase(text)


def _team_phrase_with_suffix(feature, text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if words and words[0] in ("team", "constructor"):
        tail = r"\s+" + r"\s+".join(map(re.escape, words[1:])) if len(words) > 1 else ""
        core = r"(?<!\w)(?:team|constructor)(?:'s)?" + tail
    else:
        core = r"(?<!\w)" + _words(text)
    return _with_optional_suffix(feature, core)


def _number_pattern(feature):
    if FEATURE_SPEC[feature]["type"] == "int":
        return r"-?\d+(?![\d.]*\d)"
    return _NUMBER + r"(?!\d|\.\d)"


def _number_tail(feature):
    return (r"(?P<number>" + _number_pattern(feature) + r")"
            r"(?P<percent>\s*%)?(?:st|nd|rd|th)?(?(percent)(?!\w)|\b)")


def _value_pattern(feature, prefixes):
    prefixes = sorted(set(prefixes), key=len, reverse=True)
    return re.compile(
        r"(?:" + "|".join(prefixes) + r")"
        r"(?:\s*\([^)]*\))?"
        r"(?:\s*[:=]\s*|\s+(?:is|of|at|was|to|about)\s+|\s+)"
        + _number_tail(feature)
    )


def _number_first_pattern(feature, endings, leading_with=False):
    start = r"(?<!\w)(?:with\s+)?" if leading_with else r"(?<!\w)"
    endings = sorted(set(endings), key=len, reverse=True)
    return re.compile(
        start + _number_tail(feature) + r"(?:\s*-\s*|\s+)(?:"
        + "|".join(endings) + r")(?!\w)"
    )


def _consume(text, feature, pattern, given, constant=None):
    matches = list(pattern.finditer(text))
    if not matches:
        return text
    if feature not in given:
        match = matches[0]
        if constant is not None:
            given[feature] = constant
        else:
            groups = match.groupdict()
            value = groups.get("number") or groups.get("number2")
            value = int(value) if FEATURE_SPEC[feature]["type"] == "int" else float(value)
            if groups.get("percent") and FEATURE_SPEC[feature]["unit"] == "0-1":
                value /= 100
            given[feature] = value
    chars = list(text)
    for match in matches:
        chars[match.start():match.end()] = " " * (match.end() - match.start())
    return "".join(chars)


def _prefixes(feature, aliases=(), team=False, driver=False):
    return [_schema_phrase(feature, team=team, driver=driver)] + list(aliases)


def _consume_value(text, feature, aliases, given, team=False, driver=False):
    prefixes = _prefixes(feature, aliases, team=team, driver=driver)
    return _consume(text, feature, _value_pattern(feature, prefixes), given)


_STANDINGS = r"(?P<kind>constructors?['’]?s?\s+|drivers?['’]?s?\s+)?(?:championship|standings)(?!\w)"
_RANK_PHRASES = (
    # "2nd in the championship", "P2 in the drivers' standings", "3 in the constructors' championship"
    re.compile(r"(?<!\w)(?:p\s*(?P<p>\d{1,3})|(?P<n>\d{1,3})(?P<suffix>st|nd|rd|th)?)\s+in\s+(?:the\s+)?" + _STANDINGS),
    # "leading the championship", "leads the constructors' standings", "championship leader"
    re.compile(r"(?<!\w)(?:leading|leads)\s+the\s+" + _STANDINGS + r"|(?<!\w)championship\s+leaders?(?!\w)"),
)


def _team_subject(before, teams):
    """True when the clause just before a standings phrase names a team ("Ferrari leading the championship")."""
    clause = re.split(r"[,.;!?]|\band\b|\bwhile\b", before)[-1]
    if re.search(r"(?<!\w)(?:team|constructor)s?(?:['’]s?)?(?!\w)", clause):
        return True
    return any(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", clause) for t in teams if t)


def _natural_ranks(text, given, teams):
    for pattern in _RANK_PHRASES:
        for m in list(pattern.finditer(text)):
            kind = (m.groupdict().get("kind") or "").strip()
            number = m.groupdict().get("p") or m.groupdict().get("n")
            if number is not None and not (m.group("p") or m.group("suffix") or kind):
                continue                                          # "3 in the championship": too vague to read as a rank
            if kind.startswith("constructor"):
                feature = "con_rank_before"
            elif kind.startswith("driver"):
                feature = "drv_rank_before"
            else:
                feature = "con_rank_before" if _team_subject(text[max(0, m.start() - 60):m.start()], teams) else "drv_rank_before"
            given.setdefault(feature, int(number) if number is not None else 1)
            text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    return text


def extract_given(text: str, teams=()) -> tuple[dict, str]:
    """Return parsed prediction inputs and the lowercased message with matches blanked.

    teams: lowercased team names and aliases, so that "Ferrari leading the championship" sets the team's rank.
    """
    teams = tuple(teams)
    remaining = str(text).lower()
    given = {}

    # Team/constructor features take precedence over their driver or generic counterparts.
    for feature, aliases in (
        ("con_pts_share_before", ()),
        ("con_rank_before", (_team_phrase("team rank"), _team_phrase("constructor rank"))),
        ("con_win_share_before", ()),
        ("con_podium_rate_last5", ()),
        ("con_avg_finish_last5", ()),
        ("con_mech_rate_last10", (
            _phrase_with_suffix("con_mech_rate_last10", "mechanical failure rate"),
        )),
    ):
        remaining = _consume_value(remaining, feature, aliases, given, team=True)

    # "team reliability 0.95" is the share of races WITHOUT a mechanical failure: failure rate = 1 - reliability
    reliability = _value_pattern("con_mech_rate_last10", [
        _team_phrase_with_suffix("con_mech_rate_last10", "team reliability"),
        _phrase_with_suffix("con_mech_rate_last10", "reliability"),
    ])
    found = {}
    remaining = _consume(remaining, "con_mech_rate_last10", reliability, found)
    if "con_mech_rate_last10" in found and "con_mech_rate_last10" not in given:
        r = found["con_mech_rate_last10"]
        r = r / 100 if 1 < r <= 100 else r                      # "reliability 95" means 95 %
        given["con_mech_rate_last10"] = round(1 - r, 4)

    for feature, aliases in (
        ("drv_pts_share_before", ()),
        ("drv_rank_before", (_phrase("driver rank"),)),
        ("drv_win_share_before", ()),
        ("drv_podium_rate_last5", (_phrase_with_suffix("drv_podium_rate_last5", "podium rate"),)),
        ("drv_avg_finish_last5", (_phrase_with_suffix("drv_avg_finish_last5", "average finish"),)),
    ):
        remaining = _consume_value(remaining, feature, aliases, given, driver=True)

    remaining = _consume_value(
        remaining, "quali_gap_pct",
        (_phrase("gap to the fastest q1 lap"), _phrase("q1 gap"), _phrase("qualifying gap")),
        given,
    )

    grid_penalty_prefixes = _prefixes("grid_penalty") + [_phrase("grid penalty"), _phrase("grid change")]
    grid_penalty_prefixes = [p.replace(r"vs\s+qualifying", r"vs\.?\s+qualifying") for p in grid_penalty_prefixes]
    penalty_pattern = _value_pattern("grid_penalty", grid_penalty_prefixes)
    natural_penalty = _number_first_pattern(
        "grid_penalty",
        (r"(?:place|position)\s+grid\s+penalty",),
    )
    remaining = _consume(remaining, "grid_penalty", penalty_pattern, given)
    remaining = _consume(remaining, "grid_penalty", natural_penalty, given)

    field_prefixes = _prefixes("field_size") + [
        _phrase("cars in the field"), _phrase("field of"),
    ]
    field_pattern = _value_pattern("field_size", field_prefixes)
    natural_field = _number_first_pattern(
        "field_size",
        (r"cars", r"drivers\s+on\s+the\s+grid"),
        leading_with=True,
    )
    remaining = _consume(remaining, "field_size", field_pattern, given)
    remaining = _consume(remaining, "field_size", natural_field, given)

    remaining = _consume_value(remaining, "quali_position", (r"(?<!\w)quali(?:fying)?(?=\s*[:=])",), given)
    remaining = _consume_value(remaining, "grid_pos", (_phrase("grid position"), r"(?<!\w)grid(?=\s*[:=])"), given)

    remaining = _natural_ranks(remaining, given, teams)

    age_prefixes = _prefixes("driver_age", (_phrase("age"), _phrase("aged")), driver=True)
    remaining = _consume(remaining, "driver_age", _value_pattern("driver_age", age_prefixes), given)
    remaining = _consume(
        remaining, "driver_age",
        _number_first_pattern("driver_age", (r"years?\s+old", r"year\s*-\s*old")),
        given,
    )

    experience_prefixes = _prefixes("experience", (_phrase("experience"),))
    remaining = _consume(remaining, "experience", _value_pattern("experience", experience_prefixes), given)
    remaining = _consume(
        remaining, "experience",
        _number_first_pattern(
            "experience",
            (r"previous\s+starts", r"previous\s+races", r"prior\s+races", r"races\s+of\s+experience"),
        ),
        given,
    )
    remaining = _consume(
        remaining, "experience",
        re.compile(r"\b(?:his|her|their)\s+(?:rookie\s+|f1\s+|formula\s+(?:1|one)\s+)?"
                   r"(?:debut|first\s+(?:race|start|grand\s+prix))\b|\bdebutant\b"),
        given, constant=0,
    )
    return given, remaining


def reconcile_grid(values, given, unknown=(), sprint=None):
    """Keep grid slot - qualifying position = grid change when the user typed some of the three.

    The grid change is applied after qualifying, so a typed change moves the grid slot (or, when the grid slot was
    typed, the qualifying position); a typed grid slot or qualifying position recomputes the change. Changes `values`
    in place and returns an error message when all three were typed and do not add up, otherwise None.

    sprint: {"position": sprint finish or None} on a weekend where the sprint set the grid (2021-22, M1 D15). The
    change is then grid slot - sprint finish, and the qualifying position plays no part.
    """
    if sprint is not None:
        return _reconcile_sprint_grid(values, given, unknown, sprint.get("position"))
    grid, quali, change = (f in given for f in ("grid_pos", "quali_position", "grid_penalty"))
    g, q, c = values.get("grid_pos"), values.get("quali_position"), values.get("grid_penalty")
    quali_known = q is not None and "quali_position" not in unknown
    if change and c is not None:
        if grid and quali:
            if g is not None and quali_known and g - q != c:
                return (f"Grid change vs. qualifying ({c:+g}) must equal grid slot ({g}) minus qualifying position ({q}), "
                        f"which is {g - q:+g}.")
        elif grid:
            if g is not None and "quali_position" not in unknown:
                values["quali_position"] = g - c
        elif quali_known:
            values["grid_pos"] = q + c
    elif (grid or quali) and "grid_penalty" not in unknown and g is not None and quali_known:
        values["grid_penalty"] = g - q
    return None


def _reconcile_sprint_grid(values, given, unknown, finish):
    grid, change = "grid_pos" in given, "grid_penalty" in given
    g, c = values.get("grid_pos"), values.get("grid_penalty")
    if finish is None:                          # no sprint finish on record: there is nothing to recompute from
        return None
    if change and c is not None:
        if not grid:
            values["grid_pos"] = finish + c
        elif g is not None and g - finish != c:
            return (f"Grid change ({c:+g}) must equal grid slot ({g}) minus sprint finish ({finish}), which is "
                    f"{g - finish:+g}: the sprint set the grid of this race.")
    elif grid and g is not None and "grid_penalty" not in unknown:
        values["grid_penalty"] = g - finish
    return None

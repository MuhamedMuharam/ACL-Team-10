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


def _consume_natural_rank(text, feature, pattern, given):
    return _consume(text, feature, re.compile(pattern), given)


def extract_given(text: str) -> tuple[dict, str]:
    """Return parsed prediction inputs and the lowercased message with matches blanked."""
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
            _team_phrase_with_suffix("con_mech_rate_last10", "team reliability"),
        )),
    ):
        remaining = _consume_value(remaining, feature, aliases, given, team=True)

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

    remaining = _consume_value(remaining, "quali_position", (), given)
    remaining = _consume_value(remaining, "grid_pos", (_phrase("grid position"),), given)

    # Check constructor standings before driver standings so their phrases cannot be consumed as driver ranks.
    rank_number = _number_pattern("con_rank_before")
    remaining = _consume_natural_rank(
        remaining, "con_rank_before",
        r"(?<!\w)(?P<number>" + rank_number + r")(?:st|nd|rd|th)?\s+in\s+(?:the\s+)?"
        r"constructors?(?:['’]s?)?\s+(?:championship|standings)(?!\w)",
        given,
    )
    rank_number = _number_pattern("drv_rank_before")
    remaining = _consume_natural_rank(
        remaining, "drv_rank_before",
        r"(?<!\w)(?P<number>" + rank_number + r")(?:st|nd|rd|th)?\s+in\s+(?:the\s+)?"
        r"drivers?(?:['’]s?)?\s+(?:championship|standings)(?!\w)"
        r"|(?<!\w)p\s*(?P<number2>" + rank_number + r")(?:st|nd|rd|th)?\s+in\s+"
        r"(?:the\s+)?(?:championship|standings)(?!\w)",
        given,
    )
    remaining = _consume(
        remaining, "drv_rank_before",
        re.compile(r"\b(?:leading|leads)\s+the\s+championship\b|\bchampionship\s+leader\b"),
        given, constant=1,
    )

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
        re.compile(r"\b(?:debutant|debut|first\s+race|rookie\s+debut)\b"),
        given, constant=0,
    )
    return given, remaining

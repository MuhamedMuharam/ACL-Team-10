"""Direct reading of the retrieved rows, used when no LLM answer is available (missing key, failed call).

No language model is involved: the sentence is built only from the column names and values, so it cannot add
a fact that is not in the rows.
"""

NO_DATA = "The knowledge graph has no data for that question."


def _fmt(v):
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v[:40]) + (" ..." if len(v) > 40 else "")
    return str(v)


def direct_reading(rows, scope=""):
    if not rows:
        return NO_DATA
    parts = []
    for r in rows[:10]:
        parts.append("; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in r.items() if v is not None))
    text = " | ".join(parts)
    if len(rows) > 10:
        text += f" | ({len(rows) - 10} more rows)"
    return text + (f". Scope: {scope}" if scope else "")

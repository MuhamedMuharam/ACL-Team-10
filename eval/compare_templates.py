"""Before / after check of the Cypher templates on the live graph.

Runs every case of tests/test_templates_live.py through the templates of a baseline commit (read with `git show`,
nothing is checked out) and through the current templates, and compares the rows. A case is compared only when the
baseline template accepts all of its parameters (filters added later are new behaviour, checked against pandas by
tests/test_templates_live.py). New label columns that are empty when no filter is given (team, circuit) are ignored.

Run:  python -m eval.compare_templates [--base e9f09e3]
Writes eval/results/template_before_after.txt
"""
import argparse
import math
import os
import re
import subprocess
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LABELS = {"team", "circuit"}


def load_baseline(commit):
    src = subprocess.check_output(["git", "show", f"{commit}:retrieval/templates.py"], cwd=REPO).decode("utf-8")
    mod = types.ModuleType("templates_baseline")
    exec(compile(src, f"{commit}:retrieval/templates.py", "exec"), mod.__dict__)
    return mod


def params_of(cypher):
    return set(re.findall(r"\$(\w+)", cypher))


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def compare_rows(old, new):
    if len(old) != len(new):
        return f"{len(old)} rows before, {len(new)} after"
    for i, (o, n) in enumerate(zip(old, new)):
        for k in set(o) | set(n):
            if k in LABELS and k not in o and n.get(k) is None:
                continue                                    # new label column, empty without a filter
            if k not in o or k not in n:
                return f"row {i}: column {k!r} only {'after' if k in n else 'before'}"
            if not same(o[k], n[k]):
                return f"row {i}: {k} {o[k]!r} -> {n[k]!r}"
    return None


def main(base):
    from retrieval.kg import KG
    from retrieval.templates import T, defaults
    from tests.test_templates_live import CASES
    old = load_baseline(base)
    kg = KG()
    lines, n_same, n_diff, n_new = [], 0, 0, 0
    for name in sorted(CASES):
        if name not in old.T:
            lines.append(f"{name:34} new template (checked against pandas by tests/test_templates_live.py)")
            n_new += len(CASES[name]); continue
        res = []
        for case in CASES[name]:
            p_old = old.defaults(dict(case))
            accepted = params_of(old.T[name].cypher) | {"yearFrom", "yearTo"}
            if any(k not in accepted for k in case):
                n_new += 1; res.append("filter-new"); continue
            rows_old, _, _ = kg.run(old.T[name].cypher, p_old)
            rows_new, _, _ = kg.run(T[name].cypher, defaults(dict(case)))
            d = compare_rows(rows_old, rows_new)
            if d:
                n_diff += 1; res.append(f"DIFFERENT {case}: {d}")
            else:
                n_same += 1; res.append("same")
        status = "OK" if not any(r.startswith("DIFFERENT") for r in res) else "CHANGED"
        lines.append(f"{name:34} {status:8} same={res.count('same')} new-filter cases={res.count('filter-new')}")
        lines += [f"    {r}" for r in res if r.startswith("DIFFERENT")]
    head = (f"Templates before ({base}) vs now on the live graph: {n_same} cases identical, {n_diff} different, "
            f"{n_new} cases use a filter or template that did not exist before.")
    text = head + "\n\n" + "\n".join(lines)
    print(text)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", "template_before_after.txt"), "w", encoding="utf-8").write(text + "\n")
    return n_diff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="e9f09e3")
    raise SystemExit(1 if main(ap.parse_args().base) else 0)

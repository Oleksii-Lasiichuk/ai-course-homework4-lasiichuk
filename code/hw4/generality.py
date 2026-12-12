import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .answers import clean_text, program_answer
from .program import run_code

NUMBER = re.compile(r"\d+(?:\.\d+)?")


def numbers(statement):
    return NUMBER.findall(clean_text(statement))


def template(statement):
    return NUMBER.sub("#", clean_text(statement))


def pattern(values):
    return [values.index(v) for v in values]


def substitute(code, source, target):
    mapping = dict(zip(source, target))
    literal = re.compile(r"(?<![\d.])(" + "|".join(sorted(map(re.escape, mapping), key=len, reverse=True)) + r")(?![\d.])")
    if not literal.search(code):
        return None
    return literal.sub(lambda m: mapping[m.group(1)], code)


def sibling_checks(row, problems, k):
    source = numbers(row.statement)
    siblings = problems[(problems["template"] == template(row.statement)) & (problems["statement"] != row.statement)]
    checks = []
    for sibling in siblings.itertuples():
        target = numbers(sibling.statement)
        if target == source or pattern(target) != pattern(source):
            continue
        code = substitute(row.code, source, target)
        if code is None:
            return None
        checks.append((code, sibling.statement, sibling.answer))
        if len(checks) == k:
            break
    return checks


def check_generality(programs, problems, k=3, workers=8):
    problems = problems.assign(template=problems["statement"].map(template))
    checks = [sibling_checks(row, problems, k) for row in programs.itertuples()]
    flat = [c for group in checks if group for c in group]
    with ThreadPoolExecutor(workers) as pool:
        outputs = list(pool.map(run_code, [code for code, _, _ in flat]))
    passed = iter(program_answer(o, s) == a for o, (_, s, a) in zip(outputs, flat))
    verdicts = []
    for group in checks:
        if group is None:
            verdicts.append(False)
        elif not group:
            verdicts.append(None)
        else:
            verdicts.append(all([next(passed) for _ in group]))
    return verdicts


def verify_programs(statements, codes, preds, reference):
    ran = [i for i, p in enumerate(preds) if p is not None]
    programs = pd.DataFrame({"statement": [statements[i] for i in ran], "code": [codes[i] for i in ran]})
    verdicts = [None] * len(preds)
    for i, verdict in zip(ran, check_generality(programs, reference)):
        verdicts[i] = verdict
    return verdicts


def select_answer(cot, programs, min_votes=7):
    verified = [p for p, v in programs if v]
    if verified:
        return Counter(verified).most_common(1)[0][0], "verified"
    checked = [v for p, v in programs if p is not None]
    if checked and all(v is False for v in checked):
        return cot, "failed"
    if programs[0][0] == cot:
        return cot, "agree"
    votes = Counter(p for p, _ in programs[1:] if p is not None).most_common(1)
    if votes and votes[0][1] >= min_votes:
        return votes[0][0], "vote"
    return cot, "cot"

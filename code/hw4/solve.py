from collections import Counter

from .answers import extract_answer, format_answer, program_answer
from .generality import select_answer, verify_programs
from .llm import generate
from .program import run_programs
from .prompts import cot_messages, pot_messages


def solve_cot(llm, df, **sampling):
    completions = generate(llm, [cot_messages(s) for s in df["statement"]], **sampling)
    out = df.copy()
    out["completion"] = [c[0] for c in completions]
    out["pred"] = [format_answer(extract_answer(c), s) for c, s in zip(out["completion"], out["statement"])]
    return out


def sample_programs(llm, df, exemplars=None, n=1, max_tokens=512, **sampling):
    exemplars = exemplars or {}
    conversations = [pot_messages(row.statement, exemplars.get(row.skill, ())) for row in df.itertuples()]
    completions = generate(llm, conversations, n=n, max_tokens=max_tokens, **sampling)
    flat = [c for sample in completions for c in sample]
    codes, outputs = run_programs(flat)
    statements = [s for s in df["statement"] for _ in range(n)]
    preds = [program_answer(o, s) for o, s in zip(outputs, statements)]
    return [codes[i * n:(i + 1) * n] for i in range(len(df))], [preds[i * n:(i + 1) * n] for i in range(len(df))]


def solve_pot(llm, df, exemplars=None, **sampling):
    codes, preds = sample_programs(llm, df, exemplars, **sampling)
    out = df.copy()
    out["code"] = [c[0] for c in codes]
    out["pred"] = [p[0] or "0" for p in preds]
    out["ran"] = [p[0] is not None for p in preds]
    return out


def build_exemplars(solved, k=3):
    correct = solved[solved["ran"] & (solved["pred"] == solved["answer"])]
    correct = correct.assign(length=correct["code"].str.len()).sort_values(["length", "id"])
    return {
        skill: list(zip(group["statement"], group["code"]))[:k]
        for skill, group in correct.groupby("skill")
    }


def confident_vote(samples, min_votes):
    votes = Counter(p for p in samples if isinstance(p, str)).most_common(1)
    return votes[0][0] if votes and votes[0][1] >= min_votes else None


def solve_voting(llm, cot, pot, exemplars, n=8, temperature=0.7, min_votes=7):
    out = pot[["id", "skill", "statement"]].copy()
    if "answer" in pot:
        out["answer"] = pot["answer"]
    out["cot"] = cot.set_index("id").loc[pot["id"], "pred"].values
    out["pot"] = [p if ran else None for p, ran in zip(pot["pred"], pot["ran"])]
    out["agree"] = out["cot"] == out["pot"]
    out["pred"] = out["pot"]

    hard = out[~out["agree"]]
    if len(hard):
        _, samples = sample_programs(llm, hard, exemplars, n=n, temperature=temperature)
        out.loc[hard.index, "pred"] = [confident_vote(s, min_votes) for s in samples]
        out.loc[hard.index, "votes"] = [str(Counter(x for x in s if x)) for s in samples]
    out["pred"] = out["pred"].fillna(out["cot"])
    return out


def solve_verified(llm, cot, df, exemplars, reference, n=8, temperature=0.7):
    statements = list(df["statement"])
    codes, preds = sample_programs(llm, df, exemplars)
    codes, preds = [c[0] for c in codes], [p[0] for p in preds]
    verdicts = verify_programs(statements, codes, preds, reference)
    programs = [[(p, v)] for p, v in zip(preds, verdicts)]

    hard = [i for i, v in enumerate(verdicts) if not v]
    if hard:
        more_codes, more_preds = sample_programs(llm, df.iloc[hard], exemplars, n=n, temperature=temperature)
        flat_codes = [c for group in more_codes for c in group]
        flat_preds = [p for group in more_preds for p in group]
        flat_statements = [statements[i] for i in hard for _ in range(n)]
        flat_verdicts = verify_programs(flat_statements, flat_codes, flat_preds, reference)
        for j, i in enumerate(hard):
            programs[i] += list(zip(flat_preds[j * n:(j + 1) * n], flat_verdicts[j * n:(j + 1) * n]))

    out = df[[c for c in ["id", "skill", "statement", "answer"] if c in df]].copy()
    out["cot"] = cot.set_index("id").loc[df["id"], "pred"].values
    out["pot"] = preds
    out["code"] = codes
    out["verified"] = [sum(bool(v) for _, v in group) for group in programs]
    out["programs"] = [len(group) for group in programs]
    out["pred"], out["how"] = zip(*[select_answer(c, group) for c, group in zip(out["cot"], programs)])
    return out


def make_submission(predictions, sample):
    submission = sample[["id"]].merge(predictions[["id", "pred"]], on="id", how="left")
    submission["answer"] = submission.pop("pred").fillna("0")
    assert len(submission) == len(sample) and submission["id"].is_unique
    return submission

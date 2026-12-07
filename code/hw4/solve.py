from .answers import extract_answer, format_answer
from .llm import generate
from .prompts import cot_messages


def solve_cot(llm, df, **sampling):
    completions = generate(llm, [cot_messages(s) for s in df["statement"]], **sampling)
    out = df.copy()
    out["completion"] = [c[0] for c in completions]
    out["pred"] = [format_answer(extract_answer(c), s) for c, s in zip(out["completion"], out["statement"])]
    return out


def make_submission(predictions, sample):
    submission = sample[["id"]].merge(predictions[["id", "pred"]], on="id", how="left")
    submission["answer"] = submission.pop("pred").fillna("0")
    assert len(submission) == len(sample) and submission["id"].is_unique
    return submission

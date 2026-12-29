"""Show a comparison as Markdown, for a terminal or a pull request comment."""

import json

from eval_platform.comparison import CaseAnswers, Comparison, MeanChange
from eval_platform.gate import GateResult

MAX_REGRESSIONS = 10
MAX_TEXT = 120


def code(text: str) -> str:
    """Show text as it is.

    Answers come from a model, so they mustn't add links, mentions or table cells.
    """
    text = " ".join(text.replace("`", "'").replace("|", "¦").split())
    if len(text) > MAX_TEXT:
        text = text[: MAX_TEXT - 1] + "…"
    return f"`{text}`" if text else "(empty)"


def case_text(answers: CaseAnswers) -> str:
    data = {k: v for k, v in answers.data.items() if k not in ("tags", "category")}
    return json.dumps(data, ensure_ascii=False)


def _row(name: str, change: MeanChange) -> str:
    return (
        f"| {name} | {change.cases} | {change.mean:+.3f} "
        f"| {change.low:+.3f} to {change.high:+.3f} |"
    )


def to_markdown(
    comparison: Comparison, gate: GateResult, answers: dict[int, CaseAnswers]
) -> str:
    lines = [f"## Eval gate: {'passed ✅' if gate.passed else 'failed ❌'}", ""]
    lines += [f"- **Failed:** {failure}" for failure in gate.failures]
    lines += [f"- **Warning:** {warning}" for warning in gate.warnings]
    lines += [
        "",
        "| Cases | Compared | Change in score | 95% interval |",
        "| --- | --- | --- | --- |",
        _row("**All**", comparison.overall),
        *(_row(code(tag), change) for tag, change in comparison.by_tag.items()),
        "",
    ]
    worst = comparison.regressions[:MAX_REGRESSIONS]
    if worst:
        heading = f"### Worse on {len(comparison.regressions)} cases"
        if len(worst) < len(comparison.regressions):
            heading += f" (worst {len(worst)} shown)"
        lines += [
            heading,
            "",
            "| Case | Score | Input | Before | After |",
            "| --- | --- | --- | --- | --- |",
        ]
        for case in worst:
            shown = answers[case.case_number]
            lines.append(
                f"| {case.case_number} | {case.before:.2f} → {case.after:.2f} "
                f"| {code(case_text(shown))} | {code(shown.before)} "
                f"| {code(shown.after)} |"
            )
    else:
        lines.append("No case got worse.")
    return "\n".join(lines) + "\n"

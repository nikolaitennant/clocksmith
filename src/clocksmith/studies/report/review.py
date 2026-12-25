"""Cohort review and retention tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from . import common

if TYPE_CHECKING:
    from ..study import Study


def write_review(s: Study, path: Path, summary: dict[str, Any]) -> Path:
    """Save all inclusion decisions and show retention by annotation."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "checks.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    s.audit.to_csv(path / "inclusion.csv", index_label="observation")
    s.retention().to_csv(path / "retention.csv")
    keep = s.audit.keep
    fields = list(dict.fromkeys(x for x in [s.age, s.batch, s.sex, s.cell_type] if x))
    rows = []
    for key in fields:
        for label, group in keep.groupby(s.audit["obs." + key], observed=True):
            rows.append(
                {
                    "field": key,
                    "level": label,
                    "input": len(group),
                    "retained": int(group.sum()),
                    "excluded": int((~group).sum()),
                }
            )
    by = pd.DataFrame(rows)
    by.to_csv(path / "retention-by-group.csv", index=False)
    body = (
        f"<p>{len(keep):,} input rows · {int(keep.sum()):,} retained · "
        f"{s.cells.n_vars:,} genes · {s.check.n_samples or 'unknown'} samples</p>"
    )
    body += common.warnings(list(s.check.warnings))
    body += "<h2>Retention by annotation</h2>" + common.table(by)
    body += "<h2>Individual samples</h2>" + common.table(s.retention().reset_index())
    return common.page(
        path / "review.html",
        "Cohort review",
        body,
        ["checks.json", "inclusion.csv", "retention.csv", "retention-by-group.csv"],
    )

"""Append-only audit trail for CityLearn Challenge 2023 PPO fine-tunes."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

DEFAULT_MD = Path("docs/ppo_citylearn_finetune_log.md")
DEFAULT_JSONL = Path("docs/ppo_citylearn_finetune_audit.jsonl")

_TABLE_HEADER = (
    "| Date | Run ID | Method | Results dir | Seed(s) | Steps | "
    "Survival % | TOU bill $ | Island h | Notes |"
)
_TABLE_SEP = "|---|---|---|---|---|---|---|---|---|---|"


def append_audit(
    *,
    run_id: str,
    method: str,
    results_dir: str | Path,
    seeds: str,
    steps: int | str,
    survival: float | None = None,
    bill: float | None = None,
    island_hours: float | None = None,
    notes: str = "",
    extra: dict[str, Any] | None = None,
    log_md: Path = DEFAULT_MD,
    log_jsonl: Path = DEFAULT_JSONL,
) -> None:
    """Append one run to JSONL + markdown table (creates files if missing)."""
    today = date.today().isoformat()
    surv_s = f"{survival:.2f}" if survival is not None else "—"
    bill_s = f"{bill:.2f}" if bill is not None else "—"
    isl_s = f"{island_hours:.0f}" if island_hours is not None else "—"
    notes_clean = notes.replace("|", "/").replace("\n", " ").strip()

    entry = {
        "date": today,
        "run_id": run_id,
        "method": method,
        "results_dir": str(results_dir),
        "seeds": seeds,
        "steps": steps,
        "critical_survival_rate": survival,
        "weekly_net_economic_cost": bill,
        "island_hours": island_hours,
        "notes": notes_clean,
        **(extra or {}),
    }

    log_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with log_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    row = (
        f"| {today} | `{run_id}` | {method} | `{results_dir}` | {seeds} | "
        f"{steps} | {surv_s} | {bill_s} | {isl_s} | {notes_clean or '—'} |"
    )
    if not log_md.exists():
        log_md.parent.mkdir(parents=True, exist_ok=True)
        log_md.write_text(
            "# CityLearn PPO Fine-Tune Audit Log\n\n"
            "## Run log\n\n"
            f"{_TABLE_HEADER}\n{_TABLE_SEP}\n{row}\n",
            encoding="utf-8",
        )
        return

    text = log_md.read_text(encoding="utf-8")
    if _TABLE_SEP in text:
        # Insert after last table row in the first Run log table.
        marker = "## How to append"
        if marker in text:
            head, tail = text.split(marker, 1)
            if not head.rstrip().endswith("|"):
                head = head.rstrip() + "\n"
            log_md.write_text(head.rstrip() + "\n" + row + "\n\n" + marker + tail, encoding="utf-8")
        else:
            log_md.write_text(text.rstrip() + "\n" + row + "\n", encoding="utf-8")
    else:
        log_md.write_text(
            text.rstrip()
            + "\n\n## Run log\n\n"
            + f"{_TABLE_HEADER}\n{_TABLE_SEP}\n{row}\n",
            encoding="utf-8",
        )

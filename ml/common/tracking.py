from __future__ import annotations

from pathlib import Path

from .io_utils import ensure_dir, timestamp_utc, write_json


def _to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


class RunTracker:
    """Local-first training tracker with optional Weights & Biases logging."""

    def __init__(
        self,
        run_name: str,
        output_dir: str,
        enable_wandb: str | bool = False,
        project: str = "digams-amr",
    ) -> None:
        self.run_name = run_name
        self.output_dir = ensure_dir(output_dir)
        self.enable_wandb = _to_bool(enable_wandb)
        self.project = project
        self._wandb_run = None

        if self.enable_wandb:
            try:
                import wandb

                self._wandb_run = wandb.init(project=self.project, name=self.run_name)
            except ImportError:
                self.enable_wandb = False

    def log_summary(self, payload: dict) -> None:
        summary = {
            "run_name": self.run_name,
            "logged_at_utc": timestamp_utc(),
            **payload,
        }
        write_json(Path(self.output_dir) / "run_summary.json", summary)
        if self._wandb_run is not None:
            self._wandb_run.config.update(summary, allow_val_change=True)

    def log_metrics(self, metrics: dict) -> None:
        write_json(Path(self.output_dir) / "metrics.json", metrics)
        if self._wandb_run is not None:
            self._wandb_run.log(metrics)

    def finish(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()

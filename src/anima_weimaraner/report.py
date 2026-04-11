"""Training report generator for WEIMARANER."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def generate_training_report(
    log_dir: str | Path,
    output_path: str | Path | None = None,
) -> str:
    """Generate TRAINING_REPORT.md from training history and config."""
    log_dir = Path(log_dir)
    output_path = Path(output_path or log_dir / "TRAINING_REPORT.md")

    # Load training history
    history_file = log_dir / "training_history.json"
    if not history_file.exists():
        return "No training_history.json found — training not started yet."
    history = json.loads(history_file.read_text())

    if not history:
        return "Empty training history."

    # Extract stats
    best_epoch = min(history, key=lambda x: x["val_loss"])
    last_epoch = history[-1]
    total_time = sum(r["time_s"] for r in history)

    # Build report
    lines = [
        "# WEIMARANER Training Report",
        f"> Generated: {datetime.now().isoformat()}",
        "",
        "## Summary",
        f"- **Total epochs**: {len(history)}",
        f"- **Best val_loss**: {best_epoch['val_loss']:.6f} (epoch {best_epoch['epoch']})",
        f"- **Final train_loss**: {last_epoch['train_loss']:.6f}",
        f"- **Final val_loss**: {last_epoch['val_loss']:.6f}",
        f"- **Total training time**: {total_time:.1f}s ({total_time/3600:.2f}h)",
        "",
        "## Loss Curve",
        "| Epoch | Train Loss | Val Loss | LR |",
        "|-------|-----------|----------|-----|",
    ]

    for r in history:
        lines.append(
            f"| {r['epoch']:>5} | {r['train_loss']:.6f} | {r['val_loss']:.6f} | {r['lr']:.2e} |"
        )

    lines.extend([
        "",
        "## Configuration",
    ])

    # Load split info if available
    split_file = log_dir / "data_split.json"
    if split_file.exists():
        split = json.loads(split_file.read_text())
        lines.extend([
            f"- Train samples: {len(split.get('train', []))}",
            f"- Val samples: {len(split.get('val', []))}",
            f"- Test samples: {len(split.get('test', []))}",
            f"- Split seed: {split.get('seed', 'N/A')}",
        ])

    report = "\n".join(lines) + "\n"
    output_path.write_text(report)
    return report

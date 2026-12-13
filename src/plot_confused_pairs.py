"""Bar chart of the most confused class pairs of the final CNN and ResNet-32.

The pairs, their counts and the total number of errors are read from the saved
results/<experiment>_test_report.txt files written by src/evaluate.py (top 5 pairs of
each model, GTSRB test set), so the figure always matches the evaluation output.

Usage:
    python -m src.plot_confused_pairs

References:
    Horizontal bars and value labels:
      https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.bar_label.html
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import CLASS_NAMES

OUT_PATH = "report/figures/confused_pairs.png"
TOP_N = 5
MODELS = [  # (panel title, test report of the final model, bar colour)
    ("Final CNN",
     "results/cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158_test_report.txt",
     "tab:blue"),
    ("ResNet-32",
     "results/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110_test_report.txt",
     "tab:orange"),
]

# shorter axis labels for long class names (display only; the data come from the report)
SHORT = {
    "Right-of-way at next intersection": "Right-of-way",
    "No passing for vehicles over 3.5t": "No passing over 3.5t",
    "End of no passing by vehicles over 3.5t": "End of no passing 3.5t",
    "Roundabout mandatory": "Roundabout",
}

# "  38 Keep right        -> 40 Roundabout mandatory     : 30"
PAIR_LINE = re.compile(r"^\s*(\d+) .*->\s*(\d+) .*:\s*(\d+)\s*$")
# per-class line of the classification report: name, precision, recall, f1, support
CLASS_LINE = re.compile(r"^\s*(.+?)\s+([01]\.\d{4})\s+([01]\.\d{4})\s+([01]\.\d{4})\s+(\d+)\s*$")


def short_name(class_id: int) -> str:
    name = CLASS_NAMES[class_id]
    name = re.sub(r"\((\d+)km/h\)", r"\1", name)       # "Speed limit (60km/h)" -> "Speed limit 60"
    return SHORT.get(name, name)


def read_report(path: str, top_n: int = TOP_N):
    """Return (pair labels, pair counts, total errors) from one saved test report."""
    labels, counts, errors = [], [], 0
    in_pairs = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("Most confused pairs"):
                in_pairs = True
                continue
            pair = PAIR_LINE.match(line) if in_pairs else None
            if pair:
                if len(labels) < top_n:
                    true_id, pred_id, n = map(int, pair.groups())
                    labels.append(f"{short_name(true_id)} -> {short_name(pred_id)}")
                    counts.append(n)
                continue
            in_pairs = False
            row = CLASS_LINE.match(line)
            if row and row.group(1) in CLASS_NAMES:
                # wrong predictions of this class = support x (1 - recall)
                recall, support = float(row.group(3)), int(row.group(5))
                errors += round(support * (1 - recall))
    if not labels:
        raise ValueError(f"No 'Most confused pairs' list found in {path}")
    return labels, counts, errors


def main():
    # same x-axis for both panels, so the bar lengths of the two models can be compared
    fig, axes = plt.subplots(len(MODELS), 1, figsize=(9, 5), sharex=True)
    largest = 0
    for ax, (title, path, colour) in zip(axes, MODELS):
        labels, counts, errors = read_report(path)
        bars = ax.barh(labels, counts, color=colour)
        ax.bar_label(bars, padding=3)
        ax.invert_yaxis()                            # largest pair on top
        ax.set_title(f"{title} ({errors} errors in total)")
        largest = max(largest, max(counts))
    axes[-1].set_xlabel("Number of test images (true class -> predicted class)")
    axes[-1].set_xlim(0, largest * 1.1)

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

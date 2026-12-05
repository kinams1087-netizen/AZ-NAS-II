"""ImageNet 학습 곡선(epoch별 val acc) 그리기.

사용법:
    python scripts/plot_curves.py results/imagenet_training_history_600M_1G.json figures/

history JSON 형식: {"<variant>_<BUDGET>_train_ckpt.pth": {"train_loss": [...], "val_acc": [...]}, ...}
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 450M 그래프와 같은 색이 되도록 순서를 고정
VARIANTS = ["baseline", "A1_channel_norm", "A2_robust_prog",
            "A3_full_spectrum", "A4_weighted_agg", "ALL_combined"]


def main(history_path, out_dir, epochs=20):
    history = json.load(open(history_path, encoding="utf-8"))
    budgets = sorted({k.split("_")[-3] for k in history})
    for tag in budgets:
        plt.figure(figsize=(7, 5))
        for name in VARIANTS:
            key = f"{name}_{tag}_train_ckpt.pth"
            if key in history:
                plt.plot(history[key]["val_acc"], label=name, linewidth=1.5)
        plt.xlabel("epoch")
        plt.ylabel("ImageNet-1k val acc (%)")
        plt.title(f"AZ-NAS variants — ImageNet-1k, {tag} FLOPs, {epochs} epoch")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{out_dir}/imagenet_{tag}_curves.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

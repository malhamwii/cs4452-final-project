import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import CLASS_NAMES, ProjectConfig
from src.data import make_dataloader
from src.models import AdvancedCNN, BasicCNN
from src.utils import ensure_output_dirs, save_json


def _predict(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    return y_true, y_pred


def evaluate_model(model_name: str, config: ProjectConfig, split: str = "test", corruption: str | None = None):
    ensure_output_dirs(config.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BasicCNN() if model_name == "basic" else AdvancedCNN()
    ckpt_path = config.output_dir / "checkpoints" / f"{model_name}_best.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)

    loader = make_dataloader(
        root_dir=config.data_dir,
        split=split,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        corruption=corruption,
    )

    y_true, y_pred = _predict(model, loader, device)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    suffix = "clean" if corruption is None else corruption
    metrics_path = config.output_dir / "metrics" / f"eval_{model_name}_{suffix}.json"
    save_json(
        {
            "accuracy": acc,
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        },
        metrics_path,
    )

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{model_name.title()} Confusion Matrix ({suffix})")
    fig_path = config.output_dir / "figures" / f"cm_{model_name}_{suffix}.png"
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    print(f"[{model_name}][{suffix}] accuracy={acc:.4f}")
    return acc


def evaluate_clean(config: ProjectConfig | None = None):
    config = config or ProjectConfig()
    return {
        "basic": evaluate_model("basic", config, split="test"),
        "advanced": evaluate_model("advanced", config, split="test"),
    }


if __name__ == "__main__":
    evaluate_clean()

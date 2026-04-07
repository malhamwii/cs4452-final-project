import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from src.config import ProjectConfig
from src.data import get_class_distribution, make_dataloader
from src.models import AdvancedCNN, BasicCNN
from src.reporting import (
    plot_class_distribution,
    plot_training_curves,
    plot_validation_accuracy_comparison,
)
from src.utils import ensure_output_dirs, save_json, seed_everything


def _epoch_step(model, loader, optimizer, criterion, device, train_mode: bool):
    model.train(mode=train_mode)
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        if train_mode:
            loss.backward()
            optimizer.step()

        preds = torch.argmax(logits, dim=1)
        running_loss += loss.item() * labels.size(0)
        running_correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, running_correct / total


def train_single_model(model_name: str, config: ProjectConfig) -> dict:
    seed_everything(config.seed)
    ensure_output_dirs(config.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_dataloader(
        root_dir=config.data_dir,
        split="train",
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )
    val_loader = make_dataloader(
        root_dir=config.data_dir,
        split="val",
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    model = BasicCNN() if model_name == "basic" else AdvancedCNN()
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(config.epochs):
        train_loss, train_acc = _epoch_step(model, train_loader, optimizer, criterion, device, train_mode=True)
        val_loss, val_acc = _epoch_step(model, val_loader, optimizer, criterion, device, train_mode=False)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[{model_name}] Epoch {epoch + 1}/{config.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = config.output_dir / "checkpoints" / f"{model_name}_best.pt"
            torch.save(model.state_dict(), ckpt_path)

    save_json(history, config.output_dir / "metrics" / f"history_{model_name}.json")
    plot_training_curves(history, model_name=model_name, output_dir=config.output_dir / "figures")
    return {"best_val_acc": best_val_acc}


def train_all_models(config: ProjectConfig | None = None) -> None:
    config = config or ProjectConfig()

    class_distribution = get_class_distribution(config.data_dir)
    save_json(class_distribution, config.output_dir / "metrics" / "class_distribution.json")
    plot_class_distribution(
        class_distribution,
        config.output_dir / "figures" / "class_distribution.png",
    )

    results = {
        "basic": train_single_model("basic", config),
        "advanced": train_single_model("advanced", config),
    }
    save_json(results, config.output_dir / "metrics" / "training_summary.json")
    plot_validation_accuracy_comparison(
        results,
        config.output_dir / "figures" / "best_val_accuracy_comparison.png",
    )


if __name__ == "__main__":
    train_all_models()

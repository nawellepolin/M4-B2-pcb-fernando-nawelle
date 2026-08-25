"""Option B - Transfer learning ResNet-18, variante Fernando.

Ce fichier garde l'option B originale intacte et fournit une version
executable jusqu'a l'inference pour comparer proprement deux essais du binome.
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import models, transforms

from src.load_data import CLASSES, IDX_TO_CLASS, PCBDefectDataset

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpochMetrics:
    """Metriques agregees pour une epoch."""

    loss: float
    accuracy: float


@dataclass(frozen=True)
class Prediction:
    """Prediction lisible pour une image PCB."""

    class_name: str
    class_index: int
    confidence: float


def get_transfer_transforms(image_size: int = 224) -> transforms.Compose:
    """Retourne les transformations attendues par ResNet-18 ImageNet."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_resnet18_classifier(
    n_classes: int = len(CLASSES),
    freeze_backbone: bool = True,
    pretrained: bool = True,
) -> nn.Module:
    """Construit un ResNet-18 adapte aux 7 classes PCB."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def get_transfer_dataloaders(
    root: Path,
    batch_size: int = 32,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Cree les dataloaders avec les transforms ResNet."""
    dataset = PCBDefectDataset(root, transform=get_transfer_transforms())
    if len(dataset) == 0:
        raise FileNotFoundError(
            f"Aucune image trouvee dans {root}. Lance scripts/generate_dataset.py."
        )

    n_total = len(dataset)
    n_val = int(n_total * val_split)
    n_test = int(n_total * test_split)
    n_train = n_total - n_val - n_test

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset,
        [n_train, n_val, n_test],
        generator=generator,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> EpochMetrics:
    """Entraine le modele pendant une epoch."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochMetrics:
    """Evalue le modele sur validation ou test."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
    )


def train_model(
    data_dir: Path,
    model_out: Path,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    freeze_backbone: bool = True,
    pretrained: bool = True,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Entraine la variante Fernando et sauvegarde le meilleur checkpoint."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_transfer_dataloaders(
        data_dir,
        batch_size=batch_size,
        seed=seed,
    )

    model = build_resnet18_classifier(
        freeze_backbone=freeze_backbone,
        pretrained=pretrained,
    ).to(device)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    start_time = time.perf_counter()
    best_val_accuracy = 0.0
    best_state = model.state_dict()

    for _ in range(epochs):
        train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        if val_metrics.accuracy >= best_val_accuracy:
            best_val_accuracy = val_metrics.accuracy
            best_state = {
                key: value.cpu()
                for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, criterion, device)
    train_seconds = time.perf_counter() - start_time

    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "classes": CLASSES,
            "image_size": 224,
            "freeze_backbone": freeze_backbone,
            "pretrained": pretrained,
            "test_accuracy": test_metrics.accuracy,
        },
        model_out,
    )

    return {
        "model_path": str(model_out),
        "device": str(device),
        "epochs": epochs,
        "train_seconds": round(train_seconds, 2),
        "best_val_accuracy": round(best_val_accuracy, 4),
        "test_accuracy": round(test_metrics.accuracy, 4),
        "test_loss": round(test_metrics.loss, 4),
    }


def load_model(checkpoint_path: Path, device: torch.device | None = None) -> nn.Module:
    """Recharge un checkpoint produit par train_model."""
    target_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(checkpoint_path, map_location=target_device)
    model = build_resnet18_classifier(
        n_classes=len(checkpoint.get("classes", CLASSES)),
        freeze_backbone=bool(checkpoint.get("freeze_backbone", True)),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model


def predict_image(
    model: nn.Module,
    image_path: Path,
    device: torch.device | None = None,
) -> Prediction:
    """Predire la classe d'une image PNG PCB."""
    target_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    image = Image.open(image_path).convert("L")
    tensor = get_transfer_transforms()(image).unsqueeze(0).to(target_device)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0)
        confidence, class_index = probabilities.max(dim=0)

    index = int(class_index.item())
    return Prediction(
        class_name=IDX_TO_CLASS[index],
        class_index=index,
        confidence=float(confidence.item()),
    )


def parse_args() -> argparse.Namespace:
    """Parse les arguments CLI."""
    parser = argparse.ArgumentParser(description="Transfer learning PCB Fernando")
    parser.add_argument("--data-dir", type=Path, default=Path("data/pcb_defect_sample"))
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("models/resnet18_transfer_fernando.pt"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--predict", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Point d'entree pour entrainement puis inference optionnelle."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    metrics = train_model(
        data_dir=args.data_dir,
        model_out=args.model_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        freeze_backbone=not args.unfreeze_backbone,
        pretrained=not args.no_pretrained,
    )
    LOGGER.info("Metriques Fernando: %s", metrics)

    if args.predict is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(args.model_out, device=device)
        prediction = predict_image(model, args.predict, device=device)
        LOGGER.info("Prediction Fernando: %s", prediction)


if __name__ == "__main__":
    main()

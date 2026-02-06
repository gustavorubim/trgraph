"""Unified training and evaluation loop for all models."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.datasets.common import GraphData
from src.training.losses import compute_class_weights, focal_loss, weighted_cross_entropy
from src.training.metrics import MetricResult, compute_metrics, find_best_threshold
from src.utils.sampling import get_neighbor_loader
from src.utils.seed import get_device

logger = logging.getLogger(__name__)


class Trainer:
    """Unified trainer supporting full-batch and mini-batch (NeighborLoader) training."""

    def __init__(
        self,
        model: nn.Module,
        data: GraphData,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 200,
        patience: int = 20,
        batch_size: int = 1024,
        num_neighbors: list[int] | None = None,
        loss_type: str = "weighted_ce",
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        device: torch.device | str | None = None,
        results_dir: str | Path = "results",
        run_name: str | None = None,
    ):
        self.device = torch.device(device) if device else get_device()
        self.model = model.to(self.device)
        self.data = data
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.num_neighbors = num_neighbors or [15, 10]
        self.loss_type = loss_type
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        # Compute class weights on train labels
        train_labels = data.y[data.train_mask]
        self.class_weights = compute_class_weights(train_labels, data.num_classes).to(self.device)

        self.uses_graph = getattr(model, "uses_graph", True)

        # TensorBoard
        tb_dir = self.results_dir / "tb" / (run_name or model.__class__.__name__)
        self.writer = SummaryWriter(log_dir=str(tb_dir))

    def _compute_loss(self, logits, targets, mask):
        if self.loss_type == "focal":
            return focal_loss(
                logits, targets, alpha=self.focal_alpha, gamma=self.focal_gamma,
                weight=self.class_weights, mask=mask,
            )
        return weighted_cross_entropy(logits, targets, weight=self.class_weights, mask=mask)

    def train(self) -> dict:
        """Run full training loop with early stopping on val AP."""
        best_val_ap = 0.0
        best_epoch = 0
        best_state = None
        history = {"train_loss": [], "val_ap": [], "val_auroc": []}

        self._log_hparams()

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch()
            val_metrics = self._evaluate(self.data.val_mask)

            history["train_loss"].append(train_loss)
            history["val_ap"].append(val_metrics.ap)
            history["val_auroc"].append(val_metrics.auroc)

            # TensorBoard scalars
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Val/AP", val_metrics.ap, epoch)
            self.writer.add_scalar("Val/AUROC", val_metrics.auroc, epoch)
            self.writer.add_scalar("Val/F1", val_metrics.f1, epoch)
            self.writer.add_scalar("Val/Recall@100", val_metrics.recall_at_100, epoch)
            self.writer.add_scalar("Val/Recall@1000", val_metrics.recall_at_1000, epoch)

            if val_metrics.ap > best_val_ap:
                best_val_ap = val_metrics.ap
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

            if epoch - best_epoch >= self.patience:
                logger.info(f"Early stopping at epoch {epoch} (best: {best_epoch})")
                break

            if epoch % 10 == 0 or epoch == 1:
                logger.info(
                    f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | Val: {val_metrics}"
                )

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        # Tune threshold on validation set
        val_logits = self._get_logits()
        threshold = find_best_threshold(val_logits, self.data.y.to(self.device), self.data.val_mask.to(self.device))

        # Final test evaluation
        test_metrics = self._evaluate(self.data.test_mask, threshold=threshold)
        logger.info(f"Test results: {test_metrics}")

        # Log test metrics to TensorBoard
        for key, value in test_metrics.to_dict().items():
            self.writer.add_scalar(f"Test/{key}", value, best_epoch)

        # Log hparams with final metrics for the HParams dashboard
        self._log_hparams_with_metrics(test_metrics, best_epoch)

        self.writer.flush()

        # Save test predictions (probs + labels) for plotting
        test_probs, test_labels = self._get_test_predictions(threshold)

        results = {
            "best_epoch": best_epoch,
            "best_val_ap": best_val_ap,
            "threshold": threshold,
            "test_metrics": test_metrics.to_dict(),
            "history": history,
            "test_probs": test_probs,
            "test_labels": test_labels,
        }
        return results

    def _log_hparams(self):
        """Log hyperparameters as text to TensorBoard."""
        hparams = {
            "model": self.model.__class__.__name__,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "patience": self.patience,
            "batch_size": self.batch_size,
            "num_neighbors": str(self.num_neighbors),
            "loss_type": self.loss_type,
            "device": str(self.device),
            "num_params": sum(p.numel() for p in self.model.parameters()),
            "num_nodes": self.data.x.size(0),
            "num_edges": self.data.edge_index.size(1),
            "num_features": self.data.x.size(1),
            "num_relations": self.data.num_relations,
            "num_time_steps": self.data.num_time_steps,
            "train_nodes": int(self.data.train_mask.sum()),
            "val_nodes": int(self.data.val_mask.sum()),
            "test_nodes": int(self.data.test_mask.sum()),
            "class_weights": str(self.class_weights.tolist()),
        }
        text = "\n".join(f"**{k}**: {v}" for k, v in hparams.items())
        self.writer.add_text("Hyperparameters", text, 0)

    def _log_hparams_with_metrics(self, test_metrics: MetricResult, best_epoch: int):
        """Log hparams + final metrics for TensorBoard HParams dashboard."""
        hparam_dict = {
            "hparam/model": self.model.__class__.__name__,
            "hparam/lr": self.lr,
            "hparam/weight_decay": self.weight_decay,
            "hparam/batch_size": self.batch_size,
            "hparam/loss_type": self.loss_type,
            "hparam/num_layers": len(self.num_neighbors),
            "hparam/num_params": sum(p.numel() for p in self.model.parameters()),
        }
        metric_dict = {
            "hparam/test_auroc": test_metrics.auroc,
            "hparam/test_ap": test_metrics.ap,
            "hparam/test_f1": test_metrics.f1,
            "hparam/best_epoch": best_epoch,
        }
        self.writer.add_hparams(hparam_dict, metric_dict, run_name=".")

    def close(self):
        """Close the TensorBoard writer."""
        self.writer.close()

    def _train_epoch(self) -> float:
        self.model.train()

        if self.uses_graph:
            return self._train_epoch_minibatch()
        return self._train_epoch_fullbatch()

    def _train_epoch_fullbatch(self) -> float:
        data_dev = self.data.to(self.device)
        self.optimizer.zero_grad()
        logits = self.model(data_dev.x)
        loss = self._compute_loss(logits, data_dev.y, data_dev.train_mask)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def _train_epoch_minibatch(self) -> float:
        loader = get_neighbor_loader(
            self.data, self.data.train_mask,
            num_neighbors=self.num_neighbors, batch_size=self.batch_size,
        )
        total_loss = 0.0
        total_nodes = 0

        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(
                batch.x, batch.edge_index,
                edge_type=batch.edge_type, edge_time=batch.edge_time,
            )
            # Only compute loss on seed nodes (batch_size nodes are first)
            n_seed = batch.batch_size if hasattr(batch, "batch_size") else batch.x.size(0)
            mask = torch.zeros(batch.x.size(0), dtype=torch.bool, device=self.device)
            mask[:n_seed] = True
            mask = mask & batch.train_mask

            loss = self._compute_loss(logits, batch.y, mask)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * mask.sum().item()
            total_nodes += mask.sum().item()

        return total_loss / max(total_nodes, 1)

    @torch.no_grad()
    def _evaluate(self, mask: torch.Tensor, threshold: float | None = None) -> MetricResult:
        self.model.eval()
        logits = self._get_logits()
        return compute_metrics(logits, self.data.y.to(self.device), mask.to(self.device), threshold=threshold)

    @torch.no_grad()
    def _get_test_predictions(self, threshold: float) -> tuple[list[float], list[int]]:
        """Get softmax probabilities and labels for test nodes."""
        self.model.eval()
        logits = self._get_logits()
        mask = self.data.test_mask.to(self.device)
        y = self.data.y.to(self.device)
        valid = (y >= 0) & mask
        probs = torch.softmax(logits[valid], dim=-1)[:, 1].cpu().tolist()
        labels = y[valid].cpu().tolist()
        return probs, labels

    @torch.no_grad()
    def _get_embeddings(self) -> torch.Tensor:
        """Get penultimate-layer embeddings for all nodes (full-batch)."""
        self.model.eval()
        data_dev = self.data.to(self.device)
        if self.uses_graph:
            return self.model.get_embeddings(
                data_dev.x, data_dev.edge_index,
                edge_type=data_dev.edge_type, edge_time=data_dev.edge_time,
            )
        return self.model.get_embeddings(data_dev.x)

    def save_embeddings(self, name: str) -> Path:
        """Save test-node embeddings to a .npz file."""
        embeddings = self._get_embeddings()
        mask = self.data.test_mask.to(self.device)
        y = self.data.y.to(self.device)
        valid = (y >= 0) & mask
        test_emb = embeddings[valid].cpu().numpy()
        test_labels = y[valid].cpu().numpy()
        path = self.results_dir / f"{name}_embeddings.npz"
        np.savez(path, embeddings=test_emb, labels=test_labels)
        logger.info(f"Embeddings saved to {path}")
        return path

    @torch.no_grad()
    def _get_logits(self) -> torch.Tensor:
        """Get logits for all nodes (full-batch inference)."""
        self.model.eval()
        data_dev = self.data.to(self.device)
        if self.uses_graph:
            return self.model(
                data_dev.x, data_dev.edge_index,
                edge_type=data_dev.edge_type, edge_time=data_dev.edge_time,
            )
        return self.model(data_dev.x)

    def save_results(self, results: dict, name: str) -> Path:
        """Save results to JSON."""
        path = self.results_dir / f"{name}.json"
        # Convert numpy/tensor types for JSON serialization
        serializable = _make_serializable(results)
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        logger.info(f"Results saved to {path}")
        return path

    def save_model(self, name: str) -> Path:
        """Save model checkpoint."""
        path = self.results_dir / f"{name}.pt"
        torch.save(self.model.state_dict(), path)
        return path


def _make_serializable(obj):
    """Recursively convert tensors/numpy to Python types for JSON."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serializable(v) for v in obj]
    if isinstance(obj, (torch.Tensor,)):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return obj

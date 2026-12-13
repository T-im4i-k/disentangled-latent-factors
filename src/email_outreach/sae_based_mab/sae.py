import logging
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.init as init
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from email_outreach.utils.common_utils import set_seed

# References:
# - Sedhain S. et al., "AutoRec: Autoencoders Meet Collaborative Filtering," WWW 2015.
#   https://arxiv.org/abs/1508.01195
# - "Shallow linear autoencoders for collaborative filtering" approaches in related CF literature.

logger = logging.getLogger(__name__)


class EarlyStopper:
    def __init__(self, patience: int = 5, min_delta=0.0):
        if type(patience) is not int or (patience != -1 and patience < 1):
            raise ValueError("early_stopping_patience must be a positive integer or -1")
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0

    def __call__(self, metric):
        """Returns True when training should stop."""
        if self.patience == -1:
            return False
        if metric < self.best - self.min_delta:
            self.best = metric
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class ShallowAutoencoder(nn.Module):
    def __init__(self, n: int, d: int, dropout_p=0.0, legacy: bool = True):
        super().__init__()
        self.E = nn.Parameter(torch.empty(n, d))
        self.D = nn.Parameter(torch.empty(n, d))

        init.xavier_uniform_(self.E)
        init.xavier_uniform_(self.D)

        self.dropout = nn.Dropout(p=dropout_p)
        self.bn = nn.LayerNorm(d)
        self.training_metrics = {"train_loss": [], "val_loss": []}

        self.legacy: bool = legacy

    def logit(self, X):
        diag_vals = (self.E * self.D).sum(dim=1)
        hidden = X @ self.E

        hidden = self.bn(hidden)
        hidden = self.dropout(hidden)

        out = hidden @ self.D.t()
        out = out - (X * diag_vals)

        return out

    def forward(self, X):
        return torch.sigmoid(self.logit(X))

    @staticmethod
    def _weighted_bce(reconstruction, target, positive_weight, criterion):
        """Returns the weighted BCE summed over elements, plus the element count."""
        loss = criterion(reconstruction, target)
        weights = torch.where(
            target > 0,
            torch.full_like(target, positive_weight),
            torch.ones_like(target),
        )
        return (loss * weights).sum(), target.numel()

    @torch.no_grad()
    def _evaluate(self, loader, positive_weight, criterion):
        self.eval()
        total_loss, total_count = 0.0, 0
        for batch_data, target_data in loader:
            reconstruction = self.forward(batch_data)
            loss_sum, count = self._weighted_bce(
                reconstruction, target_data, positive_weight, criterion
            )
            total_loss += loss_sum.item()
            total_count += count
        return total_loss / max(total_count, 1)

    def fit(
        self,
        train: Dataset,
        val: Dataset,
        epochs,
        lr,
        batch_size,
        weight_decay,
        positive_weight,
        *,
        early_stopping_patience: int,
    ):

        if self.legacy:
            early_stopping_patience = -1
        
        stop = EarlyStopper(patience=early_stopping_patience)

        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
        optimizer = optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.97)
        criterion = nn.BCELoss(reduction="none")

        self.training_metrics = {"train_loss": [], "val_loss": []}

        for epoch in range(1, epochs + 1):
            self.train()
            epoch_loss, epoch_count = 0.0, 0

            for batch_data, target_data in train_loader:
                optimizer.zero_grad()

                if self.legacy:
                    target_data = batch_data

                reconstruction = self.forward(batch_data)
                loss_sum, count = self._weighted_bce(
                    reconstruction, target_data, positive_weight, criterion
                )

                (loss_sum / count).backward()
                optimizer.step()

                epoch_loss += loss_sum.item()
                epoch_count += count

            scheduler.step()

            train_loss = epoch_loss / max(epoch_count, 1)
            val_loss = self._evaluate(val_loader, positive_weight, criterion)

            self.training_metrics["train_loss"].append(train_loss)
            self.training_metrics["val_loss"].append(val_loss)

            logger.info(
                "Epoch %d/%d - train_loss: %.6f - val_loss: %.6f - lr: %.2e",
                epoch,
                epochs,
                train_loss,
                val_loss,
                scheduler.get_last_lr()[0],
            )

            print(
                f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.6f} - val_loss: {val_loss:.6f} - lr: {scheduler.get_last_lr()[0]:.2e}"
            )

            if stop(val_loss):
                break

        return self.training_metrics

    def predict(self, X):
        self.eval()
        with torch.no_grad():
            return self.forward(X)

    def predict_logit(self, X):
        self.eval()
        with torch.no_grad():
            return self.logit(X)



class LayerStretch(nn.Module):
    def __init__(self, num_features, alpha, eps=1e-5):
        super().__init__()
        self.alpha = alpha
        self.eps = eps
        self.gamma = nn.Parameter(torch.full((num_features,), torch.pi * 0.01))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, X):
        min_ = X.amin(dim=-1, keepdim=True)
        max_ = X.amax(dim=-1, keepdim=True)
        X_hat = (X - min_) / (max_ - min_ + self.eps)
        return X_hat * self.gamma * self.alpha + self.beta


class EulerEncoding(nn.Module):
    def forward(self, X):
        X_cos = torch.cos(X)
        X_sin = torch.sin(X)

        return torch.stack((X_cos, X_sin), dim=-1).flatten(-2)


class LinearizedEulerEncoding(nn.Module):
    """Use the first-order approximation (1, theta) for each angle."""

    def forward(self, theta):
        return torch.stack((torch.ones_like(theta), theta), dim=-1).flatten(-2)


class AbstractDisentanglingAutoencoder(nn.Module, ABC):
    """Autoencoder training and inference for models with traversable latents."""

    def __init__(self):
        super().__init__()
        self.training_metrics = {"train_loss": [], "val_loss": []}

    @abstractmethod
    def encode(self, X):
        """Differentiably map an input batch to its latent factors."""

    @abstractmethod
    def decode(self, X):
        """Differentiably map latent factors to reconstruction logits."""

    @torch.no_grad()
    def latent(self, X):
        """Return latent factors in evaluation mode."""
        self.eval()
        return self.encode(X)

    @torch.no_grad()
    def reconstruction(self, X):
        """Decode latent factors to logits in evaluation mode."""
        self.eval()
        return self.decode(X)

    def logit(self, X):
        return self.decode(self.encode(X))

    def forward(self, X):
        return torch.sigmoid(self.logit(X))

    @staticmethod
    def _weighted_bce(reconstruction, target, positive_weight, criterion):
        """Returns the weighted BCE summed over elements, plus the element count."""
        loss = criterion(reconstruction, target)
        weights = torch.where(
            target > 0,
            torch.full_like(target, positive_weight),
            torch.ones_like(target),
        )
        return (loss * weights).sum(), target.numel()

    @torch.no_grad()
    def _evaluate(self, loader, positive_weight, criterion):
        self.eval()
        total_loss, total_count = 0.0, 0
        for batch_data, target_data in loader:
            reconstruction = self.forward(batch_data)
            loss_sum, count = self._weighted_bce(
                reconstruction, target_data, positive_weight, criterion
            )
            total_loss += loss_sum.item()
            total_count += count
        return total_loss / max(total_count, 1)

    def fit(
        self,
        train: Dataset,
        val: Dataset,
        epochs,
        lr,
        batch_size,
        weight_decay,
        positive_weight,
        *,
        early_stopping_patience: int,
    ):
        stop = EarlyStopper(patience=early_stopping_patience)

        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
        optimizer = optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.97)
        criterion = nn.BCELoss(reduction="none")

        self.training_metrics = {"train_loss": [], "val_loss": []}

        for epoch in range(1, epochs + 1):
            self.train()
            epoch_loss, epoch_count = 0.0, 0

            for batch_data, target_data in train_loader:
                optimizer.zero_grad()

                reconstruction = self.forward(batch_data)
                loss_sum, count = self._weighted_bce(
                    reconstruction, target_data, positive_weight, criterion
                )

                (loss_sum / count).backward()
                optimizer.step()

                epoch_loss += loss_sum.item()
                epoch_count += count

            scheduler.step()

            train_loss = epoch_loss / max(epoch_count, 1)
            val_loss = self._evaluate(val_loader, positive_weight, criterion)

            self.training_metrics["train_loss"].append(train_loss)
            self.training_metrics["val_loss"].append(val_loss)

            logger.info(
                "DA Epoch %d/%d - train_loss: %.6f - val_loss: %.6f - lr: %.2e",
                epoch,
                epochs,
                train_loss,
                val_loss,
                scheduler.get_last_lr()[0],
            )

            print(
                f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.6f} - val_loss: {val_loss:.6f} - lr: {scheduler.get_last_lr()[0]:.2e}"
            )

            if stop(val_loss):
                break

        return self.training_metrics

    @torch.no_grad()
    def predict(self, X):
        self.eval()
        return self.forward(X)

    @torch.no_grad()
    def predict_logit(self, X):
        self.eval()
        return self.logit(X)


class DeepDisentanglingAutoencoder(AbstractDisentanglingAutoencoder):
    def __init__(self, n: int, d: int, dropout_p=0.0):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(n, 2 * d, bias=True),
            nn.ReLU(),
            nn.Linear(2 * d, d, bias=True),
        )

        self.norm = LayerStretch(d, 1)
        self.euler = EulerEncoding()
        self.dropout = nn.Dropout(dropout_p)
        self.decoder = nn.Sequential(nn.Linear(2 * d, n))

    def encode(self, X):
        return self.norm(self.encoder(X))

    def decode(self, X):
        return self.decoder(self.dropout(self.euler(X)))


class ShallowDisentanglingAutoencoder(AbstractDisentanglingAutoencoder):
    def __init__(self, n: int, d: int, dropout_p=0.0):
        super().__init__()
        self.encoder = nn.Linear(n, d, bias=True)
        self.norm = LayerStretch(d, 1)
        self.euler = EulerEncoding()
        self.dropout = nn.Dropout(dropout_p)
        self.decoder = nn.Linear(2 * d, n, bias=True)

    def encode(self, X):
        return self.norm(self.encoder(X))

    def decode(self, X):
        return self.decoder(self.dropout(self.euler(X)))


class ShallowLinearizedEulerAutoencoder(ShallowDisentanglingAutoencoder):
    """Shallow autoencoder with the affine approximation to Euler features."""

    def __init__(self, n: int, d: int, dropout_p=0.0):
        super().__init__(n, d, dropout_p=dropout_p)
        self.add_module("euler", LinearizedEulerEncoding())

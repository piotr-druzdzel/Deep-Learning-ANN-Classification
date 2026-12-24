"""The neural network: a small dense network in PyTorch.

Three hidden layers of 30, 20 and 10 units with dropout, a sigmoid output, Adam, batches of 64,
and early stopping on the validation loss with a patience of 100 epochs. The first version of
this project was written in Keras, and the training here follows Keras in its details: the
initialisation of the layers, the settings of Adam, and early stopping that returns the weights
of the *last* epoch unless it is told to restore the best. The recipe has a switch for that,
because what it changes is one of the things worth measuring.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch import nn


@dataclass(frozen=True)
class Recipe:
    hidden: tuple[int, ...] = (30, 20, 10)
    dropout: float = 0.25
    epochs: int = 500
    batch_size: int = 64
    patience: int = 100
    restore_best: bool = False  # as Keras' EarlyStopping does by default
    learning_rate: float = 1e-3


RECIPE = Recipe()


class Network(nn.Module):
    """Dense layers with ReLU and dropout, and one output: the logit of "malignant"."""

    def __init__(self, inputs: int, recipe: Recipe) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = inputs
        for units in recipe.hidden:
            layers += [nn.Linear(width, units), nn.ReLU(), nn.Dropout(recipe.dropout)]
            width = units
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)
        for layer in self.layers:
            if isinstance(layer, nn.Linear):  # as Keras initialises a Dense layer
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.layers(features).squeeze(1)
        return logits


@dataclass
class Training:
    model: Network  # with the weights the recipe asks for: the last ones, or the best
    history: pd.DataFrame  # one row per epoch: loss, accuracy, val_loss, val_accuracy
    best_epoch: int  # the epoch with the lowest validation loss
    last_epoch: int  # the epoch at which training stopped
    best_state: dict[str, torch.Tensor]  # the weights at the best epoch

    def best_model(self) -> Network:
        """A copy of the network with the weights it had at its best epoch."""
        model = copy.deepcopy(self.model)
        model.load_state_dict(self.best_state)
        model.eval()
        return model


def train(
    x: np.ndarray,
    y: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    recipe: Recipe = RECIPE,
    seed: int = 0,
) -> Training:
    """Train until the validation loss has not improved for ``recipe.patience`` epochs."""
    torch.set_num_threads(1)  # the data is tiny; one thread is fastest and repeatable
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    features, labels = torch.from_numpy(x).float(), torch.from_numpy(y).float()
    features_validation = torch.from_numpy(x_validation).float()
    labels_validation = torch.from_numpy(y_validation).float()
    model = Network(features.shape[1], recipe)
    optimiser = torch.optim.Adam(model.parameters(), lr=recipe.learning_rate, eps=1e-7)
    loss_of = nn.BCEWithLogitsLoss()

    rows = []
    best_loss, best_epoch, best_state = math.inf, 0, copy.deepcopy(model.state_dict())
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        total, right = 0.0, 0
        for chosen in torch.randperm(len(features), generator=shuffle).split(recipe.batch_size):
            logits = model(features[chosen])
            loss = loss_of(logits, labels[chosen])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(chosen)
            right += int(((logits > 0) == (labels[chosen] > 0.5)).sum())
        model.eval()
        with torch.no_grad():
            logits = model(features_validation)
            validation_loss = loss_of(logits, labels_validation).item()
            validation_right = int(((logits > 0) == (labels_validation > 0.5)).sum())
        rows.append(
            {
                "epoch": epoch,
                "loss": total / len(features),
                "accuracy": right / len(features),
                "val_loss": validation_loss,
                "val_accuracy": validation_right / len(features_validation),
            }
        )
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= recipe.patience:
            break
    last_epoch = len(rows)
    if recipe.restore_best:
        model.load_state_dict(best_state)
    model.eval()
    return Training(model, pd.DataFrame(rows), best_epoch, last_epoch, best_state)


@torch.no_grad()
def predict(model: Network, x: np.ndarray) -> np.ndarray:
    """Probability of "malignant" for each row."""
    model.eval()
    probabilities: np.ndarray = torch.sigmoid(model(torch.from_numpy(x).float())).numpy()
    return probabilities


class NetworkClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """The network as a scikit-learn estimator, so that it can be cross-validated like the rest.

    A quarter of the training data is set aside to decide when to stop, and
    the features are scaled to 0..1 with the minima and maxima of the rows the weights are
    fitted on. The weights therefore see three quarters of what another model would get.
    """

    def __init__(
        self, recipe: Recipe = RECIPE, validation_fraction: float = 0.25, seed: int = 0
    ) -> None:
        self.recipe = recipe
        self.validation_fraction = validation_fraction
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        x_train, x_validation, y_train, y_validation = train_test_split(
            np.asarray(X, dtype=float),
            np.asarray(y),
            test_size=self.validation_fraction,
            stratify=y,
            random_state=self.seed,
        )
        self.scaler_ = MinMaxScaler().fit(x_train)
        self.training_ = train(
            self.scaler_.transform(x_train),
            y_train,
            self.scaler_.transform(x_validation),
            y_validation,
            self.recipe,
            self.seed,
        )
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray, *, best: bool = False) -> np.ndarray:
        """With the weights the recipe kept or, if ``best``, with those of the best epoch."""
        model = self.training_.best_model() if best else self.training_.model
        malignant = predict(model, self.scaler_.transform(np.asarray(X, dtype=float)))
        return np.column_stack([1 - malignant, malignant])

    def predict(self, X: np.ndarray) -> np.ndarray:
        labels: np.ndarray = (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        return labels

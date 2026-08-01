"""
MOCS-2B: 3-class extension of the diffractive optical network.

The binary scheme in ``src.onn`` uses a single detector split into an upper and
lower half (``readout_upper_lower``) and a PhyLL trainer with two goodness
targets. This module generalizes the readout and the physical local learning
trainer to an arbitrary number of classes by splitting the detector into
horizontal bands (top / middle / bottom) and scoring the intensity against one
target band per class.

Reuses the optical building blocks (propagation, encoding, lens, detector,
trainable SLM) from ``src.onn`` unchanged.
"""

import time

import numpy as np
import torch
import torch.nn.functional as F

from src.onn import (
    OpticalNetwork,
    encode_image,
    GRID_SIZE,
    DEVICE,
)

N_CLASSES = 3


# Detector readout ---------------------------------------------------------


def readout_thirds(intensity, n_classes=N_CLASSES):
    """
    Split the detector intensity into ``n_classes`` horizontal bands and
    return ``(band_sums, prediction)`` where prediction is the argmax band.

    Mirrors ``readout_upper_lower`` for the 3-class case (top / middle / bottom).
    """
    grid = intensity.shape[0]
    band = grid // n_classes

    sums = []
    for k in range(n_classes):
        start = k * band
        end = (k + 1) * band if k < n_classes - 1 else grid
        sums.append(intensity[start:end].sum())

    prediction = int(np.argmax(sums))
    return sums, prediction


def _band_targets(grid_size, n_classes=N_CLASSES):
    """
    One target pattern per class: a grid with the k-th horizontal band lit.
    Used as the goodness reference for each class on the detector plane.
    """
    band = grid_size // n_classes

    targets = []
    for k in range(n_classes):
        target = torch.zeros(grid_size, grid_size, device=DEVICE)
        start = k * band
        end = (k + 1) * band if k < n_classes - 1 else grid_size
        target[start:end, :] = 1.0
        targets.append(target)

    return targets


# Physical Local Learning trainer for n classes ----------------------------


class PhyLLTrainer3C:
    """
    PhyLL trainer for a multi-class readout.

    Each class owns one detector band (top / middle / bottom). For a positive
    sample of class ``label`` we want the intensity concentrated in band
    ``label``; a negative sample (drawn from any other class) must not be.
    The goodness of a field is the cosine similarity of its intensity to the
    label's band target, and prediction is the argmax goodness over classes.
    """

    def __init__(
        self,
        network,
        grid_size=GRID_SIZE,
        threshold=5.0,
        lr=1e-3,
        n_classes=N_CLASSES,
    ):
        self.network = network
        self.threshold = threshold
        self.n_classes = n_classes

        self.optimizer = torch.optim.Adam(self.network.layer.parameters(), lr=lr)

        self.targets = _band_targets(grid_size, n_classes)

    def goodness(self, intensity, label):
        target = self.targets[label]

        intensity = intensity.flatten()
        target = target.flatten()

        intensity = F.normalize(intensity.unsqueeze(0), dim=1)
        target = F.normalize(target.unsqueeze(0), dim=1)

        return torch.sum(intensity * target, dim=1)

    def local_loss(self, positive_intensity, negative_intensity, label):
        g_pos = self.goodness(positive_intensity, label)
        g_neg = self.goodness(negative_intensity, label)

        delta = g_pos - g_neg
        return F.softplus(-self.threshold * delta).mean()

    def compute_loss(self, positive_field, negative_field, label):
        positive_intensity = self.network(positive_field)
        negative_intensity = self.network(negative_field)
        return self.local_loss(positive_intensity, negative_intensity, label)

    def train_step(self, positive_field, negative_field, label):
        self.optimizer.zero_grad()

        loss = self.compute_loss(positive_field, negative_field, label)

        loss.backward()
        self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def predict(self, field):
        intensity = self.network(field)
        scores = [
            self.goodness(intensity, k).item() for k in range(self.n_classes)
        ]
        return int(np.argmax(scores))


# Shared training / evaluation loops ---------------------------------------


def evaluate_network_3c(trainer, X, y, n_eval=500):
    """Goodness-based accuracy on the first ``n_eval`` samples."""
    trainer.network.eval()
    n_test = min(n_eval, len(y))

    t_start = time.time()
    with torch.no_grad():
        test_preds = np.array(
            [trainer.predict(encode_image(X[i])) for i in range(n_test)]
        )

    final_test_acc = np.mean(test_preds == y[:n_test])
    inference_time = time.time() - t_start

    return final_test_acc, inference_time, test_preds


def train_phyll_3c(
    X_train,
    y_train,
    X_test,
    y_test,
    network,
    trainer,
    n_epochs=30,
    batch_size=100,
    n_eval=500,
    verbose=True,
):
    """Train a multi-class optical network with PhyLL.

    Returns ``(train_losses, train_accs, test_accs)``, one entry per epoch.
    """
    train_losses = []
    train_accs = []
    test_accs = []

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        network.train()
        epoch_loss = 0.0

        indices = np.random.permutation(len(X_train))
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]

            batch_loss = 0.0
            for idx in batch:
                positive = encode_image(X_train[idx])

                neg_idx = np.random.choice(np.where(y_train != y_train[idx])[0])
                negative = encode_image(X_train[neg_idx])
                batch_loss += trainer.train_step(positive, negative, int(y_train[idx]))

            epoch_loss += batch_loss / len(batch)

        avg_loss = epoch_loss / (len(indices) / batch_size)
        train_losses.append(avg_loss)

        tr_acc, _, _ = evaluate_network_3c(trainer, X_train, y_train, n_eval)
        te_acc, _, _ = evaluate_network_3c(trainer, X_test, y_test, n_eval)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)

        if verbose:
            dt = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{n_epochs} | "
                f"loss={avg_loss:.4f} | "
                f"train={tr_acc:.2%} | "
                f"test={te_acc:.2%} | "
                f"{dt:.1f}s"
            )

    return train_losses, train_accs, test_accs

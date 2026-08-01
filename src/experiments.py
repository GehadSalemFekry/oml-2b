"""
Experimentation utilities for the MOCS-2B diffractive optical network.

All training and evaluation is delegated to the shared loops in ``src.onn``
(``train_phyll`` / ``evaluate_network``); this module only orchestrates the
experiments on top of them:

    - run_experiment : train one network under a given config, return
                       final metrics + full training history.
    - grid_search    : run run_experiment for a list of configs and
                       collect a results table (pure stdlib, no pandas).

No new dependencies beyond numpy / torch / the rest of the project.
"""

import csv
import time

import numpy as np
import torch

from src.onn import (
    OpticalNetwork,
    PhyLLTrainer,
    train_phyll,
    evaluate_network,
    GRID_SIZE,
    DEVICE,
)

# --------------------------------------------------------------------------
# Single training run
# --------------------------------------------------------------------------


def run_experiment(
    X_train,
    y_train,
    X_test,
    y_test,
    *,
    mode="amplitude",
    z1=0.02,
    z2=0.02,
    threshold=5.0,
    lr=1e-3,
    n_epochs=10,
    batch_size=100,
    n_train=None,
    seed=0,
    verbose=False,
):
    """Train one optical network under a given config.

    Training and per-epoch goodness evaluation are handled by ``train_phyll``
    (the notebook-exact loop in ``src.onn``, using the fixed ``encode_image``
    input encoding); final metrics come from ``evaluate_network``.

    Returns a dict with:
        config               : the resolved config (incl. actual n_train)
        final_train_acc / final_test_acc : goodness-based accuracies
        final_loss           : mean per-sample loss of last epoch
        train_time_s         : wall-clock training time (incl. eval)
        inference_ms         : per-sample evaluation time (from evaluate_network)
        train_losses / train_accs / test_accs : per-epoch histories
        network / trainer    : the trained objects (for inspection)
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    network = OpticalNetwork(grid_size=GRID_SIZE, mode=mode, z1=z1, z2=z2).to(DEVICE)
    trainer = PhyLLTrainer(
        network=network, grid_size=GRID_SIZE, threshold=threshold, lr=lr
    )

    n = len(X_train) if n_train is None else min(n_train, len(X_train))
    idx = rng.permutation(len(X_train))[:n]
    Xs, ys = X_train[idx], y_train[idx]

    t0 = time.time()
    train_losses, train_accs, test_accs = train_phyll(
        Xs,
        ys,
        X_test,
        y_test,
        network,
        trainer,
        n_epochs=n_epochs,
        batch_size=batch_size,
        verbose=verbose,
    )
    train_time_s = time.time() - t0

    tr_g, _, _ = evaluate_network(trainer, Xs, ys, len(ys))
    te_g, te_time, _ = evaluate_network(trainer, X_test, y_test, len(y_test))
    inference_ms = 1000.0 * te_time / len(y_test)

    return {
        "config": {
            "mode": mode,
            "z1": z1,
            "z2": z2,
            "threshold": threshold,
            "lr": lr,
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "n_train": n,
            "seed": seed,
        },
        "final_train_acc": tr_g,
        "final_test_acc": te_g,
        "final_loss": train_losses[-1],
        "train_time_s": train_time_s,
        "inference_ms": inference_ms,
        "train_losses": train_losses,
        "train_accs": train_accs,
        "test_accs": test_accs,
        "network": network,
        "trainer": trainer,
    }


# --------------------------------------------------------------------------
# Grid search
# --------------------------------------------------------------------------

_METRIC_KEYS = (
    "final_train_acc",
    "final_test_acc",
    "final_loss",
    "train_time_s",
    "inference_ms",
)


def grid_search(
    base_configs,
    X_train,
    y_train,
    X_test,
    y_test,
    common=None,
    verbose=True,
):
    """Run run_experiment for every config and collect a results table.

    base_configs : iterable of dicts; each holds the hyperparameters to vary
                   (each overrides the matching key in `common`).
    common       : dict of hyperparameters shared by all runs.

    Returns a list of dicts (one per run): the resolved config + metric keys.
    """
    if common is None:
        common = {}

    rows = []
    for i, cfg in enumerate(base_configs):
        merged = {**common, **cfg}
        if verbose:
            print(f"[{i + 1}/{len(base_configs)}] {cfg}")
        res = run_experiment(X_train, y_train, X_test, y_test, **merged)
        row = dict(merged)
        for key in _METRIC_KEYS:
            row[key] = res[key]
        rows.append(row)

    return rows


def save_rows(rows, path):
    """Write a grid_search result table to CSV (flattened config + metrics)."""
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def print_rows(rows, keys=None):
    """Pretty-print a grid_search result table."""
    if not rows:
        print("(no results)")
        return
    cols = keys or list(rows[0].keys())
    header = " | ".join(str(c) for c in cols)
    print(header)
    print("-" * max(len(header), 10))
    for r in rows:
        print(" | ".join(f"{r[c]}" for c in cols))

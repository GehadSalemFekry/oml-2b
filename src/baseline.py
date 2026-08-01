import numpy as np
from sklearn.linear_model import LogisticRegression
from torchvision import datasets, transforms


def load_mnist_binary(max_per_class: int = 1000):
    """
    Load MNIST and return only digits 1 and 7.

    Returns:
        X_train, y_train, X_test, y_test
        - X: (N, 784) float32 in [0, 1]
        - y: (N,) int  (0 = digit 1, 1 = digit 7)
    """
    transform = transforms.ToTensor()

    train_ds = datasets.MNIST("data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=transform)

    def filter_ds(ds, max_n):
        X, y = [], []
        counts = {1: 0, 7: 0}
        for img, label in ds:
            if label in (1, 7) and counts[label] < max_n:
                X.append(img.numpy().reshape(-1))
                y.append(0 if label == 1 else 1)
                counts[label] += 1
            if counts[1] >= max_n and counts[7] >= max_n:
                break
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    X_train, y_train = filter_ds(train_ds, max_per_class)
    X_test, y_test = filter_ds(test_ds, max_per_class)

    return X_train, y_train, X_test, y_test


def load_mnist_nclass(digits=(1, 4, 7), max_per_class=1000):
    """
    Load MNIST and return a balanced subset of ``len(digits)`` classes.

    Args:
        digits:        tuple of MNIST digit labels to keep (e.g. (1, 4, 7)).
        max_per_class: max samples per class.

    Returns:
        X_train, y_train, X_test, y_test
        - X: (N, 784) float32 in [0, 1]
        - y: (N,) int  (0, 1, ..., len(digits)-1, mapped from ``digits``)
    """
    transform = transforms.ToTensor()

    train_ds = datasets.MNIST("data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=transform)

    digits = tuple(digits)
    label_to_idx = {d: i for i, d in enumerate(digits)}

    def filter_ds(ds, max_n):
        X, y = [], []
        counts = {d: 0 for d in digits}
        for img, label in ds:
            if label in digits and counts[label] < max_n:
                X.append(img.numpy().reshape(-1))
                y.append(label_to_idx[label])
                counts[label] += 1
            if all(c >= max_n for c in counts.values()):
                break
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    X_train, y_train = filter_ds(train_ds, max_per_class)
    X_test, y_test = filter_ds(test_ds, max_per_class)

    return X_train, y_train, X_test, y_test


def train_baseline(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model

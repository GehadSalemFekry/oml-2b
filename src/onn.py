"""
src/onn.py - Optical Neural Network for MOCS-2B

Adaptive Diffractive Layer (MOCS-2) with Physical Local Learning (PhyLL).

Plain functions for stateless operations.
Classes only where mutable state is needed.
"""

import numpy as np

# Physical Constants
WAVELENGTH = 632.8e-9       # HeNe laser wavelength (meters)
PIXEL_PITCH = 10e-6          # SLM pixel pitch (meters)
GRID_SIZE = 100              # Diffractive element size (100x100)


class AngularSpectrumPropagation:
    """
    Free-space propagation using the Angular Spectrum Method.

        E_out = IFFT{ H(kx,ky) * FFT{E_in} }
    where H = exp(j 2pi z sqrt(1/lambda^2 - fx^2 - fy^2))
    for propagating waves only (evanescent waves dropped).
    """

    def __init__(self, wavelength: float = WAVELENGTH,
                 pixel_pitch: float = PIXEL_PITCH,
                 grid_size: int = GRID_SIZE):
        self.wavelength = wavelength
        self.N = grid_size

        fx = np.fft.fftfreq(grid_size, d=pixel_pitch)
        fy = np.fft.fftfreq(grid_size, d=pixel_pitch)
        FX, FY = np.meshgrid(fx, fy)
        self.freq_sq = FX**2 + FY**2
        self.prop_mask = self.freq_sq < 1.0 / wavelength**2

    def propagate(self, E: np.ndarray, z: float) -> np.ndarray:
        H = np.zeros((self.N, self.N), dtype=complex)
        H[self.prop_mask] = np.exp(
            1j * 2.0 * np.pi * z * np.sqrt(
                1.0 / self.wavelength**2 - self.freq_sq[self.prop_mask]
            )
        )
        return np.fft.ifft2(H * np.fft.fft2(E))


def encode_image(image: np.ndarray, grid_size: int = GRID_SIZE) -> np.ndarray:
    """
    Encode a 28x28 MNIST image into a grid_size x grid_size amplitude field.

    1. Normalize pixels to [0, 1].
    2. Tile 3x3 -> 84x84 (extract multiple features per pass).
    3. Zero-pad to grid_size x grid_size (centered).
    """
    img = image.reshape(28, 28).copy() if image.ndim == 1 else image.copy()
    img = img.astype(np.float64)
    lo, hi = img.min(), img.max()
    if hi - lo > 1e-10:
        img = (img - lo) / (hi - lo)

    tiled = np.tile(img, (3, 3))                     # 84x84
    field = np.zeros((grid_size, grid_size))
    off = (grid_size - 84) // 2                       # 8 for N=100
    field[off:off + 84, off:off + 84] = tiled
    return field


def lens_fft(E: np.ndarray) -> np.ndarray:
    """Ideal thin lens: Fourier transform of the field."""
    return np.fft.fft2(E)


def detect_intensity(E: np.ndarray) -> np.ndarray:
    """Measure intensity I = |E|^2."""
    return np.abs(E)**2


def readout_upper_lower(I: np.ndarray) -> tuple[float, float, int]:
    """Classify by comparing total power in upper vs. lower half."""
    mid = I.shape[0] // 2
    p_up = float(I[:mid, :].sum())
    p_dn = float(I[mid:, :].sum())
    label = 0 if p_up >= p_dn else 1
    return p_up, p_dn, label


def init_weights(grid_size: int = GRID_SIZE) -> np.ndarray:
    """Initialize diffractive layer weights."""
    return np.random.uniform(0.3, 0.7, (grid_size, grid_size))


def forward_pass(E_field: np.ndarray, weights: np.ndarray,
                 propagator: AngularSpectrumPropagation,
                 z1: float = 0.02, z2: float = 0.02) -> np.ndarray:
    """
    Run the full optical system.

    E_field --[ASM, z1]--> weights (element-wise) --> lens FFT --[ASM, z2]--> |E|^2
    """
    E = propagator.propagate(E_field, z1)
    E = E * weights
    E = lens_fft(E)
    E = propagator.propagate(E, z2)
    return detect_intensity(E)


class PhyLLTrainer:
    """
    Physical Local Learning trainer for MOCS-2B.

    Local loss = cosine similarity between detected intensity and a
    half-plane target vector (upper half for digit 1, lower for digit 7).

    Positive data: image + correct label.
    Negative data: image + wrong label.

    Weight updates: multi-sample SPSA with momentum.
    """

    def __init__(self, grid_size: int = GRID_SIZE, threshold: float = 5.0,
                 lr: float = 0.5, epsilon: float = 0.03,
                 n_spsa: int = 5, momentum: float = 0.9):
        self.N = grid_size
        self.threshold = threshold
        self.lr = lr
        self.epsilon = epsilon
        self.n_spsa = n_spsa
        self.momentum = momentum

        # Half-plane target vectors
        mid = grid_size // 2
        tv0 = np.zeros(grid_size ** 2)
        tv0[:mid * grid_size] = 1.0           # upper half = digit 1
        tv1 = np.zeros(grid_size ** 2)
        tv1[mid * grid_size:] = 1.0           # lower half = digit 7
        self.target_vectors = {0: tv0 / np.linalg.norm(tv0),
                               1: tv1 / np.linalg.norm(tv1)}

        self._velocity = np.zeros((grid_size, grid_size))

    # ----------------------------------------------------------
    def goodness(self, I_flat: np.ndarray, label: int) -> float:
        tv = self.target_vectors[label]
        na, nb = np.linalg.norm(I_flat), np.linalg.norm(tv)
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(I_flat, tv) / (na * nb))

    def _loss(self, g_pos: float, g_neg: float) -> float:
        x = self.threshold * (g_pos - g_neg)
        if x > 20:
            return 0.0
        if x < -20:
            return -x
        return float(np.log1p(np.exp(-x)))

    # ----------------------------------------------------------
    def _batch_loss(self, W, fields, labels_gt, labels_wrong, propagator,
                    z1, z2):
        loss = 0.0
        for fld, gt, wr in zip(fields, labels_gt, labels_wrong):
            I = forward_pass(fld, W, propagator, z1, z2).flatten()
            loss += self._loss(self.goodness(I, gt), self.goodness(I, wr))
        return loss / len(fields)

    def _estimate_gradient(self, W, fields, pos_labels, neg_labels,
                           propagator, z1, z2):
        grad_accum = np.zeros_like(W)
        total_loss = 0.0
        for _ in range(self.n_spsa):
            D = np.random.choice([-1.0, 1.0], size=W.shape)
            Wp = np.clip(W + self.epsilon * D, 0, 1)
            Wm = np.clip(W - self.epsilon * D, 0, 1)
            lp = self._batch_loss(Wp, fields, pos_labels, neg_labels,
                                  propagator, z1, z2)
            lm = self._batch_loss(Wm, fields, pos_labels, neg_labels,
                                  propagator, z1, z2)
            grad_accum += (lp - lm) / (2.0 * self.epsilon + 1e-30) * D
            total_loss += 0.5 * (lp + lm)
        return total_loss / self.n_spsa, grad_accum / self.n_spsa

    # ----------------------------------------------------------
    def train_epoch(self, images: np.ndarray, labels: np.ndarray,
                    weights: np.ndarray, propagator: AngularSpectrumPropagation,
                    z1: float = 0.02, z2: float = 0.02,
                    batch_size: int = 100) -> float:
        n = len(labels)
        idx = np.random.permutation(n)
        total_loss = 0.0
        n_batches = 0

        for s in range(0, n, batch_size):
            batch = idx[s:s + batch_size]
            fields, pos_labels, neg_labels = [], [], []

            for i in batch:
                img, lbl = images[i], int(labels[i])
                wrong = 1 - lbl
                fields.append(encode_image(img, self.N))
                pos_labels.append(lbl)
                neg_labels.append(wrong)

            loss, grad = self._estimate_gradient(
                weights, fields, pos_labels, neg_labels, propagator, z1, z2
            )

            self._velocity = self.momentum * self._velocity - self.lr * grad
            weights[:] = np.clip(weights + self._velocity, 0.0, 1.0)

            total_loss += loss
            n_batches += 1

        return total_loss / max(n_batches, 1)

    # ----------------------------------------------------------
    def predict(self, image: np.ndarray, weights: np.ndarray,
                propagator: AngularSpectrumPropagation,
                z1: float = 0.02, z2: float = 0.02) -> int:
        E = encode_image(image, self.N)
        I = forward_pass(E, weights, propagator, z1, z2).flatten()
        best_label, best_g = 0, -1e9
        for lbl in (0, 1):
            g = self.goodness(I, lbl)
            if g > best_g:
                best_g = g
                best_label = lbl
        return best_label

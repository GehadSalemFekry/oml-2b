import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ------------------------------------------------------------
# Device
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# Physical constants
# ------------------------------------------------------------

WAVELENGTH = 632.8e-9
PIXEL_PITCH = 10e-6
GRID_SIZE = 100


# ------------------------------------------------------------
# Angular Spectrum Propagation
# ------------------------------------------------------------

class AngularSpectrumPropagation(nn.Module):

    def __init__(
        self,
        wavelength=WAVELENGTH,
        pixel_pitch=PIXEL_PITCH,
        grid_size=GRID_SIZE,
    ):
        super().__init__()

        self.wavelength = wavelength
        self.grid_size = grid_size

        fx = torch.fft.fftfreq(
            grid_size,
            d=pixel_pitch,
            device=DEVICE,
        )

        fy = torch.fft.fftfreq(
            grid_size,
            d=pixel_pitch,
            device=DEVICE,
        )

        FX, FY = torch.meshgrid(
            fx,
            fy,
            indexing="ij",
        )

        freq_sq = FX**2 + FY**2

        self.register_buffer(
            "freq_sq",
            freq_sq,
        )

        self.register_buffer(
            "mask",
            freq_sq < (1.0 / wavelength**2),
        )

    def forward(
        self,
        field,
        z,
    ):

        H = torch.zeros_like(
            self.freq_sq,
            dtype=torch.complex64,
        )

        H[self.mask] = torch.exp(
            1j
            * 2
            * torch.pi
            * z
            * torch.sqrt(
                1.0 / self.wavelength**2
                - self.freq_sq[self.mask]
            )
        )

        return torch.fft.ifft2(
            H * torch.fft.fft2(field)
        )


# ------------------------------------------------------------
# Image Encoding
# ------------------------------------------------------------

def encode_image(
    image,
    grid_size=GRID_SIZE,
):

    if isinstance(image, np.ndarray):
        image = torch.tensor(
            image,
            dtype=torch.float32,
            device=DEVICE,
        )

    image = image.reshape(28, 28)

    image = image.float()

    image = image - image.min()

    if image.max() > 0:
        image = image / image.max()

    tiled = image.repeat(3, 3)

    field = torch.zeros(
        grid_size,
        grid_size,
        device=DEVICE,
    )

    offset = (grid_size - 84) // 2

    field[
        offset:offset + 84,
        offset:offset + 84,
    ] = tiled

    return field.to(torch.complex64)


# ------------------------------------------------------------
# Ideal Lens
# ------------------------------------------------------------

def lens_fft(field):

    return torch.fft.fft2(field)


# ------------------------------------------------------------
# Detector
# ------------------------------------------------------------

def detect_intensity(field):

    return torch.abs(field) ** 2


# ------------------------------------------------------------
# Readout
# ------------------------------------------------------------

def readout_upper_lower(intensity):

    mid = intensity.shape[0] // 2

    upper = intensity[:mid].sum()

    lower = intensity[mid:].sum()

    prediction = 0 if upper >= lower else 1

    return upper, lower, prediction


# ------------------------------------------------------------
# Trainable Diffractive Layer
# ------------------------------------------------------------

class DiffractiveLayer(nn.Module):
    """
    Trainable Spatial Light Modulator (SLM).

    Supports:
        - amplitude modulation
        - phase modulation
    """

    def __init__(
        self,
        grid_size=GRID_SIZE,
        mode="amplitude",
    ):
        super().__init__()

        self.mode = mode

        if mode == "amplitude":

            self.weights = nn.Parameter(
                torch.rand(
                    grid_size,
                    grid_size,
                    device=DEVICE,
                )
            )

        elif mode == "phase":

            self.phase = nn.Parameter(
                2 * torch.pi *
                torch.rand(
                    grid_size,
                    grid_size,
                    device=DEVICE,
                )
            )

        else:
            raise ValueError(
                "mode must be 'amplitude' or 'phase'"
            )

    def forward(self, field):

        if self.mode == "amplitude":

            transmission = torch.sigmoid(self.weights)

            return field * transmission

        phase = self.phase

        return field * torch.exp(1j * phase)


# ------------------------------------------------------------
# Complete Optical Network
# ------------------------------------------------------------

class OpticalNetwork(nn.Module):
    """
    Optical Neural Network

    Input
      ↓
    ASM
      ↓
    Diffractive Layer
      ↓
    Lens FFT
      ↓
    ASM
      ↓
    Intensity
    """

    def __init__(
        self,
        grid_size=GRID_SIZE,
        mode="amplitude",
        z1=0.02,
        z2=0.02,
    ):
        super().__init__()

        self.z1 = z1
        self.z2 = z2

        self.propagator = AngularSpectrumPropagation(
            grid_size=grid_size
        )

        self.layer = DiffractiveLayer(
            grid_size=grid_size,
            mode=mode,
        )

    def forward(self, field):

        # Free-space propagation
        field = self.propagator(
            field,
            self.z1,
        )

        # Trainable SLM
        field = self.layer(field)

        # Thin lens
        field = lens_fft(field)

        # Free-space propagation
        field = self.propagator(
            field,
            self.z2,
        )

        # Detector
        intensity = detect_intensity(field)

        return intensity
    
# ------------------------------------------------------------
# Physical Local Learning Trainer
# ------------------------------------------------------------

class PhyLLTrainer:

    def __init__(
        self,
        network,
        grid_size=GRID_SIZE,
        threshold=5.0,
        lr=1e-3,
    ):

        self.network = network
        self.threshold = threshold

        self.optimizer = torch.optim.Adam(
            self.network.layer.parameters(),
            lr=lr,
        )

        mid = grid_size // 2

        target0 = torch.zeros(grid_size, grid_size, device=DEVICE)
        target0[:mid, :] = 1.0

        target1 = torch.zeros(grid_size, grid_size, device=DEVICE)
        target1[mid:, :] = 1.0

        self.targets = {
            0: target0,
            1: target1,
        }

    # --------------------------------------------------------

    def goodness(self, intensity, label):

        target = self.targets[label]

        intensity = intensity.flatten()
        target = target.flatten()

        intensity = F.normalize(intensity.unsqueeze(0), dim=1)
        target = F.normalize(target.unsqueeze(0), dim=1)

        return torch.sum(intensity * target, dim=1)

    # --------------------------------------------------------

    def local_loss(
        self,
        positive_intensity,
        negative_intensity,
        label,
    ):

        g_pos = self.goodness(
            positive_intensity,
            label,
        )

        g_neg = self.goodness(
            negative_intensity,
            label,
        )

        delta = g_pos - g_neg

        return F.softplus(
            -self.threshold * delta
        ).mean()

    # --------------------------------------------------------

    def train_step(
        self,
        positive_field,
        negative_field,
        label,
    ):

        self.optimizer.zero_grad()

        positive_intensity = self.network(
            positive_field
        )

        negative_intensity = self.network(
            negative_field
        )

        loss = self.local_loss(
            positive_intensity,
            negative_intensity,
            label,
        )

        loss.backward()

        self.optimizer.step()

        return loss.item()

    # --------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        field,
    ):

        intensity = self.network(field)

        g0 = self.goodness(
            intensity,
            0,
        )

        g1 = self.goodness(
            intensity,
            1,
        )

        return int(g1 > g0)
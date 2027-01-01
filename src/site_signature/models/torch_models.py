from __future__ import annotations

import numpy as np

from .base import Predictor


def _require_torch():
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "torch models require the optional dependency group: pip install -e '.[deep]'"
        ) from error
    return torch


def build_resnet1d(n_leads: int = 12, n_classes: int = 5, width: int = 64):
    torch = _require_torch()
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(in_channels, out_channels, 7, stride=stride, padding=3, bias=False)
            self.bn1 = nn.BatchNorm1d(out_channels)
            self.conv2 = nn.Conv1d(out_channels, out_channels, 5, padding=2, bias=False)
            self.bn2 = nn.BatchNorm1d(out_channels)
            self.act = nn.ReLU(inplace=True)
            self.shortcut = nn.Identity()
            if stride != 1 or in_channels != out_channels:
                self.shortcut = nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                    nn.BatchNorm1d(out_channels),
                )

        def forward(self, x):
            residual = self.shortcut(x)
            x = self.act(self.bn1(self.conv1(x)))
            x = self.bn2(self.conv2(x))
            return self.act(x + residual)

    class ResNet1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(n_leads, width, 15, stride=2, padding=7, bias=False),
                nn.BatchNorm1d(width),
                nn.ReLU(inplace=True),
            )
            self.blocks = nn.Sequential(
                Block(width, width),
                Block(width, width * 2, stride=2),
                Block(width * 2, width * 2),
                Block(width * 2, width * 4, stride=2),
            )
            self.head = nn.Linear(width * 4, n_classes)

        def forward(self, x):
            features = self.blocks(self.stem(x))
            pooled = features.mean(dim=2)
            return self.head(pooled)

    return ResNet1D()


class TorchPredictor:
    def __init__(self, module, n_classes: int = 5) -> None:
        self.torch = _require_torch()
        self.module = module
        self.n_classes = int(n_classes)
        self.module.eval()

    def _tensor(self, signals: np.ndarray):
        array = np.asarray(signals, dtype=np.float32).transpose(0, 2, 1)
        return self.torch.from_numpy(np.ascontiguousarray(array))

    def predict_proba(self, signals: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            logits = self.module(self._tensor(signals))
        return self.torch.softmax(logits, dim=1).cpu().numpy()

    def input_gradients(
        self, signals: np.ndarray, class_index: int | np.ndarray | None = None
    ) -> np.ndarray:
        tensor = self._tensor(signals).requires_grad_(True)
        logits = self.module(tensor)
        probs = self.torch.softmax(logits, dim=1)
        if class_index is None:
            chosen = probs.argmax(dim=1)
        else:
            chosen = self.torch.as_tensor(
                np.broadcast_to(np.asarray(class_index, dtype=int), (len(signals),)),
                device=logits.device,
            )
        selected = probs.gather(1, chosen[:, None]).sum()
        grads = self.torch.autograd.grad(selected, tensor)[0]
        return grads.cpu().numpy().transpose(0, 2, 1)

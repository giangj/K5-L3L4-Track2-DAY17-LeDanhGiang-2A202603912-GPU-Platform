from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 2
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)
_NORM_CACHE: dict = {}

def _prep_gpu(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float32).mul_(1.0 / 255.0)
    xf = F.interpolate(xf, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    key = (xf.device, xf.dtype)
    if key not in _NORM_CACHE:
        m = torch.tensor(MEAN, device=xf.device, dtype=xf.dtype).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=xf.device, dtype=xf.dtype).view(1, 3, 1, 1)
        _NORM_CACHE[key] = (m, s)
    m, s = _NORM_CACHE[key]
    return xf.sub_(m).div_(s)

class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(np.ascontiguousarray(d[f"x_{split}"].transpose(0, 3, 1, 2)))
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)

def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.12, momentum=0.9, weight_decay=5e-4)

def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    loss_buf = []
    for x, y in loader:
        x = _prep_gpu(x.to(device, non_blocking=True))
        y = y.to(device, non_blocking=True)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_buf.append(loss.detach())
    return torch.stack(loss_buf).cpu().tolist()

def prepare_for_inference(model, device):
    return model.to(device).eval()

@torch.inference_mode()
def infer_step(model, x):
    return model(_prep_gpu(x))

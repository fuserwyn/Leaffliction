"""Training loop of LeafNet."""
import random
import time

import numpy as np
import torch
from torch import nn

from ..model import LeafNet, to_tensor


def random_flip(x):
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    if random.random() < 0.5:
        x = torch.flip(x, dims=[2])
    return x


@torch.no_grad()
def recalibrate_bn(model, x, device, bs=256):
    """Recompute the BatchNorm statistics on the training images with the
    final weights. The running averages kept during training lag behind
    the weights, which breaks predictions on small data sets."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # exact average over all batches
    model.train()
    for i in range(0, len(x), bs):
        model(to_tensor(x[i:i + bs]).to(device))
    model.eval()


def train_model(x, y, n_classes, epochs, device, bs=64, lr=2e-3,
                min_steps=20):
    model = LeafNet(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # small data sets: repeat the images so each epoch has min_steps steps
    steps_per_epoch = max((len(x) + bs - 1) // bs, min_steps)
    n_perms = -(-steps_per_epoch * bs // len(x))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=epochs * steps_per_epoch)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.concatenate([np.random.permutation(len(x))
                                for _ in range(n_perms)])
        t0, total, correct, loss_sum = time.time(), 0, 0, 0.0
        for s in range(steps_per_epoch):
            idx = order[s * bs:(s + 1) * bs]
            xb = random_flip(to_tensor(x[idx])).to(device)
            yb = torch.from_numpy(y[idx]).to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(idx)
        print(f"  epoch {epoch:>2}/{epochs}  loss {loss_sum / total:.4f}  "
              f"train acc {correct / total:.4f}  ({time.time() - t0:.0f}s)")
    recalibrate_bn(model, x, device)
    return model

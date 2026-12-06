"""Everything the tour shows, computed on one real validation image with
the project's own functions and the trained model of learnings.zip."""
import json
import math
import os
import random
import re
import threading
import zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from leaffliction.augmentation import AUGMENTATIONS
from leaffliction.data import is_image, plant_of
from leaffliction.model import load_model, preprocess, to_tensor
from leaffliction.transformation import TRANSFORMATIONS, apply_mask, \
    disease_mask, leaf_mask

from .utils import HISTORY, data_url, find_learnings, heat, num

AUGMENTED = re.compile(r"_(%s)\.[^.]+$" % "|".join(AUGMENTATIONS))
VAL_RATIO, SEED, BATCH, LR, WD, EPOCHS, SMOOTH = \
    0.2, 42, 64, 2e-3, 1e-4, 15, 0.05


class Store:
    """Image lists of a learnings .zip (or directory)."""

    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if zipfile.is_zipfile(path) \
            else None
        if self.zip:
            names = self.zip.namelist()
        else:
            names = [os.path.relpath(os.path.join(d, f), path)
                     for d, _, fs in os.walk(path) for f in fs]
        self.val, self.train_orig, self.train_all = {}, {}, {}
        for name in sorted(names):
            parts = name.replace("\\", "/").split("/")
            if not is_image(name) or len(parts) < 3:
                continue
            cls = parts[-2]
            if "validation" in parts:
                self.val.setdefault(cls, []).append(name)
            elif "augmented_directory" in parts:
                self.train_all.setdefault(cls, []).append(name)
                if not AUGMENTED.search(parts[-1]):
                    self.train_orig.setdefault(cls, []).append(name)

    def read(self, name):
        if self.zip:
            data = self.zip.read(name)
        else:
            with open(os.path.join(self.path, name), "rb") as f:
                data = f.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read image {name}")
        return img


def otsu_stats(channel):
    """Otsu threshold of a uint8 channel and the class statistics."""
    t, _ = cv2.threshold(channel, 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hist = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    k = np.arange(256)
    lo = k <= t
    w0, w1 = p[lo].sum(), p[~lo].sum()
    mu0 = (k[lo] * p[lo]).sum() / w0
    mu1 = (k[~lo] * p[~lo]).sum() / w1
    return {"t": num(t, 0), "w0": num(w0, 4), "w1": num(w1, 4),
            "mu0": num(mu0, 2), "mu1": num(mu1, 2),
            "var_b": num(w0 * w1 * (mu0 - mu1) ** 2, 2),
            "hist": [num(x, 5) for x in p]}


def aug_params(name, w, h, seed):
    """Replay the random draws of the augmentation (same order as in
    Augmentation.py) to show the parameters that were used."""
    r = random.Random(seed)
    if name == "Rotate":
        angle = r.choice([-1, 1]) * r.uniform(15, 45)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        x, y = w / 2 + 60, h / 2
        return {"angle": num(angle, 2), "cos": num(m[0, 0], 4),
                "sin": num(m[0, 1], 4), "m": [[num(v, 3) for v in row]
                                              for row in m],
                "x": x, "y": y,
                "x2": num(m[0, 0] * x + m[0, 1] * y + m[0, 2], 1),
                "y2": num(m[1, 0] * x + m[1, 1] * y + m[1, 2], 1)}
    if name == "Shear":
        s = r.choice([-1, 1]) * r.uniform(0.15, 0.3)
        x, y = 100, 200
        return {"s": num(s, 4), "h": h, "x": x, "y": y,
                "x2": num(x + s * (y - h / 2), 1)}
    if name == "Skew":
        d = r.uniform(0.1, 0.25)
        return {"d": num(d, 4), "side": "left" if r.random() < 0.5
                else "right", "px": num(w * d, 1)}
    if name == "Crop":
        scale = r.uniform(0.7, 0.85)
        ch, cw = int(h * scale), int(w * scale)
        return {"scale": num(scale, 4), "ch": ch, "cw": cw,
                "y": r.randint(0, h - ch), "x": r.randint(0, w - cw), "w": w}
    if name == "Distortion":
        amp = r.uniform(4, 8) * w / 256
        period = r.uniform(40, 80) * w / 256
        x, y = 100, 50
        return {"amp": num(amp, 3), "period": num(period, 2), "x": x,
                "y": y, "x2": num(x + amp * math.sin(2 * math.pi * y
                                                     / period), 2)}
    return {"w": w, "x": 100, "x2": w - 1 - 100}


class Session:
    def __init__(self, learnings=None):
        self.lock = threading.Lock()
        self.path = learnings or find_learnings()
        self.store = Store(self.path)
        self.device = torch.device("cpu")
        self.model, self.classes, self.size = load_model(
            self.path, self.device)
        self.model.eval()
        with open(HISTORY, encoding="utf-8") as f:
            self.history = json.load(f)
        self.accuracy = {"state": "idle"}
        if not self.store.val:
            raise ValueError(f"no validation images in {self.path}")

    # ------------------------------------------------------------ data

    def overview(self):
        return {"classes": self.classes,
                "examples": {c: len(v) for c, v in self.store.val.items()},
                "learnings": os.path.basename(self.path)}

    def dataset(self):
        rows = []
        for c in self.classes:
            n_val = len(self.store.val.get(c, []))
            n_tr = len(self.store.train_orig.get(c, []))
            rows.append({"name": c, "plant": plant_of(c), "n": n_tr + n_val,
                         "train": n_tr, "val": n_val,
                         "final": len(self.store.train_all.get(c, []))})
        total = sum(r["n"] for r in rows)
        plants = {}
        for r in rows:
            plants[r["plant"]] = plants.get(r["plant"], 0) + r["n"]
        return {"rows": rows, "total": total, "plants": plants,
                "target": max(r["train"] for r in rows),
                "train_total": sum(r["final"] for r in rows),
                "val_total": sum(r["val"] for r in rows)}

    # ------------------------------------------------------------ tour

    def build(self, cls=None, index=0):
        with self.lock:
            cls = cls if cls in self.store.val else (
                "Apple_rust" if "Apple_rust" in self.store.val
                else sorted(self.store.val)[0])
            names = self.store.val[cls]
            index = int(np.clip(int(index or 0), 0, len(names) - 1))
            img = self.store.read(names[index])
            data = self.dataset()
            out = {"overview": self.overview(), "dataset": data,
                   "example": {"cls": cls, "index": index,
                               "count": len(names),
                               "file": os.path.basename(names[index]),
                               "image": data_url(img, 256)},
                   "augment": self.augment(img),
                   "transform": self.transform(img),
                   "history": self.history}
            out.update(self.network(img, cls, data))
            return out

    def augment(self, img):
        h, w = img.shape[:2]
        out = []
        for k, name in enumerate(AUGMENTATIONS):
            seed = 7 + k
            res = AUGMENTATIONS[name](img, random.Random(seed))
            out.append({"name": name, "image": data_url(res, 256),
                        "p": aug_params(name, w, h, seed)})
        return {"w": w, "h": h, "items": out}

    def transform(self, img):
        lab_b = cv2.GaussianBlur(
            cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 2], (5, 5), 0)
        sat = cv2.GaussianBlur(
            cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1], (5, 5), 0)
        mask = leaf_mask(img)
        leaf = int((mask > 0).sum())
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        m = cv2.moments(cnt)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        bx, by, bw, bh = cv2.boundingRect(cnt)
        px = img[int(cy), int(cx)].astype(int)
        b, g, r = (int(v) for v in px)
        vmax, vmin = max(b, g, r), min(b, g, r)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[int(cy), int(cx)]
        dis = int((disease_mask(img, mask) > 0).sum())
        images = {"original": data_url(img, 256),
                  "mask": data_url(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                                   256)}
        for name, fn in TRANSFORMATIONS.items():
            images[name] = data_url(fn(img, mask), 256)
        images["Masked"] = data_url(apply_mask(img, mask), 256)
        return {"otsu_b": otsu_stats(lab_b), "otsu_s": otsu_stats(sat),
                "leaf": leaf, "pixels": int(mask.size),
                "m00": num(m["m00"], 1), "m10": num(m["m10"], 0),
                "m01": num(m["m01"], 0), "cx": num(cx, 2), "cy": num(cy, 2),
                "box": [bx, by, bw, bh], "pixel": {"b": b, "g": g, "r": r,
                                                   "max": vmax, "min": vmin,
                                                   "s": int(hsv[1]),
                                                   "h": int(hsv[0])},
                "disease": dis, "images": images}

    # ------------------------------------------------------------ network

    def network(self, img, cls, data):
        model = self.model
        x_rgb = preprocess(img, self.size)
        t = to_tensor(x_rgb[None])
        # preprocessing of one pixel: INTER_AREA halves 256 -> 128 by
        # averaging 2x2 blocks, then (v / 255 - 0.5) / 0.5
        r0, c0 = 64, 64
        block = img[2 * r0:2 * r0 + 2, 2 * c0:2 * c0 + 2, 2].astype(int)
        pre = {"r": r0, "c": c0, "block": block.tolist(),
               "v": int(x_rgb[r0, c0, 0]), "x": num(t[0, 0, r0, c0], 5),
               "input": data_url(cv2.cvtColor(x_rgb, cv2.COLOR_RGB2BGR))}

        with torch.no_grad():
            recs, h = [], t
            for blk in model.features:
                rec = []
                for layer in blk:
                    h = layer(h)
                    rec.append(h)
                recs.append(rec)
            feat = h
            g = feat.mean(dim=(2, 3))[0]
            logits = model.head(feat)[0]

        conv = model.features[0][0]
        bn = model.features[0][1]
        relu1 = recs[0][2][0]
        k = int(relu1[:, r0, c0].argmax())
        patch = t[0, :, r0 - 1:r0 + 2, c0 - 1:c0 + 2]
        wk = conv.weight[k].detach()
        terms = (wk * patch).flatten()
        z = float(terms.sum())
        assert abs(z - float(recs[0][0][0, k, r0, c0])) < 1e-3
        gamma, beta = bn.weight[k].item(), bn.bias[k].item()
        mu, var, eps = bn.running_mean[k].item(), \
            bn.running_var[k].item(), bn.eps
        y = gamma * (z - mu) / math.sqrt(var + eps) + beta
        assert abs(y - float(recs[0][1][0, k, r0, c0])) < 1e-3
        names = ["R", "G", "B"]
        conv_terms = [{"w": num(wk[c, i, j], 4), "x": num(patch[c, i, j], 4),
                       "ch": names[c], "i": i, "j": j}
                      for c in range(3) for i in range(3) for j in range(3)]

        after = recs[0][5][0]
        k2 = int(after.mean(dim=(1, 2)).argmax())
        pooled_map = recs[0][6][0, k2]
        pr, pc = divmod(int(pooled_map.argmax()), pooled_map.shape[1])
        window = after[k2, 2 * pr:2 * pr + 2, 2 * pc:2 * pc + 2]
        pooled = float(recs[0][6][0, k2, pr, pc])

        layers, maps = [], []
        cin, size = 3, self.size
        for i, blk in enumerate(model.features):
            cout = blk[0].out_channels
            params = sum(p.numel() for p in blk.parameters())
            layers.append({"cin": cin, "cout": cout, "in": size,
                           "out": size // 2, "params": int(params),
                           "conv1": 9 * cin * cout, "conv2": 9 * cout * cout,
                           "bn": 4 * cout})
            out = recs[i][6][0]
            top = out.mean(dim=(1, 2)).argsort(descending=True)[:6]
            maps.append([data_url(heat(out[j].numpy()), 128, png=True)
                         for j in top])
            cin, size = cout, size // 2
        conv1_maps = [data_url(heat(relu1[j].numpy()), 128, png=True)
                      for j in relu1.mean(dim=(1, 2)).argsort(
                          descending=True)[:6]]
        head_params = sum(p.numel() for p in model.head.parameters())
        total = sum(p.numel() for p in model.parameters())

        lin = model.head[-1]
        W, bvec = lin.weight.detach(), lin.bias.detach()
        probs = torch.softmax(logits, 0)
        pred = int(probs.argmax())
        true = self.classes.index(cls)
        j = int(g.argmax())
        contrib = (W[pred] * g)
        top = contrib.abs().argsort(descending=True)[:3]
        n_cls = len(self.classes)
        q = torch.full((n_cls,), SMOOTH / n_cls)
        q[true] += 1 - SMOOTH
        loss = float(-(q * torch.log_softmax(logits, 0)).sum())
        ref = float(F.cross_entropy(logits[None], torch.tensor([true]),
                                    label_smoothing=SMOOTH))
        assert abs(loss - ref) < 1e-5
        dz = probs - q
        dw = float(dz[true] * g[j])
        dg = float((W[:, j] * dz).sum())
        # one AdamW step on that weight, checked against torch
        lr0 = LR / 25
        w_old = float(W[true, j])
        p = torch.nn.Parameter(torch.tensor([w_old]))
        opt = torch.optim.AdamW([p], lr=lr0, weight_decay=WD)
        p.grad = torch.tensor([dw])
        opt.step()
        m1, v1 = 0.1 * dw, 0.001 * dw * dw
        mh, vh = m1 / 0.1, v1 / 0.001
        w_new = w_old * (1 - lr0 * WD) - lr0 * mh / (math.sqrt(vh) + 1e-8)
        assert abs(w_new - p.item()) < 1e-7

        n_train = data["train_total"]
        steps = max(-(-n_train // BATCH), 20)
        return {
            "preprocess": pre,
            "conv": {"k": k, "r": r0, "c": c0, "terms": conv_terms,
                     "z": num(z, 4), "cout": conv.out_channels},
            "bn": {"gamma": num(gamma, 4), "beta": num(beta, 4),
                   "mu": num(mu, 4), "var": num(var, 4), "eps": eps,
                   "y": num(y, 4), "relu": num(max(0.0, y), 4)},
            "pool": {"k": k2, "r": pr, "c": pc,
                     "window": [[num(v, 4) for v in row]
                                for row in window.tolist()],
                     "max": num(pooled, 4)},
            "arch": {"layers": layers, "head": int(head_params),
                     "total": int(total), "size": self.size,
                     "maps": maps, "conv1": conv1_maps,
                     "classes": n_cls},
            "head": {"j": j, "g": [num(v, 4) for v in g.tolist()],
                     "gj": num(g[j], 4),
                     "cell_sum": num(feat[0, j].sum(), 3),
                     "pred": pred, "true": true,
                     "top": [{"k": int(i), "w": num(W[pred, i], 4),
                              "g": num(g[i], 4)} for i in top],
                     "bias": num(bvec[pred], 4),
                     "logits": [num(v, 4) for v in logits.tolist()]},
            "softmax": {"max": num(logits.max(), 4),
                        "exp": [num(math.exp(v - float(logits.max())), 5)
                                for v in logits.tolist()],
                        "sum": num(torch.exp(logits - logits.max()).sum(),
                                   5),
                        "p": [num(v, 5) for v in probs.tolist()]},
            "loss": {"eps": SMOOTH, "K": n_cls, "q_true": num(q[true], 5),
                     "q_other": num(SMOOTH / n_cls, 5), "L": num(loss, 5),
                     "p_true": num(probs[true], 5),
                     "dz": [num(v, 5) for v in dz.tolist()]},
            "grad": {"j": j, "dz_true": num(dz[true], 5),
                     "g_j": num(g[j], 4), "dw": num(dw, 6),
                     "dg": num(dg, 6), "lr0": lr0, "wd": WD,
                     "w_old": num(w_old, 6), "w_new": num(w_new, 8),
                     "m": num(m1, 8), "v": num(v1, 10)},
            "train": {"n": n_train, "batch": BATCH, "steps": steps,
                      "epochs": EPOCHS, "total_steps": steps * EPOCHS,
                      "lr_max": LR, "lr0": lr0, "lr_end": lr0 / 1e4,
                      "peak": int(0.3 * steps * EPOCHS), "wd": WD,
                      "lr_curve": self.lr_curve(steps * EPOCHS)},
        }

    @staticmethod
    def lr_curve(total, points=60):
        """OneCycleLR (cos annealing) as torch computes it."""
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=LR)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR,
                                                    total_steps=total)
        out, every = [], max(1, total // points)
        for s in range(total):
            if s % every == 0:
                out.append([s, sched.get_last_lr()[0]])
            opt.step()
            sched.step()
        return out

    # ------------------------------------------------------------ accuracy

    def start_accuracy(self):
        with self.lock:
            if self.accuracy["state"] != "idle":
                return self.accuracy
            self.accuracy = {"state": "running", "done": 0,
                             "total": sum(len(v) for v in
                                          self.store.val.values())}
        threading.Thread(target=self._accuracy, daemon=True).start()
        return self.accuracy

    def _accuracy(self):
        per = {}
        try:
            for cls, names in self.store.val.items():
                label = self.classes.index(cls)
                ok = 0
                for i in range(0, len(names), 64):
                    batch = np.stack([preprocess(self.store.read(n),
                                                 self.size)
                                      for n in names[i:i + 64]])
                    with torch.no_grad():
                        pred = self.model(to_tensor(batch)).argmax(1)
                    ok += int((pred == label).sum())
                    self.accuracy["done"] += len(batch)
                per[cls] = [ok, len(names)]
            good = sum(v[0] for v in per.values())
            total = sum(v[1] for v in per.values())
            self.accuracy = {"state": "done", "per_class": per,
                             "correct": good, "total": total,
                             "acc": good / total}
        except Exception as e:  # shown in the page, not a crash
            self.accuracy = {"state": "failed", "error": str(e)}

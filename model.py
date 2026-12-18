"""Image + formula -> lattice (a, b, c), gamma class, formula-units multiplier Z, and an embedding.

CNN: timm ResNet-34 (ImageNet-pretrained) on the 256x256 STEM image, concatenated with a
composition descriptor built from the *reduced* chemical formula given in the question text.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
import timm

from common import Composition, Element

GAMMA_CLASSES = [90.0, 120.0, 119.0, 60.0]  # 'other' -> index 4 (rare: 115-118 etc.)
Z_CLASSES = [1, 2, 4]


def gamma_class(g):
    for i, v in enumerate(GAMMA_CLASSES):
        if abs(g - v) < 0.5:
            return i
    return len(GAMMA_CLASSES)


_PROPS = {}


def _eprops(el):
    if el not in _PROPS:
        e = Element(el)
        def f(x, d=0.0):
            try:
                return float(x) if x is not None else d
            except Exception:
                return d
        _PROPS[el] = np.array([e.Z / 100, f(e.X, 2.0) / 4, f(e.atomic_radius, 1.5) / 3, e.row / 7, e.group / 18,
                               f(e.atomic_mass) / 250])
    return _PROPS[el]


def comp_features(formula):
    c = Composition(formula).reduced_composition
    frac = np.zeros(100, np.float32)
    P, w = [], []
    for el, amt in c.items():
        frac[el.Z - 1] = amt / c.num_atoms
        P.append(_eprops(el.symbol)); w.append(amt)
    P, w = np.array(P), np.array(w) / sum(w)
    desc = np.concatenate([(P * w[:, None]).sum(0), P.max(0), P.min(0),
                           [c.num_atoms / 10, len(c) / 5]])
    return np.concatenate([frac, desc]).astype(np.float32)


class Net(nn.Module):
    def __init__(self, nfeat, backbone="resnet34"):
        super().__init__()
        self.cnn = timm.create_model(backbone, pretrained=True, num_classes=0, in_chans=1)
        d = self.cnn.num_features
        self.comp = nn.Sequential(nn.Linear(nfeat, 128), nn.GELU(), nn.Linear(128, 128))
        self.trunk = nn.Sequential(nn.Linear(d + 128, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 256), nn.GELU())
        self.reg = nn.Linear(256, 3)
        self.gam = nn.Linear(256, len(GAMMA_CLASSES) + 1)
        self.zc = nn.Linear(256, len(Z_CLASSES))

    def forward(self, x, cf):
        h = self.cnn(x)
        e = self.trunk(torch.cat([h, self.comp(cf)], 1))
        return self.reg(e), self.gam(e), self.zc(e), h


def _prep(imgs):
    x = torch.from_numpy(imgs).float().div(255.0)[:, None]
    m = x.mean((2, 3), keepdim=True); s = x.std((2, 3), keepdim=True) + 1e-3
    return (x - m) / s


def train_and_predict(imgs_tr, formulas_tr, recs_tr, eval_sets, epochs=40, seed=0, device="cuda", log=print):
    """Train on (imgs_tr, ...) and return for each eval set (imgs, formulas) a dict of predictions.
    Also returns embeddings of the training images (eval mode, no aug) for retrieval."""
    torch.manual_seed(seed); np.random.seed(seed)
    X = _prep(imgs_tr)
    CF = torch.from_numpy(np.stack([comp_features(f) for f in formulas_tr]))
    abc = np.stack([r["abc"] for r in recs_tr]).astype(np.float32)
    mu, sd = abc.mean(0), abc.std(0)
    Y = torch.from_numpy((abc - mu) / sd)
    G = torch.tensor([gamma_class(r["angles"][2]) for r in recs_tr])
    Zt = torch.tensor([Z_CLASSES.index(int(round(len(r["species"]) / Composition(f).reduced_composition.num_atoms)))
                       for r, f in zip(recs_tr, formulas_tr)])
    net = Net(CF.shape[1]).to(device)
    params = [{"params": net.cnn.parameters(), "lr": 3e-4},
              {"params": [p for n, p in net.named_parameters() if not n.startswith("cnn.")], "lr": 1e-3}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    bs = 64
    steps = epochs * int(np.ceil(len(X) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-4, 1e-3], total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            x = X[idx].to(device)
            # augmentation: flips that keep the x/y axes (lattice params invariant), noise, contrast
            if np.random.rand() < 0.5: x = x.flip(3)
            if np.random.rand() < 0.5: x = x.flip(2)
            x = x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=device)) + 0.2 * torch.rand(len(x), 1, 1, 1, device=device) * torch.randn_like(x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r, g, z, _ = net(x, CF[idx].to(device))
            loss = Fnn.smooth_l1_loss(r.float(), Y[idx].to(device), beta=0.1) \
                + 0.3 * Fnn.cross_entropy(g.float(), G[idx].to(device)) + 0.3 * Fnn.cross_entropy(z.float(), Zt[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item() * len(idx)
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d} loss {tot / n:.4f}")

    @torch.no_grad()
    def infer(imgs, formulas):
        net.eval()
        Xe = _prep(imgs)
        Ce = torch.from_numpy(np.stack([comp_features(f) for f in formulas]))
        outs = {"abc": [], "gamma_p": [], "z_p": [], "emb": []}
        for k in range(0, len(Xe), 128):
            x = Xe[k:k + 128].to(device); c = Ce[k:k + 128].to(device)
            acc = None
            for fl in [(), (3,), (2,), (2, 3)]:  # test-time augmentation over flips
                xx = x.flip(fl) if fl else x
                r, g, z, h = net(xx, c)
                vals = [r, g.softmax(1), z.softmax(1), Fnn.normalize(h, dim=1)]
                acc = vals if acc is None else [a + v for a, v in zip(acc, vals)]
            acc = [a / 4 for a in acc]
            outs["abc"].append(acc[0].cpu().numpy() * sd + mu)
            outs["gamma_p"].append(acc[1].cpu().numpy())
            outs["z_p"].append(acc[2].cpu().numpy())
            outs["emb"].append(Fnn.normalize(acc[3], dim=1).cpu().numpy())
        return {k: np.concatenate(v) for k, v in outs.items()}

    res = [infer(im, fo) for im, fo in eval_sets]
    train_emb = infer(imgs_tr, formulas_tr)["emb"]
    return res, train_emb

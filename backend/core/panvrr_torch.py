"""panvrr_torch: data sampling, architectures, losses, training, checkpointing and inference."""
from __future__ import annotations
import time, random, inspect, itertools, contextlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import panvrr_core as C

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def amp_context(enabled):
    return torch.autocast("cuda", dtype=torch.float16) if enabled and DEVICE.type == "cuda" else contextlib.nullcontext()

# ================================================================ data
class Store:
    """Read-only access to Notebook 01 arrays: <case>_img.npy (int16 HU), <case>_lab.npy, <case>_coords.npz."""
    def __init__(self, processed_dir, geometry_dir, normalization):
        self.p, self.g, self.norm = Path(processed_dir), Path(geometry_dir), normalization
    def image(self, case): return np.load(self.p / f"{case}_img.npy", mmap_mode="r")
    def label(self, case): return np.load(self.p / f"{case}_lab.npy", mmap_mode="r")
    def coords(self, case):
        with np.load(self.p / f"{case}_coords.npz") as z: return z["mass"], z["pancreas"]
    def meta(self, case): return C.load_json(self.g / f"{case}.json")

def normalize(x, stats):
    if not np.isfinite(stats["std"]) or stats["std"] < 1e-6: raise ValueError("Invalid normalization SD")
    return (np.clip(x.astype(np.float32), stats["clip_low"], stats["clip_high"]) - stats["mean"]) / stats["std"]

def _crop(a, start, size, fill):
    out = np.full(size, fill, a.dtype)
    src = tuple(slice(max(0, s), min(n, s + k)) for s, k, n in zip(start, size, a.shape))
    dst = tuple(slice(sl.start - s, sl.stop - s) for sl, s in zip(src, start))
    out[dst] = a[src]
    return out

class PatchDataset(Dataset):
    """Deterministic foreground-aware sampling: item i of epoch e depends only on (seed, e, i)."""
    def __init__(self, store, cases, stats, patch, length, mode="3d", context=5, p_mass=0.33, p_pancreas=0.33, seed=0):
        self.store, self.cases, self.stats = store, list(cases), stats
        self.patch, self.length, self.mode, self.context = tuple(patch), length, mode, context
        self.p_mass, self.p_panc, self.seed, self.epoch = p_mass, p_pancreas, seed, 0
    def __len__(self): return self.length
    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        case = self.cases[int(rng.integers(len(self.cases)))]
        img, lab = self.store.image(case), self.store.label(case)
        mass, panc = self.store.coords(case)
        r = rng.random()
        pool = mass if (r < self.p_mass and len(mass)) else (panc if (r < self.p_mass + self.p_panc and len(panc)) else None)
        center = pool[rng.integers(len(pool))] if pool is not None else np.array([rng.integers(n) for n in img.shape])
        depth = self.patch[0] if self.mode == "3d" else (1 if self.mode == "2d" else self.context)
        size = (depth,) + self.patch[-2:]
        start = []
        for ax, (c, k, n) in enumerate(zip(center, size, img.shape)):
            if ax == 0 and self.mode != "3d":
                start.append(int(c) - k // 2); continue
            jitter = int(rng.integers(-k // 4, k // 4 + 1)) if k >= 4 else 0
            s = int(c) - k // 2 + jitter
            start.append(int(np.clip(s, min(0, n - k), max(0, n - k))))
        x = normalize(_crop(np.asarray(img), start, size, -1024), self.stats)
        y = _crop(np.asarray(lab), start, size, 0).astype(np.int64)
        if pool is mass and len(mass) and not (y == 2).any():
            raise RuntimeError(f"{case}: mass-centred crop contains no mass; inspect coordinates and crop")
        if self.mode == "3d": return torch.from_numpy(x[None]), torch.from_numpy(y), case
        return torch.from_numpy(x), torch.from_numpy(y[depth // 2]), case

def augment(x, y):
    """GPU augmentation: flips, in-plane rotation/scale, intensity scale/shift and noise."""
    B = x.shape[0]; nd = x.ndim - 2
    xs, ys = [], []
    for b in range(B):
        xb, yb = x[b:b + 1], y[b:b + 1]
        for ax in range(nd):
            if random.random() < 0.5: xb, yb = xb.flip(ax + 2), yb.flip(ax + 1)
        if random.random() < 0.3:
            ang, sc = random.uniform(-0.26, 0.26), random.uniform(0.85, 1.15)
            H, W = xb.shape[-2:]
            c, s = np.cos(ang) / sc, np.sin(ang) / sc
            theta = torch.tensor([[c, -s * H / W, 0], [s * W / H, c, 0]], device=x.device, dtype=torch.float32)[None]
            flat = xb.reshape(1, -1, H, W)
            yflat = yb.reshape(1, -1, H, W).float()
            grid = F.affine_grid(theta, (1, 1, H, W), align_corners=False)
            flat = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False)
            yflat = F.grid_sample(yflat, grid, mode="nearest", padding_mode="zeros", align_corners=False)
            xb, yb = flat.reshape(xb.shape), yflat.reshape(yb.shape).long()
        if random.random() < 0.3: xb = xb * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
        if random.random() < 0.15: xb = xb + torch.randn_like(xb) * random.uniform(0.01, 0.1)
        if random.random() < 0.15: xb = (xb - xb.mean()) * random.uniform(0.75, 1.25) + xb.mean()
        if random.random() < 0.15:
            lo, rng_ = xb.min(), (xb.max() - xb.min()).clamp_min(1e-6)
            xb = ((xb - lo) / rng_).clamp(0, 1) ** random.uniform(0.7, 1.5) * rng_ + lo
        xs.append(xb); ys.append(yb)
    return torch.cat(xs), torch.cat(ys)

# ================================================================ architectures
def plan_strides(spacing_zyx, patch, levels):
    """Anisotropy-aware pooling: an axis is pooled only when its spacing is within 2x of the finest axis."""
    sp = list(map(float, spacing_zyx)); size = list(patch); kernels, strides = [], [(1, 1, 1)]
    for _ in range(levels):
        k = tuple(3 if s <= 2 * min(sp) else 1 for s in sp); kernels.append(k)
        if len(kernels) == levels: break
        st = tuple(2 if (kk == 3 and n % 2 == 0 and n >= 8) else 1 for kk, n in zip(k, size))
        strides.append(st)
        sp = [s * t for s, t in zip(sp, st)]; size = [n // t for n, t in zip(size, st)]
    return kernels, strides

def _conv(dim): return nn.Conv3d if dim == 3 else nn.Conv2d
def _norm(dim): return nn.InstanceNorm3d if dim == 3 else nn.InstanceNorm2d

class Block(nn.Module):
    def __init__(self, ci, co, kernel, stride=1, residual=False, dim=3):
        super().__init__()
        pad = tuple(k // 2 for k in kernel)
        Conv, Norm = _conv(dim), _norm(dim)
        self.c1 = Conv(ci, co, kernel, stride, pad, bias=False); self.n1 = Norm(co, affine=True)
        self.c2 = Conv(co, co, kernel, 1, pad, bias=False); self.n2 = Norm(co, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=False)
        self.residual = residual
        flat = stride in (1, (1, 1, 1), (1, 1))
        self.skip = (nn.Identity() if ci == co and flat else nn.Sequential(Conv(ci, co, 1, stride, bias=False), Norm(co, affine=True))) if residual else None
    def forward(self, x):
        y = self.act(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        if self.residual: y = y + self.skip(x)
        return self.act(y)

class UNet(nn.Module):
    """3-D U-Net; residual=True gives ResUNet."""
    def __init__(self, in_ch, out_ch, base, kernels, strides, residual=False, deep_supervision=True, dim=3):
        super().__init__()
        chans = [min(base * 2 ** i, 320) for i in range(len(kernels))]
        self.channels, self.strides, self.ds = chans, strides, deep_supervision
        ks = [tuple(k[-dim:]) for k in kernels]; ss = [tuple(s[-dim:]) for s in strides]
        self.enc = nn.ModuleList([Block(in_ch if i == 0 else chans[i - 1], c, ks[i], ss[i], residual, dim) for i, c in enumerate(chans)])
        Up = nn.ConvTranspose3d if dim == 3 else nn.ConvTranspose2d
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for i in range(len(chans) - 2, -1, -1):
            self.up.append(Up(chans[i + 1], chans[i], ss[i + 1], ss[i + 1]))
            self.dec.append(Block(2 * chans[i], chans[i], ks[i], 1, residual, dim))
        self.head = _conv(dim)(chans[0], out_ch, 1)
        self.aux_heads = nn.ModuleList([_conv(dim)(chans[i], out_ch, 1) for i in (1, 2) if i < len(chans) - 1])
    def features(self, x):
        skips = []
        for e in self.enc: x = e(x); skips.append(x)
        y = skips[-1]; decs = []
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            s = skips[len(skips) - 2 - j]; y = up(y)
            y = dec(torch.cat([s, y], 1)); decs.append(y)
        return y, skips[0], decs
    def forward(self, x):
        y, _, decs = self.features(x)
        out = self.head(y)
        if not (self.training and self.ds): return out
        return [out] + [h(decs[-2 - i]) for i, h in enumerate(self.aux_heads)]

class Unwrap(nn.Module):
    """Uniform interface for third-party models that return a tensor or a list of deep-supervision outputs."""
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x):
        out = self.net(x)
        if isinstance(out, (list, tuple)):
            return list(out[:3]) if self.training else out[0]
        return out

def mednext_backend():
    try:
        from nnunet_mednext import create_mednext_v1
        return "official"
    except ImportError:
        from monai.networks.nets import create_mednext
        return "monai"

def build_mednext(in_ch, out_ch, deep_supervision, kernel=3, backend=None):
    """Use the explicitly recorded implementation when restoring cross-account weights."""
    backend=backend or mednext_backend()
    if backend=="official":
        from nnunet_mednext import create_mednext_v1
        net=create_mednext_v1(num_input_channels=in_ch,num_classes=out_ch,model_id="S",kernel_size=kernel,deep_supervision=deep_supervision)
        return net,"official nnunet_mednext (MedNeXt-S)"
    if backend=="monai":
        from monai.networks.nets import create_mednext
        net=create_mednext(variant="S",spatial_dims=3,in_channels=in_ch,out_channels=out_ch,kernel_size=kernel,deep_supervision=deep_supervision)
        return net,"MONAI port of MedNeXt-S (NOT the official repository; report it as such)"
    raise RuntimeError(f"Unknown MedNeXt backend {backend}")

def build_swin(in_ch, out_ch, patch):
    from monai.networks.nets import SwinUNETR
    params = inspect.signature(SwinUNETR.__init__).parameters
    kwargs = dict(in_channels=in_ch, out_channels=out_ch, feature_size=48, use_checkpoint=True)
    if "img_size" in params and params["img_size"].default is inspect.Parameter.empty:
        kwargs["img_size"] = tuple(patch)
    return SwinUNETR(**kwargs)

MODEL_SPECS = {
    "UNet3D": dict(id="B01", mode="3d"), "ResUNet3D": dict(id="B02", mode="3d"), "SwinUNETR": dict(id="B03", mode="3d"),
    "MedNeXtS": dict(id="B04", mode="3d"), "nnUNetv2": dict(id="B05", mode="external"), "PanAVRR": dict(id="P01", mode="3d"),
}

def patch_for(name, profile):
    p = C.PROFILES[profile]
    if MODEL_SPECS.get(name, {}).get("mode") in ("2d", "25d"): return (1,) + tuple(p["patch2d"])
    return tuple(p["patch_swin"] if name == "SwinUNETR" else p["patch3d"])

def build_model(name, cfg):
    """cfg needs: patch, base, levels, spacing_zyx; PanAVRR also needs cfg['variant']."""
    ds = cfg.get("deep_supervision", True)
    ks, ss = plan_strides(cfg["spacing_zyx"], cfg["patch"], cfg["levels"])
    if name in ("UNet3D", "ResUNet3D"):
        return UNet(1, 3, cfg["base"], ks, ss, residual=name == "ResUNet3D", deep_supervision=ds)
    if name == "SwinUNETR": return Unwrap(build_swin(1, 3, cfg["patch"]))
    if name == "MedNeXtS": return Unwrap(build_mednext(1, 3, ds, backend=cfg.get("mednext_backend"))[0])
    if name == "PanAVRR": return PanAVRR(cfg)
    raise ValueError(f"Unknown model {name}")

# ================================================================ proposed model (manuscript Sections 3.5-3.6)
# Table 5 of the manuscript. transfer / refine: "none" | "fixed" (g = 1) | "gated" (utility head) | "entropy" (g = H)
def _v(anatomy, transfer, refine, preservation):
    return dict(anatomy_decoder=anatomy, transfer=transfer, refine=refine, preservation=preservation)

VARIANTS = {
    "A0": _v(False, "none", "none", False),      # backbone only
    "A1": _v(True, "none", "none", False),       # auxiliary anatomy learning
    "A2": _v(True, "fixed", "none", False),      # unconditional anatomy transfer
    "A3": _v(True, "gated", "none", False),      # reliability-aware transfer
    "A4": _v(True, "none", "gated", False),      # refinement without transfer
    "A5": _v(True, "gated", "fixed", False),     # unconditional refinement
    "A6": _v(True, "entropy", "entropy", False), # uncertainty-only gating
    "A7": _v(True, "gated", "gated", False),     # without preservation loss
    "A8": _v(True, "gated", "gated", True),      # full PanA-VRR Net
}
DEFAULT_PROPOSED = dict(VARIANTS["A8"], p_mass=0.40, p_pancreas=0.30, lr=3e-4, eta=0.5, delta=0.02, tau_c=0.1,
                        kernel_r=1, lambda_M=1.0, lambda_A=0.5, lambda_0=0.5, lambda_1=0.5, lambda_c=0.5,
                        lambda_r=0.5, lambda_p=1.0, stage_fractions=(0.3, 0.2, 0.5), loss="dice_bce")

def binary_entropy(p):
    p = p.float().clamp(1e-6, 1 - 1e-6)          # float16 would round 1 - 1e-6 to 1 and give NaN
    return -(p * p.log() + (1 - p) * (1 - p).log()) / np.log(2.0)

def conv_block(ci, co):
    return nn.Sequential(nn.Conv3d(ci, co, 3, 1, 1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01),
                         nn.Conv3d(co, co, 3, 1, 1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01))

class Decoder(nn.Module):
    """Upsampling decoder with skip concatenation and residual blocks; used for both APAD and IMSD."""
    def __init__(self, chans, kernels, strides):
        super().__init__()
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for i in range(len(chans) - 2, -1, -1):
            self.up.append(nn.ConvTranspose3d(chans[i + 1], chans[i], strides[i + 1], strides[i + 1]))
            self.dec.append(Block(2 * chans[i], chans[i], kernels[i], 1, True, 3))
        self.head = nn.Conv3d(chans[0], 1, 1)
        self.aux_heads = nn.ModuleList([nn.Conv3d(chans[i], 1, 1) for i in (1, 2) if i < len(chans) - 1])
    def forward(self, skips, deep=False):
        y, decs = skips[-1], []
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            y = dec(torch.cat([skips[len(skips) - 2 - j], up(y)], 1)); decs.append(y)
        aux = [h(decs[-2 - i]) for i, h in enumerate(self.aux_heads)] if deep else []
        return y, self.head(y), aux

class PanAVRR(nn.Module):
    """Shared volumetric feature encoder (SVFE), anatomy decoder (APAD), mass decoder (IMSD), RAFT and SVRR.
       Z1 = Z0 + g_A * dZ_A ;  Z2 = Z1 + g_R * dZ_R ;  P_M = sigmoid(Z2).  forward() never sees a reference mask."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = {**DEFAULT_PROPOSED, **cfg.get("variant", {})}
        ks, ss = plan_strides(cfg["spacing_zyx"], cfg["patch"], cfg["levels"])
        chans = [min(cfg["base"] * 2 ** i, 320) for i in range(len(ks))]
        self.channels, self.ds = chans, cfg.get("deep_supervision", True)
        self.encoder = nn.ModuleList([Block(1 if i == 0 else chans[i - 1], c, ks[i], ss[i], True, 3) for i, c in enumerate(chans)])
        c = chans[0]; self.imsd = Decoder(chans, ks, ss)
        if self.cfg["anatomy_decoder"]: self.apad = Decoder(chans, ks, ss)
        if self.cfg["transfer"] != "none":
            self.fuse_g = conv_block(2 * c + 4, c); self.cand_a = nn.Conv3d(c, 1, 1)
        if self.cfg["transfer"] == "gated":
            self.utility_a = nn.Sequential(conv_block(c + 1, max(c // 2, 8)), nn.Conv3d(max(c // 2, 8), 3, 1))
        if self.cfg["refine"] != "none":
            self.fuse_r = conv_block(2 * c + 4, c)
            self.refine_net = Block(c, c, (3, 3, 3), 1, True, 3); self.cand_r = nn.Conv3d(c, 1, 1)
        if self.cfg["refine"] == "gated":
            self.utility_r = nn.Sequential(conv_block(c + 1, max(c // 2, 8)), nn.Conv3d(max(c // 2, 8), 3, 1))
        zero = [getattr(self, n) for n in ("cand_a", "cand_r") if hasattr(self, n)]
        zero += [getattr(self, n)[-1] for n in ("utility_a", "utility_r") if hasattr(self, n)]
        for m in zero: nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.stage = 3                    # 1: decoders only, 2: + candidate corrections, 3: gates active
        self.anatomy_perturb = None       # stress test of Section 3.12 (inference only)

    def _perturb(self, A1, PA):
        k = self.anatomy_perturb
        if k is None: return A1, PA
        if k == "erosion": return A1, -F.max_pool3d(-PA, 5, 1, 2)
        if k == "dilation": return A1, F.max_pool3d(PA, 5, 1, 2)
        if k == "shift": return A1, torch.roll(PA, shifts=(2, 8, 8), dims=(2, 3, 4))
        if k == "noise": return A1, (PA + 0.2 * torch.randn_like(PA)).clamp(0, 1)
        if k == "suppress": return A1 * 0, PA * 0
        raise ValueError(k)

    def _gate(self, mode, head, features, delta, p_before):
        if mode == "fixed": return torch.ones_like(delta), None
        if mode == "entropy": return binary_entropy(p_before).to(delta.dtype), None
        q_logits = head(torch.cat([features.detach(), delta.detach()], 1))   # classes: beneficial, harmful, neutral
        q = q_logits.float().softmax(1)
        return F.relu(q[:, 0:1] - q[:, 1:2]), q_logits

    def forward(self, x):
        cfg = self.cfg; skips = []; h = x
        for enc in self.encoder: h = enc(h); skips.append(h)
        deep = self.training and self.ds
        M1, z0, aux = self.imsd(skips, deep)
        P0 = torch.sigmoid(z0.float())
        out = dict(z0=z0, aux=aux, zA=None, cand_a=None, cand_r=None, qa=None, qr=None)
        A1, PA = torch.zeros_like(M1), torch.zeros_like(P0)
        if cfg["anatomy_decoder"]:
            A1, zA, aux_a = self.apad(skips, deep)
            out.update(zA=zA, aux_a=aux_a); PA = torch.sigmoid(zA.float())
        out["p_organ"] = PA
        A1u, PAu = self._perturb(A1, PA)
        z1, gA = z0, torch.zeros_like(P0)
        if cfg["transfer"] != "none":
            FG = self.fuse_g(torch.cat([A1u, M1, PAu, P0, binary_entropy(PAu), binary_entropy(P0)], 1))
            dA = self.cand_a(FG)
            out["cand_a"] = z0 + dA
            if self.stage == 3:
                gA, out["qa"] = self._gate(cfg["transfer"], getattr(self, "utility_a", None), FG, dA, P0)
                z1 = z0 + gA * dA
        P1 = torch.sigmoid(z1.float())
        z2, gR = z1, torch.zeros_like(P0)
        if cfg["refine"] != "none":
            FR = self.fuse_r(torch.cat([x, A1u, M1, PAu, P1, binary_entropy(P1)], 1))
            FR = self.refine_net(FR)
            dR = self.cand_r(FR)
            out["cand_r"] = z1 + dR
            if self.stage == 3:
                gR, out["qr"] = self._gate(cfg["refine"], getattr(self, "utility_r", None), FR, dR, P1)
                z2 = z1 + gR * dR
        out.update(z1=z1, z2=z2, gA=gA, gR=gR)
        return out

# ================================================================ losses
def soft_dice(prob, target, smooth=1e-5):
    dims = (0,) + tuple(range(2, prob.ndim))          # batch dice
    inter = (prob * target).sum(dims); den = prob.sum(dims) + target.sum(dims)
    return 1 - ((2 * inter + smooth) / (den + smooth))

def seg_loss(logit, target, eta=0.5, kind="dice_bce", pos_weight=2.0):
    """L_seg = eta * L_Dice + (1 - eta) * L_BCE (Eq. 14)."""
    logit = logit.float(); p = torch.sigmoid(logit)
    # Fixed positive-class upweighting for the binary heads, identical in all PanAVRR ablations.
    bce = F.binary_cross_entropy_with_logits(logit, target, pos_weight=logit.new_tensor(pos_weight))
    if kind == "dice_bce": return eta * soft_dice(p, target).mean() + (1 - eta) * bce
    dims = (0,) + tuple(range(2, p.ndim))
    tp = (p * target).sum(dims); fp = (p * (1 - target)).sum(dims); fn = ((1 - p) * target).sum(dims)
    tversky = (tp + 1e-5) / (tp + 0.3 * fp + 0.7 * fn + 1e-5)
    if kind == "focal_tversky": return eta * ((1 - tversky).clamp_min(1e-6) ** 0.75).mean() + (1 - eta) * bce
    raise ValueError(kind)

def multiclass_loss(out, y, ce_weights=(1.0, 1.0, 2.0)):
    outs = out if isinstance(out, list) else [out]
    total, wsum = 0.0, 0.0
    for i, o in enumerate(outs):
        o = o.float(); w = 0.5 ** i
        t = F.interpolate(y[:, None].float(), size=o.shape[2:], mode="nearest")[:, 0].long() if o.shape[2:] != y.shape[1:] else y
        oh = F.one_hot(t, 3).movedim(-1, 1).float()
        total = total + w * 0.5 * (F.cross_entropy(o, t, weight=o.new_tensor(ce_weights)) + (soft_dice(o.softmax(1)[:, 1:], oh[:, 1:]) * o.new_tensor([0.3, 0.7])).sum()); wsum += w
    return total / wsum

def utility_target(p_before, p_cand, y, delta, radius):
    """Eqs. (8)-(9) on detached predictions. Class 0 beneficial, 1 harmful, 2 neutral."""
    with torch.no_grad():
        gain = (p_before - y).abs() - (p_cand - y).abs()
        B = F.avg_pool3d(gain, 2 * radius + 1, 1, radius)
        t = torch.full_like(B, 2, dtype=torch.long)
        t[B > delta] = 0; t[B < -delta] = 1
        return t[:, 0]

def reliability_loss(q_logits, target):
    """Weighted cross-entropy (Eq. 16); class weights from the batch, capped, because neutral voxels dominate."""
    n = torch.bincount(target.flatten(), minlength=3).float()
    w = torch.sqrt(n.sum() / (3 * n.clamp_min(1))).clamp(max=10.0)
    return F.cross_entropy(q_logits.float(), target, weight=w)

def preservation_loss(z_before, z_after, y, tau_c):
    """Eq. (17): penalise deterioration only where the prediction was already correct."""
    with torch.no_grad():
        e_pre = (torch.sigmoid(z_before.float()) - y).abs()
        C_ = (e_pre <= tau_c).float()
    e_post = (torch.sigmoid(z_after.float()) - y).abs()
    return (C_ * F.relu(e_post - e_pre)).sum() / (C_.sum() + 1e-5)

def proposed_loss(out, y, cfg, stage=3):
    mass = (y == 2).float()[:, None]; organ = (y > 0).float()[:, None]
    seg = lambda z, t: seg_loss(z, t, cfg["eta"], cfg["loss"])
    loss = cfg["lambda_0"] * seg(out["z0"], mass)
    for i, a in enumerate(out["aux"]):
        loss = loss + cfg["lambda_0"] * 0.5 ** (i + 1) * seg(a, F.interpolate(mass, size=a.shape[2:], mode="nearest"))
    if out["zA"] is not None:
        loss = loss + cfg["lambda_A"] * seg(out["zA"], organ)
        for i, a in enumerate(out.get("aux_a", [])):
            loss = loss + cfg["lambda_A"] * 0.5 ** (i + 1) * seg(a, F.interpolate(organ, size=a.shape[2:], mode="nearest"))
    cands = [c for c in (out["cand_a"], out["cand_r"]) if c is not None]
    if stage >= 2:
        for c in cands: loss = loss + cfg["lambda_c"] * seg(c, mass)
    if stage == 3:
        loss = loss + cfg["lambda_M"] * seg(out["z2"], mass)
        if out["cand_a"] is not None: loss = loss + cfg["lambda_1"] * seg(out["z1"], mass)
        for q, before, cand, after in ((out["qa"], out["z0"], out["cand_a"], out["z1"]), (out["qr"], out["z1"], out["cand_r"], out["z2"])):
            if cand is None: continue
            if q is not None:
                t = utility_target(torch.sigmoid(before.float()).detach(), torch.sigmoid(cand.float()).detach(), mass,
                                   cfg["delta"], cfg["kernel_r"])
                loss = loss + cfg["lambda_r"] * reliability_loss(q, t)
            if cfg["preservation"]: loss = loss + cfg["lambda_p"] * preservation_loss(before, after, mass, cfg["tau_c"])
    return loss

def stage_of(epoch_index, epochs, fractions):
    if epoch_index < fractions[0] * epochs: return 1
    if epoch_index < (fractions[0] + fractions[1]) * epochs: return 2
    return 3

# ================================================================ sliding window
def _gaussian(size):
    g = np.ones(size, np.float32)
    for ax, n in enumerate(size):
        if n == 1: continue
        x = np.arange(n) - (n - 1) / 2
        w = np.exp(-x ** 2 / (2 * (n / 8) ** 2))
        g *= w.reshape([-1 if i == ax else 1 for i in range(len(size))]).astype(np.float32)
    return np.maximum(g, 1e-4)

def _starts(n, k, overlap):
    if n <= k: return [0]
    step = max(1, int(k * (1 - overlap)))
    s = list(range(0, n - k, step)) + [n - k]
    return sorted(set(s))

@torch.no_grad()
def sliding_window(prob_fn, x, patch, mode="3d", context=5, overlap=0.5, batch=1, amp=True, pad_value=None):
    """x: normalised (z,y,x). prob_fn: (B,C,*spatial)->(B,n_out,*spatial). Returns (n_out,z,y,x) float32."""
    depth = patch[0] if mode == "3d" else 1
    size = (depth,) + tuple(patch[-2:])
    xs = x if x.ndim == 4 else x[None]                 # (channels, z, y, x); several channels only in 3-D mode
    spatial = xs.shape[1:]
    pad = [max(0, k - n) for k, n in zip(size, spatial)]
    left = [p // 2 for p in pad]
    xs = np.pad(xs, [(0, 0)] + [(l, p-l) for l,p in zip(left,pad)], mode="constant",
                constant_values=float(xs[0].min() if pad_value is None else pad_value))
    xp = xs[0]
    half = 0 if mode != "25d" else context // 2
    xz = np.pad(xp, ((half, half), (0, 0), (0, 0)), mode="edge") if half else xp
    W = _gaussian(size)
    acc = None; norm = np.zeros(xp.shape, np.float32)
    coords = list(itertools.product(*[_starts(n, k, overlap if i or mode == "3d" else 0) for i, (n, k) in enumerate(zip(xp.shape, size))]))
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]; tiles = []
        for z, y, w in chunk:
            if mode == "3d": tiles.append(xs[:, z:z + size[0], y:y + size[1], w:w + size[2]])
            else: tiles.append(xz[z:z + 2 * half + 1, y:y + size[1], w:w + size[2]])
        t = torch.from_numpy(np.stack(tiles).astype(np.float32)).to(DEVICE)
        with amp_context(amp): p = prob_fn(t)
        p = p.float().cpu().numpy()
        if mode != "3d": p = p[:, :, None]
        if acc is None: acc = np.zeros((p.shape[1],) + xp.shape, np.float32)
        for b, (z, y, w) in enumerate(chunk):
            sl = (slice(z, z + size[0]), slice(y, y + size[1]), slice(w, w + size[2]))
            acc[(slice(None),) + sl] += p[b] * W; norm[sl] += W
    acc /= np.maximum(norm, 1e-8)
    return acc[(slice(None),) + tuple(slice(l, l+n) for l,n in zip(left, spatial))]

PROPOSED_CHANNELS = ["p_mass", "p_organ", "p_initial", "p_guided", "p_cand_a", "p_cand_r", "gate_a", "gate_r",
                     "qa_pos", "qa_neg", "qr_pos", "qr_neg"]

def probability_fn(model, name):
    def baseline(x):
        p = model(x).float().softmax(1)
        return torch.stack([p[:, 2], 1 - p[:, 0]], 1)
    def proposed(x):
        o = model(x)
        s = lambda z: torch.sigmoid(z.float())
        zero = torch.zeros_like(o["z0"]).float()
        q = lambda l: l.float().softmax(1)[:, :2] if l is not None else torch.cat([zero, zero], 1)
        return torch.cat([s(o["z2"]), o["p_organ"].float(), s(o["z0"]), s(o["z1"]),
                          s(o["cand_a"]) if o["cand_a"] is not None else s(o["z0"]),
                          s(o["cand_r"]) if o["cand_r"] is not None else s(o["z1"]),
                          o["gA"].float(), o["gR"].float(), q(o["qa"]), q(o["qr"])], 1)
    return proposed if name == "PanAVRR" else baseline

def labels_from_probs(p_mass, p_organ, threshold=0.5, multiclass=False):
    if multiclass:
        # baseline channels are P(class 2) and P(class 1 or 2)
        bg = 1.0 - p_organ; pancreas = np.maximum(p_organ - p_mass, 0.0)
        return np.argmax(np.stack((bg, pancreas, p_mass)), axis=0).astype(np.uint8)
    lab = np.zeros(p_mass.shape, np.uint8)
    lab[p_organ >= 0.5] = 1
    lab[p_mass >= threshold] = 2
    return lab

# ================================================================ training
def save_checkpoint(path, model, opt, sched, scaler, state):
    tmp = Path(str(path) + ".tmp")
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                    scaler=scaler.state_dict(), rng=rng, **state), tmp)
    tmp.replace(path)

def load_checkpoint(path, model, opt=None, sched=None, scaler=None):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)   # our own files only
    model.load_state_dict(ck["model"])
    if opt is not None:
        opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        r = ck["rng"]; random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"].cpu())
        if r["cuda"] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all([s.cpu() for s in r["cuda"]])
    return ck

def validate(model, name, store, cases, stats, cfg, report_path=None):
    model.eval(); fn = probability_fn(model, name); dices = []; soft = []; counts = []; organ_dices = []
    mode = MODEL_SPECS[name]["mode"]; rows = []
    for case in cases:
        x = normalize(np.asarray(store.image(case)), stats)
        p = sliding_window(fn, x, cfg["patch"], mode, cfg.get("context", 5), overlap=0.5, batch=1, amp=cfg["amp"], pad_value=float((stats["clip_low"]-stats["mean"])/stats["std"]))
        if not np.isfinite(p).all(): raise FloatingPointError(f"Non-finite inference: {case}")
        if hasattr(store, "expand"):
            p = store.expand(case, p[:2])
        lab = labels_from_probs(p[0], p[1], multiclass=name != "PanAVRR")
        ref_label = np.asarray(store.full_label(case) if hasattr(store,"full_label") else store.label(case)); pred = lab == 2; ref = ref_label == 2
        den = pred.sum() + ref.sum()
        dices.append(2 * (pred & ref).sum() / den if den else 1.0)
        organ, organ_ref = lab > 0, ref_label > 0
        organ_dices.append(2 * (organ & organ_ref).sum() / max(organ.sum() + organ_ref.sum(), 1))
        soft.append(float(2 * p[0][ref].sum(dtype=np.float64) / max(p[0].sum(dtype=np.float64) + ref.sum(), 1)))
        counts.append((int(pred.sum()), int(ref.sum())))
        rows.append(dict(case_id=case, mass_dice=dices[-1], soft_mass_dice=soft[-1], organ_dice=organ_dices[-1],
                         predicted_mass_voxels=counts[-1][0], reference_mass_voxels=counts[-1][1],
                         mass_volume_ratio=counts[-1][0]/max(1, counts[-1][1])))
    if report_path is not None:
        C.save_csv(__import__("pandas").DataFrame(rows), report_path)
    if not dices: raise ValueError("Empty validation set")
    C.log(f"validation n={len(dices)} mass Dice={np.mean(dices):.5f} soft Dice={np.mean(soft):.5f} organ Dice={np.mean(organ_dices):.5f} predicted/reference mass voxels={np.sum(counts,axis=0).tolist()}")
    return float(np.mean(dices))

@torch.no_grad()
def review_patches(model, name, store, train_cases, val_cases, stats, cfg, out_dir, epoch):
    """Oracle-centred patch audit, never a deployment metric; matched held-out development cases."""
    if MODEL_SPECS[name]["mode"] != "3d": return
    import pandas as pd
    model.eval(); fn = probability_fn(model, name); rows = []
    for partition, cases in (("train", sorted(train_cases, key=C.fingerprint)[:5]), ("validation", val_cases)):
        for case in cases:
            image, label = store.image(case), store.label(case)
            mass, _ = store.coords(case)
            if not len(mass): continue
            middle = np.median(mass, axis=0)
            centre = mass[np.argmin(((mass-middle)**2).sum(1))]
            patch = tuple(cfg["patch"])
            start = [int(np.clip(int(c)-k//2, min(0,n-k), max(0,n-k))) for c,k,n in zip(centre,patch,image.shape)]
            x = normalize(_crop(image,start,patch,-1024), stats)
            ref = _crop(label,start,patch,0)
            with amp_context(False): p = fn(torch.from_numpy(x[None,None]).to(DEVICE)).float().cpu().numpy()[0]
            sw = sliding_window(fn,x,patch,batch=1,amp=False)
            pred = labels_from_probs(p[0],p[1],multiclass=name!="PanAVRR")
            d = lambda a,b: float(2*(a&b).sum()/max(1,a.sum()+b.sum()))
            rows.append(dict(case_id=case,partition=partition,epoch=epoch,patch_mass_dice=d(pred==2,ref==2),
                             patch_organ_dice=d(pred>0,ref>0),predicted_mass_voxels=int((pred==2).sum()),
                             reference_mass_voxels=int((ref==2).sum()),single_window_max_error=float(np.max(np.abs(sw-p)))))
    df = pd.DataFrame(rows)
    C.save_csv(df, out_dir / f"patch_audit_epoch_{epoch:03d}.csv")
    full = C.read_csv(out_dir / f"validation_epoch_{epoch:03d}.csv")
    if len(df) and len(full):
        matched = df[df.partition=="validation"].merge(full,on="case_id",validate="one_to_one",suffixes=("_patch","_full"))
        C.save_csv(matched,out_dir / f"matched_audit_epoch_{epoch:03d}.csv")
    summary = dict(epoch=epoch, train_patch_mean=float(df[df.partition=="train"].patch_mass_dice.mean()) if len(df) else None,
                   val_patch_mean=float(df[df.partition=="validation"].patch_mass_dice.mean()) if len(df) else None,
                   full_volume_mean=float(full.mass_dice.mean()) if len(full) else None,
                   full_organ_mean=float(full.organ_dice.mean()) if len(full) else None,
                   full_mass_ratio=float(full.predicted_mass_voxels.sum()/max(1,full.reference_mass_voxels.sum())) if len(full) else None,
                   max_single_window_error=float(df.single_window_max_error.max()) if len(df) else None,
                   locked_test_used=False, note="Oracle-centred patches are diagnostic only; not a clinical inference metric.")
    C.save_json(out_dir / "integrated_diagnostic_summary.json",summary)
    C.log(f"INTEGRATED REVIEW: {summary}")

def train_run(name, cfg, store, train_cases, val_cases, stats, out_dir, fingerprints, deadline=None, review_epoch=None):
    """Trains one (model, seed, fold). Resumable at epoch granularity. Returns COMPLETED or PAUSED."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    keyed = {k: v for k, v in cfg.items() if k not in ("amp", "workers", "resume")}
    sig = C.fingerprint([name, keyed, sorted(train_cases), sorted(val_cases), fingerprints])
    if (out_dir / "DONE.json").is_file():
        if C.load_json(out_dir / "DONE.json")["signature"] != sig:
            raise RuntimeError(f"{out_dir} holds a completed run with a different configuration. It is never overwritten; "
                               "use a new run_id.")
        return "COMPLETED"
    seed_everything(cfg["seed"])
    model = build_model(name, cfg).to(DEVICE)
    mode = MODEL_SPECS[name]["mode"]
    proposed = name == "PanAVRR"
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    steps = cfg["epochs"] * cfg["iters"]; eta_min = 1e-6 / cfg["lr"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: eta_min + 0.5 * (1 - eta_min) * (1 + np.cos(np.pi * min(t, steps) / steps)))
    staged = proposed and (model.cfg["transfer"] != "none" or model.cfg["refine"] != "none")
    fr = model.cfg["stage_fractions"] if proposed else None
    select_from = int((fr[0] + fr[1]) * cfg["epochs"]) if staged else 0      # checkpoints only once gates are trained
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and DEVICE.type == "cuda")
    state = dict(epoch=0, step=0, best=-1.0, best_epoch=0, train_seconds=0.0, peak_mem_gb=0.0, signature=sig,
                 config=cfg, fingerprints=fingerprints)
    logs = []
    if cfg.get("resume", True) and (out_dir / "last.pt").is_file():
        ck = load_checkpoint(out_dir / "last.pt", model, opt, sched, scaler)
        if ck["signature"] != sig: raise RuntimeError(f"Checkpoint in {out_dir} belongs to a different configuration.")
        state.update({k: ck[k] for k in state if k in ck})
        prev = C.read_csv(out_dir / "log.csv")
        logs = prev[prev.epoch <= ck["epoch"]].to_dict("records") if len(prev) else []
        C.log(f"Resumed {out_dir.name} at epoch {state['epoch']}")
    ds = PatchDataset(store, train_cases, stats, cfg["patch"], cfg["iters"] * cfg["batch"] * cfg["accum"], mode,
                      cfg.get("context", 5), cfg["p_mass"], cfg["p_pancreas"], cfg["seed"])
    last_dur = 0.0
    if review_epoch is not None and state["epoch"] >= review_epoch:
        if not (out_dir / "integrated_diagnostic_summary.json").is_file():
            if proposed: model.stage = stage_of(max(0,state["epoch"]-1),cfg["epochs"],fr) if staged else 3
            review_patches(model,name,store,train_cases,val_cases,stats,cfg,out_dir,state["epoch"])
        C.log("Review checkpoint already reached; set REVIEW_APPROVED=True after inspecting metrics.")
        return "PAUSED"
    while state["epoch"] < cfg["epochs"]:
        if state["best_epoch"] > 0 and state["epoch"] > select_from and state["epoch"] - max(state["best_epoch"], select_from) >= cfg["patience"]:
            if not (out_dir / "integrated_diagnostic_summary.json").is_file():
                if proposed: model.stage = 3
                review_patches(model,name,store,train_cases,val_cases,stats,cfg,out_dir,state["epoch"])
            C.log("Early stopping: validation did not improve for configured patience."); break
        if deadline and time.time() + 1.3 * last_dur > deadline:
            C.log("Time limit reached; state is saved."); return "PAUSED"
        t0 = time.time(); model.train(); ds.epoch = state["epoch"]
        dl = DataLoader(ds, batch_size=cfg["batch"], shuffle=False, num_workers=cfg["workers"], pin_memory=True, drop_last=True)
        total, n = 0.0, 0
        stage = stage_of(state["epoch"], cfg["epochs"], fr) if staged else 3
        if proposed: model.stage = stage
        opt.zero_grad(set_to_none=True)
        for it, (x, y, _) in enumerate(dl):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            x, y = augment(x, y)
            with amp_context(cfg["amp"]):
                out = model(x)
            loss = proposed_loss(out, y, model.cfg, stage) if proposed else multiclass_loss(out, y, cfg.get("ce_weights", (1.0, 1.0, 2.0)))
            if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite loss at epoch {state['epoch']}")
            scaler.scale(loss / cfg["accum"]).backward()
            if (it + 1) % cfg["accum"] == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                scaler.step(opt); scaler.update(); sched.step()
                model.zero_grad(set_to_none=True); state["step"] += 1
            total += loss.item(); n += 1
        state["epoch"] += 1
        row = dict(epoch=state["epoch"], stage=stage, train_loss=total / max(n, 1), lr=opt.param_groups[0]["lr"], val_mass_dice=np.nan)
        if state["epoch"] % cfg["val_every"] == 0 or state["epoch"] == cfg["epochs"] or state["epoch"] == review_epoch:
            row["val_mass_dice"] = validate(model, name, store, val_cases, stats, cfg, out_dir / f"validation_epoch_{state['epoch']:03d}.csv")
            if state["epoch"] > select_from and row["val_mass_dice"] > state["best"]:
                state["best"], state["best_epoch"] = row["val_mass_dice"], state["epoch"]
                save_checkpoint(out_dir / "best.pt", model, opt, sched, scaler, state)
        last_dur = time.time() - t0
        state["train_seconds"] += last_dur
        if DEVICE.type == "cuda": state["peak_mem_gb"] = max(state["peak_mem_gb"], torch.cuda.max_memory_allocated() / 1e9)
        row["seconds"] = last_dur; logs.append(row)
        save_checkpoint(out_dir / "last.pt", model, opt, sched, scaler, state)
        C.save_csv(__import__("pandas").DataFrame(logs), out_dir / "log.csv")
        C.save_json(out_dir / "state.json", {k: state[k] for k in ("epoch", "step", "best", "best_epoch", "train_seconds")})
        C.log(f"{name} epoch {row['epoch']}/{cfg['epochs']} loss {row['train_loss']:.4f} val {row['val_mass_dice']:.4f} "
              f"({last_dur:.0f}s, about {np.mean([r['seconds'] for r in logs]) * (cfg['epochs'] - state['epoch']) / 3600:.1f} h left)")
        if state["epoch"] == review_epoch or state["epoch"] == cfg["epochs"]:
            review_patches(model,name,store,train_cases,val_cases,stats,cfg,out_dir,state["epoch"])
        if review_epoch is not None and state["epoch"] >= review_epoch and state["epoch"] < cfg["epochs"]:
            C.log("REVIEW PAUSE: checkpoints saved. Inspect integrated_diagnostic_summary.json before continuing.")
            return "PAUSED"
    if state["best"] <= 0 or not (out_dir / "best.pt").is_file():
        C.save_json(out_dir / "QUALITY_FAILED.json", dict(reason="No positive validation mass Dice", best=state["best"], epoch=state["epoch"], signature=sig, fingerprints=fingerprints))
        return "QUALITY_FAILED"
    load_checkpoint(out_dir / "best.pt", model)
    tmp_best = out_dir / "best.pt.final_tmp"
    torch.save(dict(model=model.state_dict(), signature=sig, config=cfg, epoch=state["best_epoch"], best=state["best"], fingerprints=fingerprints), tmp_best)
    tmp_best.replace(out_dir / "best.pt")   # drop optimiser state atomically
    C.save_json(out_dir / "DONE.json", dict(signature=sig, model=name, config=cfg, best_val_mass_dice=state["best"],
                best_epoch=state["best_epoch"], epochs_run=state["epoch"], train_hours=state["train_seconds"] / 3600,
                peak_train_mem_gb=state["peak_mem_gb"], n_train=len(train_cases), n_val=len(val_cases),
                checkpoint_mb=(out_dir / "best.pt").stat().st_size / 1e6, parameters=sum(p.numel() for p in model.parameters()),
                train_cases=sorted(train_cases), fingerprints=fingerprints))
    (out_dir / "last.pt").unlink(missing_ok=True)
    return "COMPLETED"

def load_trained(run_path):
    done = C.load_json(Path(run_path) / "DONE.json")
    model = build_model(done["model"], done["config"]).to(DEVICE)
    ck = torch.load(Path(run_path) / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    return model, done

# ================================================================ architecture verification
def verify_model(name, cfg, steps=40):
    """Shapes, gradient flow, parameter count, inference without masks, overfit of one synthetic patch."""
    seed_everything(0)
    model = build_model(name, cfg).to(DEVICE)
    mode = MODEL_SPECS[name]["mode"]
    shape = (1, 1) + tuple(cfg["patch"]) if mode == "3d" else (2, 1 if mode == "2d" else cfg.get("context", 5)) + tuple(cfg["patch"][-2:])
    x = torch.randn(shape, device=DEVICE) * 0.1
    y = torch.zeros((shape[0],) + shape[2:], dtype=torch.long, device=DEVICE)
    inner = tuple(slice(n // 4, 3 * n // 4) for n in shape[2:]); y[(slice(None),) + inner] = 1
    core = tuple(slice(3 * n // 8, 5 * n // 8) for n in shape[2:]); y[(slice(None),) + core] = 2
    x = x + (y[:, None] if mode != "25d" else y[:, None].expand(shape)).float() * 0.5
    proposed = name == "PanAVRR"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3); losses = []
    if DEVICE.type == "cuda": torch.cuda.reset_peak_memory_stats()
    model.train(); t0 = time.time()
    for _ in range(steps):
        out = model(x)
        loss = proposed_loss(out, y, model.cfg) if proposed else multiclass_loss(out, y, cfg.get("ce_weights", (1.0, 1.0, 2.0)))
        opt.zero_grad(); loss.backward()
        if len(losses) == 0:
            no_grad = [n for n, p in model.named_parameters() if p.grad is None]
        opt.step(); losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        probs = probability_fn(model, name)(x)
    assert probs.shape[0] == shape[0] and probs.shape[2:] == x.shape[2:], f"Bad output shape {probs.shape}"
    assert torch.isfinite(probs).all()
    assert losses[-1] < losses[0], f"{name}: loss did not decrease on one batch"
    return dict(model=name, parameters=sum(p.numel() for p in model.parameters()), input=list(shape),
                output=list(probs.shape), first_loss=losses[0], last_loss=losses[-1], params_without_grad=len(no_grad),
                seconds_per_step=(time.time() - t0) / steps,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else None)

def shape_trace(model, x_shape):
    """Actual tensor shapes of every top-level block; used to draw the architecture figures."""
    trace, hooks = [], []
    for n, m in model.named_modules():
        if n and n.count(".") <= 2 and (isinstance(m, (Block, nn.Sequential, nn.Conv3d))):
            hooks.append(m.register_forward_hook(lambda mod, i, o, n=n: trace.append(dict(module=n, output=list(o.shape[1:])))))
    model.eval()
    with torch.no_grad(): model(torch.zeros(x_shape, device=DEVICE))
    for h in hooks: h.remove()
    return trace

def profile_model(name, cfg):
    """Parameters, GFLOPs and patch inference time for one input patch (Section 3.14)."""
    from torch.utils.flop_counter import FlopCounterMode
    model = build_model(name, cfg).to(DEVICE).eval()
    mode = MODEL_SPECS[name]["mode"]
    shape = (1, 1) + tuple(cfg["patch"]) if mode == "3d" else (1, 1 if mode == "2d" else cfg.get("context", 5)) + tuple(cfg["patch"][-2:])
    x = torch.zeros(shape, device=DEVICE)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc: model(x)
        t0 = time.time()
        for _ in range(3): model(x)
        if DEVICE.type == "cuda": torch.cuda.synchronize()
    return dict(model=name, parameters_m=sum(p.numel() for p in model.parameters()) / 1e6,
                gflops_patch=fc.get_total_flops() / 1e9, patch=list(shape), patch_inference_ms=(time.time() - t0) / 3 * 1000)


def real_data_diagnostic(name, cfg, store, train_cases, stats, out_dir, steps=150):
    """Train a NEW disposable model on one fixed real lesion patch. No test/validation labels used."""
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    candidates = []
    # Inspect cached coordinate values against the actual processed labels, rather than assuming correct axes.
    for case in sorted(train_cases):
        if len(candidates)>=12: break
        img, lab = store.image(case), store.label(case)
        assert img.shape == lab.shape and img.ndim == 3, f"{case}: image/label shape mismatch"
        assert np.isfinite(img).all(), f"{case}: nonfinite image"
        assert set(np.unique(lab)).issubset({0,1,2}), f"{case}: unexpected labels"
        mass, organ = store.coords(case)
        if not len(mass) or not len(organ): continue  # diagnostic selection only; all training cases remain
        for coords, cls in ((mass,2),(organ,1)):
            assert coords.ndim == 2 and coords.shape[1] == 3 and len(coords), f"{case}: missing foreground coordinates"
            assert np.all(coords >= 0) and np.all(coords < np.array(lab.shape)), f"{case}: coordinates outside grid"
            vals = lab[tuple(coords.T)]
            assert np.all(vals == 2) if cls == 2 else np.all(vals > 0), f"{case}: foreground coordinates do not match labels"
        candidates.append(case)
    assert candidates, "No training cases"
    ds = PatchDataset(store, candidates, stats, cfg["patch"], 12, "3d", p_mass=1.0, p_pancreas=0.0, seed=cfg["seed"])
    patches = []
    for i in range(12):
        x,y,case = ds[i]; n = int((y==2).sum()); assert n > 0, f"{case}: no mass in mass-centred sample"
        assert torch.isfinite(x).all() and float(x.std()) > 1e-6, f"{case}: invalid image patch"
        patches.append((n,x,y,case))
    patches.sort(key=lambda a:a[0]); n,x,y,case=patches[len(patches)//2]
    z = int((y==2).sum((1,2)).argmax()); fig,ax=plt.subplots(1,2,figsize=(8,4))
    ax[0].imshow(x[0,z],cmap="gray"); ax[1].imshow(x[0,z],cmap="gray")
    for cls,color in ((1,"cyan"),(2,"red")):
        if (y[z]==cls).any(): ax[1].contour((y[z]==cls).numpy(),levels=[0.5],colors=[color],linewidths=0.7)
    for a in ax: a.axis("off")
    fig.suptitle(f"Training-only fixed patch: {case}"); fig.savefig(out_dir/"training_patch.png",dpi=150); plt.close(fig)
    model=build_model(name,cfg).to(DEVICE); x=x[None].to(DEVICE); y=y[None].to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=1e-5)
    scaler=torch.amp.GradScaler("cuda",enabled=cfg["amp"] and DEVICE.type=="cuda")
    is_prop=name=="PanAVRR"; history=[]
    def measure():
        model.eval()
        with torch.no_grad(),amp_context(cfg["amp"]): prob=probability_fn(model,name)(x).float().cpu().numpy()[0]
        pred=labels_from_probs(prob[0],prob[1],multiclass=not is_prop)==2; ref=y[0].cpu().numpy()==2
        dice=float(2*(pred&ref).sum()/max(pred.sum()+ref.sum(),1))
        return dice, int(pred.sum()), prob
    for i in range(steps):
        model.train(); opt.zero_grad(set_to_none=True)
        with amp_context(cfg["amp"]): o=model(x)
        loss=proposed_loss(o,y,model.cfg,3) if is_prop else multiclass_loss(o,y,cfg.get("ce_weights", (1.0, 1.0, 2.0)))
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite real-patch loss")
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),12.0); scaler.step(opt); scaler.update()
        if (i+1)%25==0 or i+1==steps:
            dice,pred,_=measure(); history.append(dict(step=i+1,loss=float(loss.detach()),mass_dice=dice,pred_mass_voxels=pred))
            C.log(f"REAL PATCH {name} {i+1}/{steps} loss={float(loss):.4f} mass Dice={dice:.4f} pred/ref={pred}/{n}")
            if dice>=0.70: break
    dice,pred,direct=measure()
    window=sliding_window(probability_fn(model,name),x[0,0].cpu().numpy(),cfg["patch"],batch=1,amp=cfg["amp"])
    diff=float(np.max(np.abs(window-direct)))
    passed=bool(dice>=0.50 and pred>0 and diff<0.03)
    result=dict(passed=passed,case=case,patch_mass_voxels=n,patch_counts=[a[0] for a in patches],fixed_patch_dice=dice,sliding_window_max_error=diff,history=history)
    C.save_json(out_dir/"diagnostic.json",result)
    del model,opt,x,y
    if DEVICE.type=="cuda": torch.cuda.empty_cache()
    if not passed: raise RuntimeError(f"REAL DATA SANITY FAILED for {name}: {result}. Inspect diagnostic.json and training_patch.png before training.")
    return result

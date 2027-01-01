import os, sys, json
from pathlib import Path
import numpy as np, torch
from scipy import ndimage
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE/"core"))
import panvrr_core as C, panvrr_torch as T, panvrr_roi as R

torch.set_num_threads(int(os.getenv("THREADS", "1")))
FOLDS = os.getenv("FOLDS", "0,1,2,3,4").split(",")
MIN_PANCREAS_ML = float(os.getenv("MIN_PANCREAS_ML", "15"))
META = json.loads((HERE/"weights/meta.json").read_text())
MODELS = []
for f in FOLDS:
    s = torch.load(HERE/f"weights/seg{f}.pt", map_location="cpu", weights_only=True)
    l = torch.load(HERE/f"weights/loc{f}.pt", map_location="cpu", weights_only=True)
    seg = T.build_model("PanAVRR", s["config"]); seg.load_state_dict(s["model"]); seg.stage = 3
    loc = R.Localizer(l["settings"]["base"]); loc.load_state_dict(l["model"])
    MODELS.append((seg.eval().to(T.DEVICE), loc.eval().to(T.DEVICE), s["config"], l["settings"], META[f]))

def check_input(path):
    import nibabel as nib
    img = nib.load(str(path))
    if len(img.shape) != 3 or min(img.shape) < 16: raise ValueError("Upload a 3D CT volume with at least 16 slices.")
    if np.prod(img.shape) > float(os.getenv("MAX_VOXELS", "120e6")): raise ValueError("This volume is too large for the server.")
    sample = np.asarray(img.dataobj[..., img.shape[2]//2], dtype=np.float32)
    if not (sample.min() < -500 and sample.max() > 100):
        raise ValueError("This does not look like a CT in Hounsfield units. MRI and normalised images are not supported.")

@torch.inference_mode()
def analyse(path, progress=lambda text: None):
    check_input(path)
    progress("Preparing the scan")
    spacing = MODELS[0][3]["spacing_zyx"]
    raw, _, geo = C.preprocess_image(path, spacing)
    raw = raw.astype(np.float32)
    acc = np.zeros((2,) + raw.shape, np.float32)
    for i, (seg, loc, cfg, ls, m) in enumerate(MODELS):
        progress(f"Running model {i+1} of {len(MODELS)}")
        box, fallback, _ = R.predict_box(loc, raw, spacing, R.inference_settings(ls))
        if fallback: continue   # localiser found no pancreas region
        sl = R.as_slices(box, raw.shape); st = m["stats"]
        def fn(t):
            o = seg(t); return torch.cat([o["z2"].float(), o["zA"].float()], 1)
        z = T.sliding_window(fn, T.normalize(raw[sl], st), cfg["patch"], overlap=.5, batch=1, amp=False,
                             pad_value=(st["clip_low"]-st["mean"])/st["std"])
        acc[(slice(None),)+sl] += 1/(1+np.exp(-np.clip(z, -40, 40)))
    acc /= len(MODELS)
    thr = float(np.mean([m[4]["threshold"] for m in MODELS]))
    lab = T.labels_from_probs(acc[0], acc[1], threshold=thr)
    ml = float(np.prod(spacing))/1000
    organ_ml = float((lab > 0).sum())*ml
    status = "no_pancreas"
    if organ_ml >= MIN_PANCREAS_ML:
        status = "mass" if (lab == 2).any() else "no_mass"
    else:
        lab[:] = 0
    mass_ml = float((lab == 2).sum())*ml
    count = int(ndimage.label(lab == 2, np.ones((3,3,3)))[1])
    best = {}
    for k, name in enumerate(["axial", "coronal", "sagittal"]):
        other = tuple(a for a in range(3) if a != k)
        area = (lab == (2 if status == "mass" else 1)).sum(other)
        best[name] = int(area.argmax()) if area.any() else raw.shape[k]//2
    result = dict(status=status, pancreas_ml=round((lab > 0).sum()*ml, 1), mass_ml=round(mass_ml, 2),
                  mass_regions=count, models_used=len(MODELS), shape=list(raw.shape), best=best)
    return result, raw.astype(np.int16), lab, geo, spacing

def render_slice(raw, lab, spacing, axis, index, outlines=True):
    from PIL import Image
    k = ["axial", "coronal", "sagittal"].index(axis)
    index = min(max(index, 0), raw.shape[k]-1)
    im = np.take(raw, index, k)[::-1, ::-1]; lb = np.take(lab, index, k)[::-1, ::-1]
    gray = (np.clip((im.astype(np.float32)+150)/400, 0, 1)*255).astype(np.uint8)
    h, w = [s for i, s in enumerate(spacing) if i != k]
    unit = min(spacing)
    size = (round(im.shape[1]*w/unit), round(im.shape[0]*h/unit))
    rgb = np.array(Image.fromarray(gray).resize(size, Image.BILINEAR).convert("RGB"))
    if outlines:
        big = np.array(Image.fromarray(lb).resize(size, Image.NEAREST))
        for mask, colour in ((big > 0, (25, 210, 120)), (big == 2, (240, 60, 70))):
            rgb[mask & ~ndimage.binary_erosion(mask, iterations=2)] = colour
    return Image.fromarray(rgb)

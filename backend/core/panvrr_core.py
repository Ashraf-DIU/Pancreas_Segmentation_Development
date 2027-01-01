"""panvrr_core: configuration, data, geometry, metrics, statistics (no torch)."""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, tarfile, platform, subprocess, zipfile
import importlib, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage, stats

LIB_VERSION = "5.2.0-fold-roi-50e-transfer"
ARTIFACT_NAMESPACE = "panvrr_v52_transfer"
SEG_NAMES = {0: "background", 1: "pancreatic parenchyma", 2: "pancreatic mass"}
TIMELINE_START = time.time()

# ------------------------------------------------------------------ profiles
PROFILES = {
    "DEBUG": dict(nnunet_epochs=1, epochs=2, iters=4, batch=1, base=8, levels=4, patch3d=(16, 64, 64), patch_swin=(32, 64, 64),
                  patch2d=(64, 64), batch2d=2, val_every=1, val_cases=2, max_train_cases=4, patience=10,
                  workers=0, gate_epochs=1, trials=1),
    "PILOT": dict(nnunet_epochs=50, epochs=50, iters=50, batch=2, base=32, levels=4, patch3d=(96, 96, 96), patch_swin=(96, 96, 96),
                  patch2d=(256, 256), batch2d=12, val_every=2, val_cases=10, max_train_cases=None, patience=10,
                  workers=2, gate_epochs=5, trials=3),
    "DEVELOPMENT": dict(nnunet_epochs=50, epochs=50, iters=50, batch=2, base=32, levels=4, patch3d=(96, 96, 96),
                        patch_swin=(96, 96, 96), patch2d=(256, 256), batch2d=12, val_every=2, val_cases=10,
                        max_train_cases=None, patience=10, workers=2, gate_epochs=15, trials=4),
    "FULL_RESEARCH": dict(nnunet_epochs=50, epochs=50, iters=50, batch=2, base=32, levels=4, patch3d=(96, 96, 96),
                          patch_swin=(96, 96, 96), patch2d=(256, 256), batch2d=12, val_every=2, val_cases=10,
                          max_train_cases=None, patience=10, workers=2, gate_epochs=15, trials=4),
}

def apply_overrides(profile, overrides):
    unknown = set(overrides) - set(PROFILES[profile])
    if unknown: raise KeyError(f"Unknown profile settings: {sorted(unknown)}")
    PROFILES[profile].update(overrides)

# ------------------------------------------------------------------ small utilities
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, Path): return str(o)
    return o

def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=2)); tmp.replace(path)

def load_json(path):
    return json.loads(Path(path).read_text())

def save_csv(df, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def read_csv(path):
    try: return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError): return pd.DataFrame()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(jsonable(obj), sort_keys=True).encode()).hexdigest()[:16]

def free_gb(path="."):
    p = Path(path); p.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(p).free / 1e9

def require_disk(path, gb, what):
    f = free_gb(path)
    if f < gb: raise RuntimeError(f"{what} needs about {gb:.1f} GB at {path}; only {f:.1f} GB free.")

def ensure_packages(spec, allow_install=True):
    """spec: {import_name: pip_name}. Installs missing packages when internet is available."""
    missing = []
    for mod, pipname in spec.items():
        try: importlib.import_module(mod)
        except ImportError: missing.append(pipname)
    if missing and allow_install:
        log(f"Installing missing packages: {missing}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)
        importlib.invalidate_caches()
    still = [p for m, p in spec.items() if importlib.util.find_spec(m) is None]
    if still:
        raise ImportError(f"Missing packages {still}. Enable Internet in the Kaggle settings, or attach their wheels "
                          "as a dataset and run: pip install --no-index --find-links <folder> <package>")

def ensure_model_packages(models):
    """Install what the requested architectures need. MedNeXt is installed without dependencies (its repository pins
    an old nnU-Net stack); if that fails, the clearly labelled MONAI port is used."""
    models = set(models)
    need = {}
    if models & {"SwinUNETR", "MedNeXtS"}: need.update(monai="monai", einops="einops")
    if "nnUNetv2" in models: need["nnunetv2"] = "nnunetv2"
    ensure_packages(need)
    if "MedNeXtS" in models and importlib.util.find_spec("nnunet_mednext") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                        "git+https://github.com/MIC-DKFZ/MedNeXt.git"], check=False)
        importlib.invalidate_caches()
        if importlib.util.find_spec("nnunet_mednext") is None:
            log("Official MedNeXt unavailable: the MONAI port will be used and labelled as such.")

def environment_report(out_root):
    info = dict(python=platform.python_version(), cpu_count=os.cpu_count(), free_disk_gb=round(free_gb(out_root), 1))
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        info["ram_gb"] = None
    for m in ("numpy", "scipy", "pandas", "nibabel", "torch", "monai", "nnunetv2"):
        try: info[m] = getattr(importlib.import_module(m), "__version__", "installed")
        except ImportError: info[m] = None
    if info.get("torch"):
        import torch
        info["gpus"] = [dict(name=torch.cuda.get_device_properties(i).name,
                             mem_gb=round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1))
                        for i in range(torch.cuda.device_count())]
    return info

class Paths:
    """Writable layout: <output_root>/panvrr/{nb01..nb05, runs, predictions}."""
    def __init__(self, output_root="/kaggle/working", input_root="/kaggle/input"):
        self.output_root = Path(output_root); self.input_root = Path(input_root)
        self.root = self.output_root / ARTIFACT_NAMESPACE; self.root.mkdir(parents=True, exist_ok=True)
        self.tmp = Path("/kaggle/temp") if Path("/kaggle").is_dir() else self.output_root / "_tmp"
        self.tmp.mkdir(parents=True, exist_ok=True)
    def nb(self, i):
        d = self.root / f"nb0{i}"; d.mkdir(parents=True, exist_ok=True); return d

def walk_dirs(root, max_depth=6):
    root = Path(root)
    if not root.is_dir(): return
    base = len(root.parts)
    for cur, dirs, files in os.walk(root):
        if len(Path(cur).parts) - base >= max_depth: dirs[:] = []
        yield Path(cur), dirs, files

def find_artifact_root(paths, artifact_root="auto"):
    """Locate the panvrr/ folder that holds Notebook 01 outputs (working dir first, then attached inputs)."""
    cands = [Path(artifact_root)] if artifact_root != "auto" else [paths.root]
    if artifact_root == "auto":
        cands += [d.parent for d, _, files in walk_dirs(paths.input_root) if d.name == "nb01" and "split_manifest.csv" in files]
        cands += [paths.output_root / "panvrr"]
    valid = [c for c in cands if (c / "nb01" / "split_manifest.csv").is_file()]
    if valid:
        fingerprints = {sha256_file(c / "nb01" / "split_manifest.csv") for c in valid}
        if len(fingerprints) > 1: raise RuntimeError("Multiple NB01 splits attached. Set ARTIFACT_ROOT to the intended panvrr folder.")
        return valid[0]
    raise FileNotFoundError("Notebook 01 artifacts not found. Attach its saved output as an input, "
                            "or set ARTIFACT_ROOT to the folder that contains nb01/.")

def checkpoint_available(p):
    p = Path(p)
    return p.is_file() or (p.is_dir() and (p / "data.pkl").is_file() and (p / "data").is_dir())

def copy_checkpoint(src, dst):
    """Restore a regular torch ZIP or a Kaggle-extracted archive (trusted inputs only)."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".restore_tmp")
    try:
        if src.is_file():
            shutil.copy2(src, tmp)
        elif checkpoint_available(src):
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
                for p in sorted(src.rglob("*")):
                    if p.is_file(): z.write(p, "checkpoint/" + p.relative_to(src).as_posix())
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None: raise IOError("Checkpoint archive CRC failure")
            log(f"Repacked expanded checkpoint {src}")
        else:
            raise FileNotFoundError(f"Not a checkpoint: {src}")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)

def restore_previous(paths, runs=True, bundles="auto"):
    """Copy runs, predictions and tables of earlier sessions from attached inputs into the writable folder.
    A run folder is replaced only by one that has progressed further. Processed images stay read-only."""
    def progress(d):
        st = d / "state.json"
        e = load_json(st).get("epoch", 0) if st.is_file() else 0
        return (int((d / "DONE.json").is_file()), int(checkpoint_available(d / "best.pt")), e)
    def bring(src_file, dst_file, frozen):
        """Finished checkpoints are never rewritten, so a link saves tens of GB of /kaggle/working."""
        src_file, dst_file = Path(src_file), Path(dst_file)
        if not src_file.exists(): return
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if src_file.suffix in (".pt", ".pth") and checkpoint_available(src_file):
            size = src_file.stat().st_size if src_file.is_file() else sum(f.stat().st_size for f in src_file.rglob("*") if f.is_file())
            require_disk(dst_file.parent, size / 1e9 + 0.3, "Restoring checkpoint")
            if dst_file.is_dir() and not dst_file.is_symlink(): shutil.rmtree(dst_file)
            copy_checkpoint(src_file, dst_file)
            return
        if not src_file.is_file(): return
        require_disk(dst_file.parent, src_file.stat().st_size / 1e9 + 0.3, "Restoring prior results")
        tmp = dst_file.with_name(dst_file.name + ".restore_tmp")
        shutil.copy2(src_file, tmp); tmp.replace(dst_file)
    sources = [d for d, _, _ in walk_dirs(paths.input_root) if d.name == ARTIFACT_NAMESPACE and d != paths.root]
    sources = sorted(set(sources + transfer_sources(paths, bundles)))
    assert_shared_locators([paths.root, *sources])
    identities = [load_json(d / "pipeline_identity.json") for d in sources if (d / "pipeline_identity.json").is_file()]
    if (paths.root / "pipeline_identity.json").is_file(): identities.append(load_json(paths.root / "pipeline_identity.json"))
    if identities and any(i != identities[0] for i in identities): raise RuntimeError("Attached experiment outputs belong to different protocols")
    if identities: save_json(paths.root / "pipeline_identity.json", identities[0])
    for src in sources:
        for cfg in (src.glob("runs/*/*/seed*/fold*") if runs else []):
            dst = paths.root / cfg.relative_to(src)
            if not dst.exists() or progress(cfg) > progress(dst):
                done = (cfg / "DONE.json").is_file()
                for f in cfg.iterdir(): bring(f, dst / f.name, done and f.suffix == ".pt")
        for sub in ("predictions", "diagnostics", *(["nnunet_results"] if runs else []), "nb01b", "nb02", "nb03", "nb04"):
            if (src / sub).is_dir():
                for cur, dirs, names in os.walk(src / sub):
                    cur = Path(cur)
                    for d in list(dirs):
                        f = cur / d
                        if f.suffix in (".pt", ".pth") and checkpoint_available(f):
                            out = paths.root / f.relative_to(src)
                            if not out.is_file() or f.stat().st_mtime > out.stat().st_mtime + 1:
                                bring(f, out, f.name == "checkpoint_final.pth")
                            dirs.remove(d)
                    for name in names:
                        f = cur / name; out = paths.root / f.relative_to(src)
                        if f.is_file() and (not out.exists() or f.stat().st_mtime > out.stat().st_mtime + 1):
                            bring(f, out, f.name == "checkpoint_final.pth")
    regs = [read_csv(d / "run_registry.csv") for d in [*sources, paths.root]]
    regs = [r for r in regs if len(r)]
    if sources and regs:
        r = pd.concat(regs).sort_values("updated").drop_duplicates(["profile", "run_id", "seed", "fold"], keep="last")
        save_csv(r, paths.root / "run_registry.csv")
    if sources: log(f"Restored earlier artifacts from {len(sources)} attached input(s).")

# ------------------------------------------------------------------ run registry
STATUSES = ("PLANNED", "RUNNING", "PAUSED", "COMPLETED", "FAILED", "SKIPPED", "NOT_RUN")

def registry_update(paths, profile, run_id, seed, fold, status, **extra):
    f = paths.root / "run_registry.csv"
    df = read_csv(f)
    key = dict(profile=profile, run_id=run_id, seed=int(seed), fold=int(fold))
    old = {}
    if len(df):
        m = np.ones(len(df), bool)
        for k, v in key.items(): m &= (df[k] == v).to_numpy()
        if m.any(): old = df[m].iloc[0].to_dict()
        df = df[~m]
    row = {**old, **key, "status": status, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    save_csv(pd.concat([df, pd.DataFrame([row])], ignore_index=True), f)

def run_dir(paths, profile, run_id, seed, fold):
    return paths.root / "runs" / profile / run_id / f"seed{seed}" / f"fold{fold}"

# ------------------------------------------------------------------ dataset discovery and NIfTI geometry
def _is_task07(d):
    return (d / "dataset.json").is_file() and (d / "imagesTr").is_dir() and (d / "labelsTr").is_dir()

def discover_task07(paths, data_root="auto"):
    """Find Task07_Pancreas (folder or tar). No other dataset is ever substituted."""
    roots = [Path(data_root)] if data_root != "auto" else [paths.input_root, paths.tmp]
    for r in roots:
        if _is_task07(r): return _check_json(r)
        for d, _, _ in walk_dirs(r):
            if _is_task07(d): return _check_json(d)
    for r in roots:
        tars = [r] if r.is_file() else [d / f for d, _, fs in walk_dirs(r) for f in fs
                                        if f.startswith("Task07_Pancreas") and f.endswith((".tar", ".tar.gz"))]
        for t in tars:
            require_disk(paths.tmp, 14, "Extracting Task07_Pancreas.tar")
            log(f"Extracting {t} (labelled data only) ...")
            with tarfile.open(t) as tf:
                members = [m for m in tf.getmembers() if not Path(m.name).name.startswith("._")
                           and ".." not in Path(m.name).parts and not m.name.startswith("/")
                           and (m.isfile() or m.isdir()) and "imagesTs" not in m.name]
                tf.extractall(paths.tmp, members=members)
            return discover_task07(paths, str(paths.tmp))
    raise FileNotFoundError("Task07_Pancreas was not found. Attach it as a Kaggle input or set DATA_ROOT.")

def _check_json(d):
    meta = load_json(d / "dataset.json")
    labels = {int(k): str(v).lower() for k, v in meta.get("labels", {}).items()}
    if sorted(labels) != [0, 1, 2] or "pancreas" not in labels[1]:
        raise ValueError(f"{d}/dataset.json labels are {labels}; expected Task07 labels 0, 1 (pancreas), 2 (mass).")
    return d

def nifti_files(folder):
    """{case_id: path}. Accepts .nii and .nii.gz, including the nested folders Kaggle creates when it unpacks archives."""
    folder, out = Path(folder), {}
    if not folder.is_dir(): return out
    for f in sorted(folder.rglob("*")):
        if not f.is_file() or not f.name.endswith((".nii", ".nii.gz")): continue
        if any(part.startswith(".") for part in f.relative_to(folder).parts): continue
        case = f.name[:-7] if f.name.endswith(".nii.gz") else f.name[:-4]
        if case in out: raise ValueError(f"Two files for case {case}: {out[case]} and {f}")
        out[case] = f
    return out

def list_cases(data_root):
    d = Path(data_root)
    return nifti_files(d / "imagesTr"), nifti_files(d / "labelsTr"), nifti_files(d / "imagesTs")

def load_nifti(path):
    import nibabel as nib
    img = nib.load(str(path))
    return img, np.asarray(img.affine, float)

def save_nifti(array, affine, path):
    import nibabel as nib
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), str(path))

def orientation_from_affine(affine):
    """perm[i] = voxel axis that becomes world axis i; flips[i] = True if that axis runs negatively."""
    R = np.asarray(affine, float)[:3, :3]
    cos = np.abs(R / (np.linalg.norm(R, axis=0, keepdims=True) + 1e-12))
    perm = [-1, -1, -1]; used_w, used_v = set(), set()
    for idx in np.argsort(-cos, axis=None):
        w, v = divmod(int(idx), 3)
        if w not in used_w and v not in used_v:
            perm[w] = v; used_w.add(w); used_v.add(v)
    flips = [bool(R[i, perm[i]] < 0) for i in range(3)]
    return perm, flips

def to_canonical(arr, perm, flips):
    a = np.transpose(arr, perm)
    for ax in range(3):
        if flips[ax]: a = np.flip(a, ax)
    return np.ascontiguousarray(a)

def from_canonical(a, perm, flips):
    for ax in range(3):
        if flips[ax]: a = np.flip(a, ax)
    return np.ascontiguousarray(np.transpose(a, np.argsort(perm)))

def voxel_spacing(affine):
    return np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)

def resize_to(arr, shape, order):
    shape = tuple(int(s) for s in shape)
    if arr.shape == shape: return arr
    out = ndimage.zoom(arr, [o / i for o, i in zip(shape, arr.shape)], order=order, mode="nearest", grid_mode=True)
    assert out.shape == shape, (out.shape, shape)
    return out

def preprocess_image(image_path, target_spacing_zyx, label_path=None):
    """Canonical orientation -> resample -> label-free body crop. Arrays are returned as (z, y, x)."""
    img, aff = load_nifti(image_path)
    perm, flips = orientation_from_affine(aff)
    spacing = voxel_spacing(aff)[perm][::-1]
    x = to_canonical(np.asarray(img.dataobj, dtype=np.float32), perm, flips).transpose(2, 1, 0)
    new_shape = [max(1, int(round(n * s / t))) for n, s, t in zip(x.shape, spacing, target_spacing_zyx)]
    xr = resize_to(x, new_shape, 1)
    yr = None
    if label_path is not None:
        lab, laff = load_nifti(label_path)
        if np.asarray(lab.shape).tolist() != np.asarray(img.shape).tolist() or not np.allclose(aff, laff, atol=1e-2):
            raise ValueError(f"Image/label geometry mismatch: {image_path}")
        y = to_canonical(np.asarray(lab.dataobj).astype(np.uint8), perm, flips).transpose(2, 1, 0)
        yr = resize_to(y, new_shape, 0)
    body = xr > -500
    if body.any():
        nz = np.nonzero(body)
        lo = [max(0, int(a.min()) - 2) for a in nz]; hi = [min(n, int(a.max()) + 3) for a, n in zip(nz, xr.shape)]
    else:
        lo, hi = [0, 0, 0], list(xr.shape)
    if yr is not None and yr.any():
        nz = np.nonzero(yr)
        outside = any(a.min() < l or a.max() >= h for a, l, h in zip(nz, lo, hi))
    else:
        outside = False
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    meta = dict(orig_shape=list(img.shape), affine=aff.tolist(), perm=perm, flips=flips,
                canonical_shape_zyx=list(x.shape), spacing_zyx=spacing.tolist(),
                target_spacing_zyx=list(map(float, target_spacing_zyx)), resampled_shape_zyx=list(xr.shape),
                bbox_lo=lo, bbox_hi=hi, label_outside_body_crop=bool(outside))
    out_img = np.clip(np.rint(xr[sl]), -32768, 32767).astype(np.int16)
    return out_img, (None if yr is None else yr[sl].astype(np.uint8)), meta

def restore_to_original(vol_zyx, meta, order=1):
    """Map a volume from the preprocessed grid back to the original voxel grid and orientation."""
    full = np.zeros(meta["resampled_shape_zyx"], dtype=np.float32)
    full[tuple(slice(l, h) for l, h in zip(meta["bbox_lo"], meta["bbox_hi"]))] = vol_zyx
    can = resize_to(full, meta["canonical_shape_zyx"], order)
    return from_canonical(can.transpose(2, 1, 0), meta["perm"], meta["flips"])

# ------------------------------------------------------------------ splits and guard
def stratified_split(df, n_test, seed, strata_col, group_col):
    """Group-aware stratified test selection with exactly n_test cases when group sizes permit."""
    rng = np.random.default_rng(seed)
    groups = df.groupby(group_col).agg(stratum=(strata_col, "first"), n=(strata_col, "size")).reset_index()
    groups["r"] = rng.random(len(groups))
    groups = groups.sort_values(["stratum", "r"]).reset_index(drop=True)
    # systematic sampling over the stratum-ordered list gives proportional allocation
    frac = n_test / len(df)
    cum = groups["n"].cumsum().to_numpy()
    offset = rng.random()
    picked, total = [], 0
    for i, row in groups.iterrows():
        if np.floor(cum[i] * frac + offset) > np.floor((cum[i] - row.n) * frac + offset) and total + row.n <= n_test:
            picked.append(row[group_col]); total += row.n
    for _, row in groups.sample(frac=1, random_state=seed).iterrows():
        if total >= n_test: break
        if row[group_col] not in picked and total + row.n <= n_test:
            picked.append(row[group_col]); total += row.n
    return set(picked)

def stratified_folds(df, n_folds, seed, strata_col, group_col):
    rng = np.random.default_rng(seed)
    groups = df.groupby(group_col).agg(stratum=(strata_col, "first"), n=(strata_col, "size")).reset_index()
    groups["r"] = rng.random(len(groups))
    sizes = np.zeros(n_folds); per = {}
    out = {}
    for _, row in groups.sort_values(["stratum", "r"]).iterrows():
        counts = per.setdefault(row.stratum, np.zeros(n_folds))
        k = int(np.lexsort((rng.random(n_folds), sizes, counts))[0])
        counts[k] += row.n; sizes[k] += row.n; out[row[group_col]] = k
    return df[group_col].map(out)

def check_split(manifest):
    assert manifest.case_id.is_unique, "Duplicate case identifiers"
    assert (manifest.groupby("group_id").partition.nunique() == 1).all(), "A duplicate group crosses partitions"
    dev = manifest[manifest.partition == "development"]
    assert (dev.groupby("group_id").fold.nunique() == 1).all(), "A duplicate group crosses folds"
    return True

def assert_cases_allowed(manifest, case_ids, unlocked=False):
    test = set(manifest.loc[manifest.partition == "test", "case_id"])
    bad = sorted(test & set(case_ids))
    if bad and not unlocked:
        raise PermissionError(f"Locked test cases requested while TEST_UNLOCK is off: {bad[:5]} ...")

# ------------------------------------------------------------------ segmentation metrics
def _crop_union(a, b, margin=2):
    nz = np.nonzero(a | b)
    if len(nz[0]) == 0: return a, b
    sl = tuple(slice(max(0, x.min() - margin), x.max() + margin + 1) for x in nz)
    return a[sl], b[sl]

def _surface(m):
    return m & ~ndimage.binary_erosion(m, ndimage.generate_binary_structure(3, 1), border_value=0)

def surface_distances(pred, ref, spacing):
    """Symmetric surface-voxel distances in mm (voxel-centre approximation)."""
    pred, ref = _crop_union(np.asarray(pred, bool), np.asarray(ref, bool))
    sp, sr = _surface(pred), _surface(ref)
    dr = ndimage.distance_transform_edt(~sr, sampling=spacing)
    dp = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return dr[sp], dp[sr]

def segmentation_metrics(pred, ref, spacing, nsd_tolerance_mm=2.0):
    """Empty rules: both empty -> overlap 1, surface 0. Exactly one empty -> overlap 0, NSD 0, HD95/ASSD
    undefined (NaN) and reported separately as *_penalized = image diagonal."""
    pred = np.asarray(pred, bool); ref = np.asarray(ref, bool)
    tp = int((pred & ref).sum()); p = int(pred.sum()); r = int(ref.sum())
    ml = float(np.prod(spacing)) / 1000.0
    diag = float(np.linalg.norm(np.asarray(pred.shape) * np.asarray(spacing)))
    out = dict(dice=2 * tp / (p + r) if p + r else 1.0, iou=tp / (p + r - tp) if p + r else 1.0,
               precision=tp / p if p else (1.0 if not r else np.nan), sensitivity=tp / r if r else np.nan,
               ref_volume_ml=r * ml, pred_volume_ml=p * ml, abs_volume_error_ml=abs(p - r) * ml,
               rel_volume_error=(p - r) / r if r else np.nan)
    if p and r:
        a, b = surface_distances(pred, ref, spacing)
        out["hd95"] = float(max(np.percentile(a, 95), np.percentile(b, 95)))
        out["assd"] = float((a.sum() + b.sum()) / (len(a) + len(b)))
        out["nsd"] = float(((a <= nsd_tolerance_mm).sum() + (b <= nsd_tolerance_mm).sum()) / (len(a) + len(b)))
        out["hd95_penalized"], out["assd_penalized"] = out["hd95"], out["assd"]
    else:
        same = (p == 0 and r == 0)
        out["hd95"] = out["assd"] = 0.0 if same else np.nan
        out["nsd"] = 1.0 if same else 0.0
        out["hd95_penalized"] = out["assd_penalized"] = 0.0 if same else diag
    return out

# ------------------------------------------------------------------ lesion level
STRUCT26 = np.ones((3, 3, 3), bool)

def components(mask):
    return ndimage.label(np.asarray(mask, bool), structure=STRUCT26)

def remove_small(mask, spacing, min_mm3):
    if min_mm3 <= 0: return np.asarray(mask, bool)
    lab, n = components(mask)
    if n == 0: return np.asarray(mask, bool)
    sizes = np.bincount(lab.ravel()) * float(np.prod(spacing))
    keep = sizes >= min_mm3; keep[0] = False
    return keep[lab]

def _bbox(c):
    nz = np.nonzero(c); return np.array([a.min() for a in nz]), np.array([a.max() + 1 for a in nz])

def box_iou(a, b):
    inter = np.prod(np.clip(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]), 0, None))
    union = np.prod(a[1] - a[0]) + np.prod(b[1] - b[0]) - inter
    return float(inter / union) if union else 0.0

def lesion_matching(pred, ref, prob=None, iou_threshold=0.1):
    """One-to-one greedy matching of 26-connected components; a match needs voxel IoU >= iou_threshold.
    Returns (records, summary). Records feed FROC; scores are mean component probability when available."""
    lp, np_ = components(pred); lr, nr = components(ref)
    pairs = []
    for j in range(1, nr + 1):
        g = lr == j
        for i in np.unique(lp[g]):
            if i == 0: continue
            c = lp == i
            iou = (c & g).sum() / (c | g).sum()
            if iou >= iou_threshold: pairs.append((float(iou), int(i), j))
    used_p, used_r, match = set(), set(), {}
    for iou, i, j in sorted(pairs, reverse=True):
        if i not in used_p and j not in used_r:
            used_p.add(i); used_r.add(j); match[i] = (j, iou)
    records = []
    for i in range(1, np_ + 1):
        c = lp == i
        j, iou = match.get(i, (0, 0.0))
        records.append(dict(pred_component=i, matched_ref=j, voxel_iou=iou,
                            box_iou=box_iou(_bbox(c), _bbox(lr == j)) if j else 0.0,
                            bbox=[x.tolist() for x in _bbox(c)],
                            score=float(prob[c].mean()) if prob is not None else np.nan))
    tp = len(used_r)
    summary = dict(n_ref_lesions=nr, n_pred_lesions=np_, lesions_detected=tp, fp_lesions=np_ - tp,
                   lesion_sensitivity=tp / nr if nr else np.nan,
                   lesion_precision=tp / np_ if np_ else np.nan,
                   complete_miss=float(nr > 0 and not (np.asarray(pred, bool) & np.asarray(ref, bool)).any()))
    return records, summary

def froc(records_df, n_cases, n_ref):
    """records_df columns: score, matched_ref. Returns FP-per-case vs sensitivity."""
    d = records_df.dropna(subset=["score"]).sort_values("score", ascending=False)
    if not len(d) or not n_ref: return pd.DataFrame(columns=["threshold", "fp_per_case", "sensitivity", "precision"])
    tp = np.cumsum(d.matched_ref.to_numpy() > 0); fp = np.cumsum(d.matched_ref.to_numpy() == 0)
    return pd.DataFrame(dict(threshold=d.score.to_numpy(), fp_per_case=fp / n_cases, sensitivity=tp / n_ref,
                             precision=tp / (tp + fp)))

def calibration(prob, target, bins=10):
    prob = np.asarray(prob, float).ravel(); target = np.asarray(target, float).ravel()
    if not len(prob): return dict(brier=np.nan, ece=np.nan, bins=[])
    idx = np.minimum((prob * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            conf, acc = float(prob[m].mean()), float(target[m].mean())
            rows.append(dict(bin=b, confidence=conf, observed=acc, n=int(m.sum())))
            ece += m.mean() * abs(conf - acc)
    return dict(brier=float(np.mean((prob - target) ** 2)), ece=float(ece), bins=rows)

def size_group(volume_ml, thresholds):
    if not volume_ml > 0: return "none"
    return "small" if volume_ml <= thresholds["small_max_ml"] else "medium" if volume_ml <= thresholds["medium_max_ml"] else "large"

# ------------------------------------------------------------------ evaluation of a saved prediction
def apply_threshold(pred_label, mass_prob, threshold):
    """Re-threshold the mass probability; the organ mask of the stored prediction is kept."""
    if mass_prob is None or threshold is None: return pred_label
    lab = pred_label.copy(); lab[lab == 2] = 1; lab[mass_prob >= threshold - 1e-6] = 2
    return lab

def foreground_box(mask, margin):
    """Slices around the True voxels (whole array if there are none)."""
    out = []
    for ax in range(mask.ndim):
        idx = np.flatnonzero(mask.any(axis=tuple(i for i in range(mask.ndim) if i != ax)))
        if not len(idx): return tuple(slice(0, n) for n in mask.shape)
        m = margin[ax] if np.ndim(margin) else margin
        out.append(slice(max(0, idx[0] - m), min(mask.shape[ax], idx[-1] + 1 + m)))
    return tuple(out)

def evaluate_case(pred_label, ref_label, spacing, min_mm3=0.0, mass_prob=None, threshold=None):
    pred_label = apply_threshold(pred_label, mass_prob, threshold)
    total, diag = ref_label.size, float(np.linalg.norm(np.asarray(ref_label.shape) * np.asarray(spacing)))
    box = foreground_box((pred_label > 0) | (ref_label > 0), 15)      # all metrics are unchanged by this crop
    offset = np.array([s.start for s in box])
    pred_label, ref_label = pred_label[box], ref_label[box]
    if mass_prob is not None: mass_prob = mass_prob[box]
    mass = remove_small(pred_label == 2, spacing, min_mm3)
    organ = (pred_label == 1) | (pred_label == 2)
    ref_mass, ref_organ = ref_label == 2, ref_label > 0
    row = {f"mass_{k}": v for k, v in segmentation_metrics(mass, ref_mass, spacing).items()}
    pm = segmentation_metrics(organ, ref_organ, spacing)
    row.update({f"pancreas_{k}": v for k, v in pm.items() if k in ("dice", "iou", "hd95", "assd", "nsd", "precision", "sensitivity")})
    row["parenchyma_dice"] = segmentation_metrics(pred_label == 1, ref_label == 1, spacing)["dice"]
    records, summ = lesion_matching(mass, ref_mass, mass_prob)
    row.update(summ)
    negatives = total - int(ref_mass.sum())
    row["mass_specificity"] = float((negatives - int((mass & ~ref_mass).sum())) / max(negatives, 1))
    if bool(mass.any()) != bool(ref_mass.any()): row["mass_hd95_penalized"] = row["mass_assd_penalized"] = diag
    for r in records: r["bbox"] = [(np.asarray(b) + offset).tolist() for b in r["bbox"]]
    row["mass_rave_percent"] = 100 * abs(row["mass_rel_volume_error"]) if np.isfinite(row["mass_rel_volume_error"]) else np.nan
    lp_, _ = components(mass); lr_, _ = components(ref_mass)
    errs = [float(np.linalg.norm((np.array(ndimage.center_of_mass(lp_ == r["pred_component"])) -
                                  np.array(ndimage.center_of_mass(lr_ == r["matched_ref"]))) * np.asarray(spacing)))
            for r in records if r["matched_ref"]]
    row["centroid_error_mm"] = float(np.mean(errs)) if errs else np.nan
    # anatomical error: false-positive components not touching the reference organ dilated by about 10 mm
    lp, n = components(mass)
    outside = 0
    if n and ref_organ.any():
        dist = ndimage.distance_transform_edt(~ref_organ, sampling=spacing)
        fp_ids = [r["pred_component"] for r in records if not r["matched_ref"]]
        outside = int(sum(dist[lp == i].min() > 10.0 for i in fp_ids))
    row["fp_outside_pancreas"] = outside
    row["single_slice_components"] = int(sum(1 for s in ndimage.find_objects(lp) if s is not None and (s[2].stop - s[2].start) == 1))
    return row, records

# ------------------------------------------------------------------ statistics
def bootstrap_ci(values, n_boot=5000, seed=0, stat=np.mean, alpha=0.05):
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    if not len(v): return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = stat(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
    return tuple(float(x) for x in np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)]))

def holm(pvalues):
    p = np.asarray(pvalues, float); out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ok) - rank) * p[i]); out[i] = min(1.0, running)
    return out

def paired_comparison(a, b, higher_is_better=True, n_boot=5000, seed=0, tie_tol=1e-6):
    """a = proposed, b = comparator, aligned by case. Differences are a - b."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b); d = a[ok] - b[ok]
    res = dict(n_pairs=int(ok.sum()), n_dropped_undefined=int((~ok).sum()), mean_a=np.nan, mean_b=np.nan,
               mean_diff=np.nan, ci_low=np.nan, ci_high=np.nan, p_wilcoxon=np.nan, cohen_dz=np.nan,
               rank_biserial=np.nan, wins=0, ties=0, losses=0)
    if not len(d): return res
    gain = d if higher_is_better else -d
    nz = d[np.abs(d) > tie_tol]
    res.update(mean_a=float(a[ok].mean()), mean_b=float(b[ok].mean()), mean_diff=float(d.mean()),
               wins=int((gain > tie_tol).sum()), losses=int((gain < -tie_tol).sum()),
               ties=int((np.abs(d) <= tie_tol).sum()))
    res["ci_low"], res["ci_high"] = bootstrap_ci(d, n_boot, seed)
    if len(d) > 1 and d.std(ddof=1) > 0: res["cohen_dz"] = float(d.mean() / d.std(ddof=1))
    if len(nz):
        res["p_wilcoxon"] = float(stats.wilcoxon(nz).pvalue) if len(nz) > 1 else 1.0
        ranks = stats.rankdata(np.abs(nz))
        res["rank_biserial"] = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    else:
        res["p_wilcoxon"] = 1.0
    return res

def summarize(values, n_boot=5000, seed=0):
    v = np.asarray(values, float); f = v[np.isfinite(v)]
    if not len(f):
        return dict(n=0, n_undefined=int(len(v)), mean=np.nan, sd=np.nan, median=np.nan, q1=np.nan, q3=np.nan, ci_low=np.nan, ci_high=np.nan)
    lo, hi = bootstrap_ci(f, n_boot, seed)
    return dict(n=int(len(f)), n_undefined=int(len(v) - len(f)), mean=float(f.mean()),
                sd=float(f.std(ddof=1)) if len(f) > 1 else 0.0, median=float(np.median(f)),
                q1=float(np.percentile(f, 25)), q3=float(np.percentile(f, 75)), ci_low=lo, ci_high=hi)

SUMMARY_METRICS = ["mass_dice", "mass_iou", "mass_hd95", "mass_assd", "mass_nsd", "mass_sensitivity", "mass_precision", "mass_specificity",
                   "mass_rave_percent", "centroid_error_mm", "mass_rel_volume_error", "mass_abs_volume_error_ml", "mass_hd95_penalized", "pancreas_dice",
                   "parenchyma_dice", "pancreas_hd95", "lesion_sensitivity", "lesion_precision", "fp_lesions", "complete_miss"]

def summary_table(case_df, by=("model",), metrics=SUMMARY_METRICS, n_boot=5000):
    rows = []
    for key, g in case_df.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for m in metrics:
            if m in g: rows.append({**dict(zip(by, key)), "metric": m, **summarize(g[m], n_boot)})
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ built-in metric tests
def run_metric_tests():
    a = np.zeros((10, 10, 10), bool); a[2:6, 2:6, 2:6] = True
    b = np.zeros_like(a); b[3:7, 2:6, 2:6] = True
    m = segmentation_metrics(a, a, (1, 1, 1)); assert m["dice"] == 1 and m["hd95"] == 0 and m["nsd"] == 1
    m = segmentation_metrics(a, b, (2, 1, 1))
    assert abs(m["dice"] - 0.75) < 1e-9 and abs(m["iou"] - 0.6) < 1e-9 and abs(m["hd95"] - 2.0) < 1e-9
    m = segmentation_metrics(np.zeros_like(a), a, (1, 1, 1))
    assert m["dice"] == 0 and np.isnan(m["hd95"]) and m["hd95_penalized"] > 0
    assert segmentation_metrics(a & False, a & False, (1, 1, 1))["dice"] == 1
    _, s = lesion_matching(a, b); assert s["lesions_detected"] == 1 and s["fp_lesions"] == 0
    _, s = lesion_matching(a & False, a); assert s["complete_miss"] == 1
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    aff = np.array([[0, 0, -2.0, 0], [-0.7, 0, 0, 0], [0, 0.8, 0, 0], [0, 0, 0, 1]])
    perm, flips = orientation_from_affine(aff); v = np.arange(24).reshape(2, 3, 4)
    assert np.array_equal(from_canonical(to_canonical(v, perm, flips), perm, flips), v)
    log("Metric, statistics and orientation unit tests passed.")

# ---------------- portable results bundles (trusted project files only) ----------------
TRANSFER_SCHEMA = 'panavrr-transfer-1'
TRANSFER_NAMES = ('PanA_Localizer_Transfer.zip','PanA_Baseline_Transfer.zip')

def _safe_transfer_path(name):
    from pathlib import PurePosixPath
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or chr(92) in name or len(p.parts)<2 or p.parts[0]!=ARTIFACT_NAMESPACE or p.as_posix()!=name:
        raise ValueError(f'Unexpected bundle path: {name}')
    return p

def _transfer_manifest_ok(j):
    if j.get('schema')!=TRANSFER_SCHEMA or j.get('namespace')!=ARTIFACT_NAMESPACE or j.get('library')!=LIB_VERSION:
        raise RuntimeError('Wrong transfer protocol/version. Use only the matching V5.2 bundle.')
    if j.get('kind') not in ('localizer','baseline') or not isinstance(j.get('files'),dict) or not j['files']:
        raise RuntimeError('Invalid transfer manifest')
    for k,v in j['files'].items():
        _safe_transfer_path(k)
        if not isinstance(v.get('size'),int) or v['size']<0 or len(v.get('sha256',''))!=64:
            raise RuntimeError(f'Invalid manifest member {k}')
    return j

def _verify_transfer_tree(parent,j):
    parent=Path(parent)
    for k,v in j['files'].items():
        p=parent.joinpath(*_safe_transfer_path(k).parts)
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=v['size'] or sha256_file(p)!=v['sha256']:
            raise RuntimeError(f'Corrupt/missing bundle member: {k}. Upload the intact outer ZIP, not extracted .pt folders.')
    root=parent/ARTIFACT_NAMESPACE
    if load_json(root/"pipeline_identity.json")!=j["identity"]: raise RuntimeError("Transfer identity mismatch")
    actual={f"{ARTIFACT_NAMESPACE}/{q.relative_to(root).as_posix()}" for q in root.rglob("*") if q.is_file()}
    if actual!=set(j["files"]): raise RuntimeError("Unexpected files inside transfer tree")
    return root

def transfer_sources(paths, selected='auto'):
    """Accept intact ZIP or Kaggle's extraction of the outer ZIP. Never unpack inner torch archives."""
    if selected=='auto':
        zips=sorted(p for name in TRANSFER_NAMES for p in paths.input_root.rglob(name) if p.is_file())
        manifests=sorted(p for p in paths.input_root.rglob('PANA_TRANSFER_MANIFEST.json') if p.is_file())
    else:
        if isinstance(selected,(str,Path)): selected=[selected]
        zips=[]; manifests=[]
        for raw in selected:
            p=Path(raw)
            if p.is_dir():
                m=p/'PANA_TRANSFER_MANIFEST.json'
                if not m.is_file(): raise FileNotFoundError(f'Bundle manifest missing in {p}')
                manifests.append(m)
            elif p.is_file(): zips.append(p)
            else: raise FileNotFoundError(p)
    sources=[]
    for zpath in zips:
        with zipfile.ZipFile(zpath) as z:
            names=z.namelist()
            if len(names)!=len(set(names)) or 'PANA_TRANSFER_MANIFEST.json' not in names:
                raise RuntimeError(f'Invalid/duplicate archive entries: {zpath}')
            j=_transfer_manifest_ok(json.loads(z.read('PANA_TRANSFER_MANIFEST.json')))
            expected=set(j['files'])|{'PANA_TRANSFER_MANIFEST.json'}
            if set(names)!=expected: raise RuntimeError('Unexpected or missing bundle archive members')
            cache=paths.tmp/('transfer_'+fingerprint(j))
            if not (cache/'.verified').is_file():
                require_disk(paths.tmp,sum(v['size'] for v in j['files'].values())/1e9+.3,'Transfer unpack')
                shutil.rmtree(cache,ignore_errors=True); cache.mkdir(parents=True)
                for k,v in j['files'].items():
                    info=z.getinfo(k)
                    if info.file_size!=v['size']: raise RuntimeError(f'Wrong ZIP member size: {k}')
                    out=cache.joinpath(*_safe_transfer_path(k).parts); out.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(info) as f, out.open('wb') as g: shutil.copyfileobj(f,g,1024*1024)
                _verify_transfer_tree(cache,j); (cache/'.verified').write_text('ok')
            else: _verify_transfer_tree(cache,j)
            sources.append(cache/ARTIFACT_NAMESPACE)
            log(f'Verified {j["kind"]} ZIP: {zpath.name}; complete={j.get("complete")}')
    for m in manifests:
        j=_transfer_manifest_ok(load_json(m)); sources.append(_verify_transfer_tree(m.parent,j))
        log(f'Verified extracted {j["kind"]} transfer: {m.parent}; complete={j.get("complete")}')
    return sorted(set(sources))

def assert_shared_locators(roots):
    """Refuse to merge independently trained completed localizers for the same fold."""
    for f in range(5):
        ids=set()
        for root in roots:
            d=Path(root)/'nb01b'/f'fold{f}'/'DONE.json'
            if d.is_file():
                j=load_json(d); ids.add((j.get('signature'),j.get('checkpoint_sha256'),j.get('boxes_sha256')))
        if len(ids)>1: raise RuntimeError(f'Fold {f} has conflicting localizers. Share ONE NB01B bundle; never train it independently on both accounts.')

def export_transfer(ctx, kind, models=(), seed=42):
    root=ctx.paths.root; files=set()
    def include(p):
        p=Path(p)
        if p.is_file(): files.add(p)
        elif p.is_dir(): files.update(q for q in p.rglob('*') if q.is_file() and not q.name.endswith(('.tmp','.restore_tmp')))
    include(root/'pipeline_identity.json'); include(root/'nb01b')
    # baseline transfer includes every baseline result, its predictions and its inference/resume checkpoints.
    complete_folds={}; oof_counts={}; expected_cases=set(ctx.dev().case_id)
    if kind=='baseline':
        import panvrr_pipeline as P
        include(root/'nb02')
        for model in models:
            include(root/'runs'/ctx.profile/model/f'seed{seed}')
            include(root/'predictions'/ctx.profile/model/f'seed{seed}')
            include(root/'diagnostics'/model)
            complete_folds[model]=P.completed_folds(ctx,model,seed)
        if 'nnUNetv2' in models: include(root/'nnunet_results'/ctx.profile/f'seed{seed}')
        cases=read_csv(root/'nb02'/'baseline_case_metrics.csv')
        for model in models:
            d=cases[(cases.model==model)&(cases.profile==ctx.profile)&(cases.seed==seed)] if len(cases) and {"model","profile","seed"}.issubset(cases.columns) else pd.DataFrame()
            oof_counts[model]=len(d)
        pp=load_json(root/"nb02"/"baseline_postprocessing.json") if (root/"nb02"/"baseline_postprocessing.json").is_file() else {}
        predictions_ok=all(all((P.pred_dir(ctx,m,seed,f)/f"{case}{suffix}").is_file() for suffix in (".nii.gz","_prob.nii.gz")) for m in models for f in range(5) for case in ctx.fold_cases(f)[1])
        complete=predictions_ok and set(pp)==set(models) and all(len(complete_folds[m])==5 for m in models) and all(
            oof_counts[m]==len(expected_cases) and len(cases[cases.model==m])==len(expected_cases) and set(cases.loc[cases.model==m,'case_id'])==expected_cases
            for m in models) if len(cases) and 'model' in cases else False
    elif kind=='localizer':
        complete_folds={'localizer':[f for f in range(5) if (root/'nb01b'/f'fold{f}'/'DONE.json').is_file() and load_json(root/'nb01b'/f'fold{f}'/'DONE.json').get('passed')]}
        complete=len(complete_folds['localizer'])==5
    else: raise ValueError(kind)
    # Registry filtered to baseline models only; never import unrelated runs.
    reg=read_csv(root/'run_registry.csv'); extra={}
    if kind=='baseline' and len(reg):
        reg=reg[(reg.run_id.isin(models))&(reg.seed==seed)&(reg.profile==ctx.profile)]
        extra[f'{ARTIFACT_NAMESPACE}/run_registry.csv']=reg.to_csv(index=False).encode()
    entries={}
    for p in sorted(files):
        name=f'{ARTIFACT_NAMESPACE}/{p.relative_to(root).as_posix()}'
        entries[name]={'size':p.stat().st_size,'sha256':sha256_file(p)}
    for name,b in extra.items(): entries[name]={'size':len(b),'sha256':hashlib.sha256(b).hexdigest()}
    session_errors=load_json(root/"nb02"/"session_errors.json") if kind=="baseline" and (root/"nb02"/"session_errors.json").is_file() else []
    manifest=dict(session_errors=session_errors,schema=TRANSFER_SCHEMA,namespace=ARTIFACT_NAMESPACE,library=LIB_VERSION,kind=kind,identity=ctx.fingerprints,
                  seed=seed,complete=bool(complete),completed_folds=complete_folds,oof_case_counts=oof_counts,
                  expected_oof_cases=len(expected_cases),locked_test_used=False,files=entries)
    dest=ctx.paths.output_root/('PanA_Localizer_Transfer.zip' if kind=='localizer' else 'PanA_Baseline_Transfer.zip')
    tmp=dest.with_suffix('.zip.partial'); tmp.unlink(missing_ok=True)
    require_disk(dest.parent,sum(v['size'] for v in entries.values())/1e9+.5,'Portable ZIP export')
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            z.writestr('PANA_TRANSFER_MANIFEST.json',json.dumps(manifest,indent=2,sort_keys=True))
            for p in sorted(files): z.write(p,f'{ARTIFACT_NAMESPACE}/{p.relative_to(root).as_posix()}')
            for n,b in extra.items(): z.writestr(n,b)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise IOError('ZIP CRC check failed')
        tmp.replace(dest)
    finally: tmp.unlink(missing_ok=True)
    log(f'EXPORTED {dest}: {dest.stat().st_size/1e9:.3f} GB; complete={complete}; folds={complete_folds}; OOF={oof_counts}')
    if kind=='baseline':
        # Lightweight inspection copy, NOT sufficient for final test inference.
        small=ctx.paths.output_root/'PanA_Baseline_Results_Only.zip'
        with zipfile.ZipFile(small,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            z.writestr('README.txt','Development results only. Use PanA_Baseline_Transfer.zip for downstream model inference.\n'+str(complete_folds))
            for p in sorted((root/'nb02').rglob('*')):
                if p.is_file(): z.write(p,p.relative_to(root).as_posix())
    return dest

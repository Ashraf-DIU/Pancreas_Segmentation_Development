import io, os, time, uuid, shutil, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, nibabel as nib
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
import engine, panvrr_core as C

app = FastAPI(title="PanA-VRR research demo")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","), allow_methods=["*"], allow_headers=["*"])
JOBS, POOL, LOCK = {}, ThreadPoolExecutor(1), threading.Lock()
MAX_MB, TTL = int(os.getenv("MAX_UPLOAD_MB", "150")), 1200

def cleanup():
    with LOCK:
        done = sorted((j for j in JOBS.items() if j[1]["state"] in ("done", "error")), key=lambda j: j[1]["time"])
        for n, (key, job) in enumerate(done):
            if time.time()-job["time"] > TTL or len(done)-n > 2:   # keep at most 2 results in memory
                shutil.rmtree(job["dir"], ignore_errors=True); JOBS.pop(key, None)

def reaper():
    while True:
        time.sleep(60); cleanup()
threading.Thread(target=reaper, daemon=True).start()

def run(key, path):
    job = JOBS[key]
    try:
        job["state"] = "running"
        result, raw, lab, geo, spacing = engine.analyse(path, lambda t: job.update(step=t))
        full = C.restore_to_original(lab, geo, 0).astype(np.uint8)
        nib.save(nib.Nifti1Image(full, np.array(geo["affine"])), str(Path(job["dir"])/"mask.nii.gz"))
        job.update(state="done", result=result, data=(raw, lab, spacing))
    except ValueError as e:
        job.update(state="error", error=str(e))
    except Exception as e:
        print("scan failed:", repr(e))
        job.update(state="error", error="The scan could not be analysed. Check the file and try again.")
    finally:
        path.unlink(missing_ok=True); job["time"] = time.time()

def get(key):
    if key not in JOBS: raise HTTPException(404, "This result has expired. Upload the scan again.")
    return JOBS[key]

@app.get("/api/health")
def health(): return dict(ok=True, models=len(engine.MODELS))

def sniff(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(16)
    print(f"upload: {size} bytes")
    if head[:2] == b"\x1f\x8b":
        ext = ".nii.gz"
    elif head[:4] in (b"\x5c\x01\x00\x00", b"\x00\x00\x01\x5c", b"\x1c\x02\x00\x00", b"\x00\x00\x02\x1c"):
        ext = ".nii"
    else:
        shutil.rmtree(path.parent, ignore_errors=True)
        what = "a ZIP archive, so extract it first" if head[:2] == b"PK" else "not a readable NIfTI file"
        raise HTTPException(400, f"This file is {what}. Size: {size/1e6:.1f} MB.")
    return path.rename(path.with_name("scan" + ext))

@app.post("/api/scan")
def scan(file: UploadFile):
    cleanup()
    name = (file.filename or "").lower()
    ext = ".nii.gz" if name.endswith(".nii.gz") else ".nii" if name.endswith(".nii") else None
    if not ext: raise HTTPException(400, "Upload a .nii or .nii.gz file.")
    if sum(j["state"] in ("queued", "running") for j in JOBS.values()) >= 3:
        raise HTTPException(429, "The server is busy. Try again in a few minutes.")
    folder = Path(tempfile.mkdtemp()); path = folder/("scan"+ext); size = 0
    with path.open("wb") as out:
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_MB << 20:
                out.close(); shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(413, f"File is larger than {MAX_MB} MB.")
            out.write(chunk)
    path = sniff(path)
    key = uuid.uuid4().hex
    JOBS[key] = dict(state="queued", step="Waiting in line", dir=str(folder), time=time.time())
    POOL.submit(run, key, path)
    return dict(id=key)

@app.get("/api/scan/{key}")
def status(key: str):
    j = get(key); return {k: j[k] for k in ("state", "step", "result", "error") if k in j}

@app.get("/api/scan/{key}/slice/{axis}/{index}")
def image(key: str, axis: str, index: int, outlines: bool = True):
    j = get(key)
    if "data" not in j or axis not in ("axial", "coronal", "sagittal"): raise HTTPException(404)
    raw, lab, spacing = j["data"]; buf = io.BytesIO()
    engine.render_slice(raw, lab, spacing, axis, index, outlines).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")

@app.get("/api/scan/{key}/mask")
def mask(key: str):
    j = get(key)
    if "data" not in j: raise HTTPException(404)
    return FileResponse(Path(j["dir"])/"mask.nii.gz", filename="segmentation_mask.nii.gz")

# Run guide ar Deployment guide

## A. Notebook run (Kaggle)
1. Kaggle-e notebook ta import korun. **Settings → Internet ON**. GPU optional.
2. **Add Input** diye apnar training output attach korun, jekhane ei duita ache:
   - `panavrr_v71/fold0..fold4/` (NB03-er final output: `FINAL_DEVELOPMENT.json`, `split.json`, `best.pt`)
   - `nb01b/fold0..fold4/locator.pt` (ROI localizer)
3. Optional: `TEST_CT` te ekta `.nii.gz` CT path din.
4. **Run All**. Sesh-e Output tab theke `pancreas-web.zip` download kore unzip korun.

## B. GitHub
Weight file 25 MB-er beshi hole browser upload hobe na, tai GitHub Desktop ba git use korun:
```
cd unzip-kora-folder
git init && git add . && git commit -m "Pancreas CT web app"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```
100 MB-er beshi kono file GitHub ney na.

## C. Render (backend)
1. render.com → New → **Web Service** → apnar repo.
2. Root Directory: `backend`, Language: Python 3
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1`
5. Plan: kompokkhe **2 GB RAM / 1 CPU** (31 Dec 2026-e dekha dam approx $25/month). Free 512 MB plan-e ei model cholbe na bole dhore nin.
6. Environment: `PYTHON_VERSION=3.11.9`, `FOLDS=0,1,2,3,4`, `ALLOWED_ORIGINS=*`
7. Deploy hole `https://<name>.onrender.com/api/health` khule `"ok": true` dekhun.

1 CPU-te 5-fold scan-e onek minute lagte pare. `FOLDS=0` dile druto hobe, kintu tokhon paper-er result ar praojjo na. Out-of-memory hole `FOLDS=0` din ba boro plan nin.

## D. Vercel (frontend)
1. GitHub-e `frontend/config.js` edit kore Render URL boshan (sheshe `/` chara).
2. vercel.com → Add New → Project → same repo.
3. Root Directory: `frontend`, Framework: **Other**, build command faka → Deploy.
4. Vercel URL ta Render-er `ALLOWED_ORIGINS`-e din, tarpor Render redeploy.

## E. Public korar age obosshoi test korun
| Input | Asha kora result |
|---|---|
| Brain ba chest CT | No pancreas detected |
| MSD Task07 tumor case | Green + red outline |
| Healthy abdominal CT (e.g. NIH Pancreas-CT) | No mass detected |

Vul hole Render-e `MIN_PANCREAS_ML` (default 15) bodlan.

## F. Jeta jana dorkar (website-eo lekha ache)
- Model **shudhu tumor-thaka pancreas CT** diye train hoyeche. Pancreas-nai ba healthy scan model kokhono dekheni.
- "Pancreas nai" decision ta ekta volume-based rule, validate kora hoyni.
- Paper-e mass Dice 43.65% ar 12.5% case-e mass puro miss. Tai "No mass detected" mane **cancer nai, ta noy**.
- MSD "mass" mane sob somoy cancer na (cyst/IPMN/NET-o hote pare).
- Eta research demo, diagnosis tool na. Real patient data nile anonymize korun ar local ethics/privacy niyom manun.
- MSD dataset license CC-BY-SA 4.0, credit din.

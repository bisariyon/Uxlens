# 🚀 Deploying UXLens to Hugging Face Spaces (Free)

> **Why Hugging Face Spaces?**  
> Render free tier crashes at 512 MB. Hugging Face Spaces gives you **up to 16 GB RAM** on free CPU instances —  
> perfect for PyTorch + XGBoost + Playwright.

---

## 📋 Prerequisites

- A [Hugging Face account](https://huggingface.co/join) (free)
- Git installed on your machine
- Your `GROQ_API_KEY` ready

---

## 🗂️ Overview of Changes Needed

| What                                   | Why                                  |
| -------------------------------------- | ------------------------------------ |
| Change port from `8000` → `7860`       | HF Spaces only exposes port 7860     |
| Add `README.md` with YAML front-matter | Tells HF Spaces this is a Docker app |
| Update `Dockerfile` CMD                | Use port 7860                        |
| Push to HF Git repo                    | HF builds and runs your Docker image |

---

## Step 1 — Create a New Space on Hugging Face

1. Go to [https://huggingface.co/spaces](https://huggingface.co/spaces)
2. Click **"Create new Space"**
3. Fill in the form:
   - **Space name:** `uxlens` (or any name you like)
   - **License:** `mit`
   - **SDK:** Select **`Docker`** ← **important**
   - **Visibility:** `Public` (free tier requires public)
4. Click **"Create Space"**

You will be taken to your new Space page. It will show a placeholder.

---

## Step 2 — Update Your `Dockerfile`

Change the port from `8000` to `7860`. Open your `Dockerfile` and change the **last line**:

```dockerfile
# OLD
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# NEW
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
```

Also change the `EXPOSE` line:

```dockerfile
# OLD
EXPOSE 8000

# NEW
EXPOSE 7860
```

---

## Step 3 — Add a `README.md` with HF Front-Matter

Hugging Face Spaces needs a special `README.md` at the root of your repo.  
**Replace your existing `README.md`** (it's currently almost empty) with this:

```markdown
---
title: UXLens
emoji: 🔍
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# UXLens — ML-Powered UX Evaluation System

Analyze any website's usability using CNN + XGBoost + LLM recommendations.
```

> The YAML block between `---` lines is **required** by Hugging Face. Do not remove it.

---

## Step 4 — Set Your Secret Environment Variable

Your app needs `GROQ_API_KEY`. **Never put it in your code or Docker image.**

1. Go to your Space on Hugging Face
2. Click **"Settings"** tab
3. Scroll down to **"Repository secrets"**
4. Click **"New secret"**
   - Name: `GROQ_API_KEY`
   - Value: paste your actual key
5. Click **"Add secret"**

HF will inject this as an environment variable at runtime — same as Render's dashboard.

---

## Step 5 — Clone Your HF Space and Push Your Code

Hugging Face uses Git as its deployment mechanism.

### 5a — Clone the empty HF Space repo

Open a terminal (in any folder, NOT inside your BTP project):

```bash
git clone https://huggingface.co/spaces/YOUR_HF_USERNAME/uxlens
cd uxlens
```

Replace `YOUR_HF_USERNAME` with your Hugging Face username.

### 5b — Copy your project files into the cloned folder

Copy everything from `d:\BTP\btp2026\` **except** the `.git` folder into the cloned `uxlens/` folder.

You can do this manually in File Explorer, or run in PowerShell:

```powershell
# Run this from d:\BTP\btp2026
$dest = "C:\path\to\your\cloned\uxlens"   # <-- change this path

Get-ChildItem -Exclude ".git", ".env" | Copy-Item -Destination $dest -Recurse -Force
```

> ⚠️ **Do NOT copy your `.env` file** — it contains secrets. It is already in `.gitignore`.

### 5c — Stage, commit, and push

```bash
cd C:\path\to\your\cloned\uxlens

git add .
git commit -m "Initial deploy to HF Spaces"
git push
```

When prompted for credentials:

- **Username:** your Hugging Face username
- **Password:** use a **HF Access Token** (not your account password)
  - Get one at: [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
  - Click **"New token"** → Role: `write` → Copy it

---

## Step 6 — Watch the Build

1. Go back to your Space page on Hugging Face
2. Click the **"Logs"** tab (or "Build" tab)
3. You'll see Docker building live — this takes **5–10 minutes** the first time  
   (it installs PyTorch, XGBoost, Playwright, and downloads your models)
4. When it says **"Running"** with a green dot, your app is live!

Your app URL will be:

```
https://YOUR_HF_USERNAME-uxlens.hf.space
```

---

## Step 7 — Verify Everything Works

Visit your Space URL and test:

- `https://YOUR_HF_USERNAME-uxlens.hf.space/` → Home page
- `https://YOUR_HF_USERNAME-uxlens.hf.space/v2` → V2 Crawler
- Try analyzing a URL to confirm the full pipeline works

---

## 🔄 How to Update Your Deployment Later

Whenever you make changes to the code:

```bash
# Inside your cloned uxlens/ folder
git add .
git commit -m "describe your changes"
git push
```

HF Spaces will **automatically rebuild and redeploy** on every push. Builds take ~5 min.

---

## 🛠️ Troubleshooting

### Build fails with "Playwright browser not found"

Your Dockerfile already handles this with:

```dockerfile
RUN playwright install chromium --with-deps
```

This is correct. If it still fails, check the build logs for the exact error.

### Model download fails during build

The `wget` commands in your Dockerfile download models from Google Drive.  
If Google Drive blocks the download (it sometimes does), you'll see an empty model file error.

**Fix:** Upload your models directly to the HF Space repo instead:

```bash
# Inside your uxlens/ folder, create models dir and copy model files
mkdir models
copy d:\BTP\btp2026\models\cnn_model.pth models\
copy d:\BTP\btp2026\models\xgb_dom.json models\

# Then remove the wget lines from Dockerfile since models are now in the repo
git add models/
git commit -m "Add model files directly"
git push
```

> ⚠️ Model files can be large. HF has a 10 GB repo limit on free tier (fine for most models).  
> If models are >100 MB, use [Git LFS](https://huggingface.co/docs/hub/repositories-getting-started#large-files):
>
> ```bash
> git lfs install
> git lfs track "*.pth" "*.json"
> git add .gitattributes
> ```

### App crashes with OOM (out of memory)

Free CPU Spaces have 16 GB RAM — you should be fine. But if you see OOM:

1. Go to Space **Settings** → **Hardware**
2. Upgrade to a paid tier (starts at $0.05/hr, only pay when used)

### GROQ_API_KEY not found

Make sure you added it as a **Repository Secret** in Step 4, not as a regular variable.  
Check `Settings → Repository secrets` on your Space page.

### Port errors in logs

Make sure **both** `EXPOSE` and the `CMD` in your Dockerfile use **`7860`** (not 8000).

---

## 📌 Quick Reference

| Item             | Value                                  |
| ---------------- | -------------------------------------- |
| Required port    | `7860`                                 |
| Free RAM         | ~16 GB CPU                             |
| Build time       | 5–10 min                               |
| App URL format   | `https://USERNAME-SPACENAME.hf.space`  |
| Redeploy method  | `git push`                             |
| Secrets location | Space Settings → Repository secrets    |
| HF Token URL     | https://huggingface.co/settings/tokens |
| HF Spaces home   | https://huggingface.co/spaces          |

---

## ✅ Final Checklist Before Pushing

- [ ] `Dockerfile` uses port `7860` in both `EXPOSE` and `CMD`
- [ ] `README.md` has the YAML front-matter block with `sdk: docker` and `app_port: 7860`
- [ ] `GROQ_API_KEY` added as a Repository Secret in HF Space Settings
- [ ] `.env` file is **NOT** in the repo (check `.gitignore`)
- [ ] Models either: download via `wget` in Dockerfile, OR are committed to the repo

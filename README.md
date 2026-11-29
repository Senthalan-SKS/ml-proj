# 🌦️ Lanka Weather AI Dashboard

An interactive Streamlit dashboard for predicting next-day maximum temperatures across Sri Lankan districts using an ensemble of machine learning models (Baseline, Bagging, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, LightGBM, XGBoost, and Stacking Regressor).

---

## 🚀 Model Storage & Hosting (GitHub Releases)

Because ensemble models (specifically deep unpruned Random Forest and Extra Trees) exceed GitHub's 100 MB file limit (`models_bundle.pkl` ~430 MB, `stacking_components.pkl` ~68 MB), large `.pkl` files are excluded from Git commits via `.gitignore`.

### Automatic Model Downloader
The Streamlit app (`app.py`) includes a built-in auto-downloader. When hosted on **Streamlit Community Cloud** or freshly cloned without local pickle files, `app.py` automatically downloads the model artifacts from the GitHub Release tag (`v1.0.0`) with a live progress indicator.

### Publishing the Model Release (One-time Setup)
Once you push this repository to GitHub:
1. Go to your GitHub repository: [Senthalan-SKS/ml-proj/releases](https://github.com/Senthalan-SKS/ml-proj/releases).
2. Click **Draft a new release** (or **Create a new release**).
3. Set **Tag version** to `v1.0.0` and **Release title** to `v1.0.0 - Trained Model Artifacts`.
4. Drag and drop your local model files into the **Attach binaries** box:
   - `models_bundle.pkl` (~430 MB)
   - `stacking_components.pkl` (~68 MB)
5. Click **Publish release**.

> [!NOTE]
> GitHub Releases allow free asset uploads up to **2 GB per file** with no Git LFS bandwidth limits or storage fees.

---

## 💻 Local Installation & Run

### 1. Clone repository
```bash
git clone https://github.com/Senthalan-SKS/ml-proj.git
cd ml-proj
```

### 2. Set up virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Launch Dashboard
```powershell
streamlit run app.py
```
*(If `models_bundle.pkl` is already in your folder, it will load immediately; otherwise, it will download it on startup).*

---

## 🌐 Deploying on Streamlit Cloud

1. Push this repository to GitHub (`git push -u origin main`).
2. Publish release `v1.0.0` with the model files as described above.
3. Visit [share.streamlit.io](https://share.streamlit.io), connect your GitHub account, and select:
   - **Repository:** `Senthalan-SKS/ml-proj`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!**

---

## 📊 Models & Architecture

The ensemble combines:
- **Baseline Models:** Persistence (Tomorrow = Today), Linear Regression
- **Tree & Bagging Models:** Decision Tree, Bagging Regressor, Random Forest, Extra Trees
- **Boosting Models:** AdaBoost, Gradient Boosting, LightGBM, XGBoost
- **Stacking Regressor:** Combines RF, XGBoost, LightGBM, and MLP via a Ridge meta-estimator.
- XGBoost estimators are stored in native `.json` format to ensure seamless cross-platform serialization.

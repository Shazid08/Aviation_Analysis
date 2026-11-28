# ✈️ Aviation Crash Analysis

Machine-learning analysis of the **Airplane Crashes and Fatalities Since 1908** dataset. The project looks for patterns in historical air accidents and models passenger survival using several techniques. Each technique lives in its own folder.

## 📂 Project structure

| Folder | Technique | What it does |
|---|---|---|
| [`K-Means/`](K-Means) | K-Means clustering | Groups crashes into risk clusters. Uses PCA (95% variance kept), cluster profiling, a weighted risk score, and temporal trend analysis. Includes a `Demo.py` that runs on synthetic data. |
| [`DBScan/`](DBScan) | DBSCAN clustering | Density-based clustering with grid-searched `eps` / `min_samples`, PCA, noise/outlier detection, and a saved model (`dbscan_model.pkl`). |
| [`Random Forest/`](Random%20Forest) | Random Forest regression | A step-by-step pipeline (cleaning → analysis → train/test split → model training → survival analysis) that predicts a crash's **survival rate**. Gradient Boosting is used for comparison, with bootstrap confidence intervals. |
| [`SVM/`](SVM) | Exploratory notebook | EDA on the raw data (crashes by year, operator, aircraft type, crash causes taken from summaries) plus PCA and clustering experiments. |

The K-Means and DBSCAN folders each have their own detailed `Readme.md`.

## 📊 Dataset

- **Source:** *Airplane Crashes and Fatalities Since 1908* (public Kaggle dataset)
- **Key columns:** `Date`, `Time`, `Location`, `Operator`, `Type`, `Aboard`, `Fatalities`, `Ground`, `Summary`
- **Engineered features:** year/month/hour, survival rate, fatality ratio, ground-to-aboard ratio, military vs. civilian flag

## 🧪 Evaluation

- **Clustering:** Silhouette score, Calinski-Harabasz index, Davies-Bouldin index, stability score
- **Regression:** MAE, RMSE, R², cross-validation and learning curves

## 🛠️ Tech stack

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn · Jupyter

## 🚀 Getting started

```bash
git clone https://github.com/Shazid08/Aviation_Analysis.git
cd Aviation_Analysis
pip install -r K-Means/requirements.txt

# K-Means analysis
cd K-Means && python K-Means.py

# Random Forest pipeline (run the numbered scripts in order)
cd "../Random Forest" && python "5.model_training copy.py"
```

The notebooks (`DBScan/DBSCAN.ipynb`, `SVM/airplanes.ipynb`) can be opened in Jupyter or VS Code.

> **Note:** the trained `.pkl` models in `Random Forest/` are large (~8 MB and ~23 MB), so cloning may take a moment.

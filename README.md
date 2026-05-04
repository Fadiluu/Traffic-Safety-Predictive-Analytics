# Traffic Safety Predictive Analytics — Big Data Ensemble Learning with PySpark

> A PySpark-powered big data pipeline that predicts the severity of real-world Dubai traffic incidents using ensemble machine learning — combining Bagging, Heterogeneous Ensembles, and SVC with SMOTE-ENN class balancing and 10-fold cross-validation.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PySpark](https://img.shields.io/badge/PySpark-Big%20Data-E25A1C?style=flat-square&logo=apachespark)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

---

## What is This Project?

This project builds a full big data machine learning pipeline to classify Dubai traffic incidents as **Minor (0)** or **Serious (1)** in severity. The data is sourced live from the Dubai Pulse government open data portal and processed using **Apache Spark** for scalable ingestion and feature engineering.

The core challenge is a severe class imbalance — serious accidents are a small minority of all recorded incidents. The project tackles this using **SMOTE-ENN** resampling and explores four ensemble strategies to find the best approach for minority class detection, a critical requirement for real-world traffic safety applications.

---

## Demo / Quick Look

```
Running Bagging Decision Tree...
Accuracy: 0.69
              precision    recall  f1-score   support
           0       0.95      0.69      0.80     21000+
           1       0.12      0.55      0.20       ~800

Running Heterogeneous Ensemble...
Accuracy: 0.58
True Negatives:  3124  |  False Positives: 2193
False Negatives:  304  |  True Positives:   307

→ Best minority-class recall achieved by Heterogeneous Ensemble
```

---

## Project Structure

```
traffic-safety-predictive-analytics/
├── predictive-analytics-traffic-safety.ipynb   # Full pipeline notebook
├── requirements.txt                            # Python dependencies
├── .gitignore                                  # Excludes data files, checkpoints
└── README.md
```

> **Note:** The dataset is downloaded automatically inside the notebook via `wget` from Dubai Pulse — no manual download needed. See [Getting Started](#getting-started).

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Big Data Engine | Apache Spark (PySpark) |
| ML & Preprocessing | Scikit-learn, Imbalanced-learn |
| Data Processing | PySpark SQL, PySpark MLlib (VectorAssembler), Pandas, NumPy |
| Class Balancing | SMOTE-ENN (combined oversampling + cleaning) |
| Visualization | Matplotlib, Seaborn |
| Dataset | Dubai Pulse — UAE Government Open Data Portal |

---

## Dataset

**Source:** [Dubai Pulse — Traffic Incidents Dataset](https://www.dubaipulse.gov.ae/dataset/c9263194-5ee3-4340-b7c0-3269b26acb43/resource/c3ece154-3071-4116-8650-e769d8416d88/download/traffic_incidents.csv)

The dataset is fetched automatically inside the notebook:

```python
!wget -q https://www.dubaipulse.gov.ae/dataset/c9263194-5ee3-4340-b7c0-3269b26acb43/resource/c3ece154-3071-4116-8650-e769d8416d88/download/traffic_incidents.csv
```

**Key columns:**

| Column | Description |
|---|---|
| `acci_id` | Unique accident ID |
| `acci_time` | Timestamp of incident (`dd/MM/yyyy HH:mm:ss`) |
| `acci_name` | Arabic text describing incident type and severity |
| `acci_x` / `acci_y` | Latitude / Longitude of incident |

**Target:** `Severity` — extracted from `acci_name` (Arabic):
- `بسيط` → 0 (Minor)
- `بليغ` → 1 (Serious)

**Class imbalance:** 21,000+ minor incidents vs. ~800 serious — a ratio of roughly 26:1.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/traffic-safety-predictive-analytics.git
cd traffic-safety-predictive-analytics
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook predictive-analytics-traffic-safety.ipynb
```

Run all cells top to bottom. The dataset is downloaded automatically in the second cell.

> **Java required:** PySpark needs Java 8 or 11 installed. Check with `java -version`. Download from [adoptium.net](https://adoptium.net) if needed.

---

## How It Works

The pipeline runs in five stages:

### 1. Spark Session & Data Ingestion
- A local `SparkSession` is created with app name `CSCI-316 Project` on port `4050`
- The Dubai Pulse CSV is fetched via `wget` and loaded into a Spark DataFrame with `inferSchema=True`

### 2. Data Cleaning & Feature Engineering (PySpark)
- Null rows dropped with `df.dropna()`
- Columns renamed for clarity (`acci_id` → `Accident_ID`, `acci_x` → `Latitude`, etc.)
- `Accident_Time` parsed from string to timestamp (`dd/MM/yyyy HH:mm:ss`)
- Time-based features extracted:
  - `Hour` — hour of day (detects late-night / rush-hour patterns)
  - `Weekday` — day name for weekday vs. weekend patterns
  - `Weekday_Num` — numeric day of week via `dayofweek()`
- `Severity` extracted from Arabic text in `Accident_Name` using `regexp_extract()`, mapped to 0/1
- `Incident_Type` extracted (text before the `-` separator)
- Redundant columns excluded from the modelling DataFrame (not dropped — preserved for future use)

### 3. Preprocessing Pipeline (PySpark → Scikit-learn)
- `VectorAssembler` combines `Hour`, `Weekday_Num`, `Latitude`, `Longitude` into a Spark feature vector
- Spark vectors converted to NumPy arrays via a custom UDF (`to_array`)
- Collected to Pandas with `.toPandas()` for scikit-learn compatibility
- `StandardScaler` applied — produces `Hour_scaled`, `Weekday_Num_scaled`, `Latitude_scaled`, `Longitude_scaled`
- Correlation analysis run across all numeric features — confirmed no multicollinearity (max: 0.175 between Lat/Long)
- `Weekday_Num_scaled` **dropped** — showed zero variation across classes, adding no discriminative value

### 4. Class Balancing & Ensemble Models

**SMOTE-ENN** applied to training set only (80/20 stratified split). It combines:
- **SMOTE** — generates synthetic minority class samples
- **ENN (Edited Nearest Neighbours)** — removes noisy boundary samples from both classes

Four ensemble strategies trained and evaluated:

| Model | Strategy | Key Detail | Accuracy | Minority Recall |
|---|---|---|---|---|
| Bagging Decision Tree | Homogeneous bagging | 10 DTs on bootstrap samples, majority vote, `class_weight='balanced'` | 69% | Low |
| Heterogeneous Ensemble | Diverse classifiers | DT + Logistic Regression + SVM, majority vote across 10 iterations | 58% | **Best** |
| Heterogeneous Weighted Voting | Diverse + weights | DT=0.4, LR=0.3, SVM=0.3 weighted aggregation | ~58% | Similar to unweighted |
| Bagging SVC | Homogeneous bagging | 5 linear SVMs on bootstrap samples, majority vote | 44% | Biased to majority |

**Key finding:** Accuracy alone is misleading on imbalanced data. The Heterogeneous Ensemble — despite lower overall accuracy — outperformed all others on minority class recall, which is what matters most for serious accident detection.

### 5. 10-Fold Cross-Validation (Custom Implementation)

Two custom functions are implemented from scratch — no sklearn `cross_val_score`:

- `k_fold_split(X, y, k=10)` — shuffles indices and splits into 10 folds
- `evaluate_ensemble(model, X, y, k, n_estimators)` — loops through each fold, trains on 9, tests on 1, returns mean accuracy and standard deviation across all folds

---

## Results Summary

| Model | CV Mean Accuracy | CV Std Dev | Best For |
|---|---|---|---|
| Bagging Decision Tree | ~0.69 | Low | Overall accuracy |
| Heterogeneous Ensemble | ~0.58 | Moderate | Minority class recall |
| Heterogeneous Weighted Voting | ~0.58 | Moderate | Balanced output |
| Bagging SVC | ~0.44 | High | — |

**Conclusion:** The persistent difficulty classifying the minority class across all models suggests the available features (hour, weekday, lat/long) are not sufficiently discriminative for serious accident severity prediction. Future work should incorporate weather data, road type, traffic volume, and vehicle type.

---

## Model Card

| Field | Detail |
|---|---|
| Task | Binary classification — traffic incident severity prediction |
| Target | Severity: 0 = Minor, 1 = Serious |
| Training data | Dubai Pulse traffic incidents (real UAE government data) |
| Class balancing | SMOTE-ENN (training set only) |
| Primary metric | Recall for minority class (Serious accidents) |
| Known limitations | Features have near-zero correlation with severity; minority class remains hard to classify |
| Intended use | Traffic risk analysis and safety planning support |
| Not intended for | Real-time autonomous incident response without human review |
| Bias risk | Model may systematically underclassify serious accidents due to data scarcity |

---

## Limitations

- **Weak feature signal:** Max correlation between any feature and severity is 0.029 — time and location alone are insufficient predictors.
- **Severe class imbalance:** ~26:1 ratio. Even after SMOTE-ENN, the minority class remains hard to classify.
- **KNN underperformance:** KNN was tested but failed severely under class imbalance, even post-resampling.
- **Local Spark only:** The `SparkSession` runs in `local` mode — for true big data scale, deploy on a cluster (Databricks, AWS EMR, etc.).
- **Static dataset:** The CSV is a point-in-time snapshot; a production system would need a live Spark Streaming pipeline.

---

## Requirements

```
pyspark
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
scipy
jupyter
```

Install all with:

```bash
pip install -r requirements.txt
```

---

## Roadmap

- [ ] Incorporate richer features: weather conditions, road type, vehicle count, speed limits
- [ ] Try XGBoost and LightGBM for better gradient boosting on imbalanced data
- [ ] Deploy Spark on a distributed cluster (Databricks / AWS EMR)
- [ ] Build a real-time Spark Streaming pipeline from live Dubai Pulse feeds
- [ ] Add SHAP explainability for individual incident severity predictions
- [ ] Experiment with cost-sensitive learning as an alternative to SMOTE-ENN

---

## License

This project is licensed under the MIT License.

---

*Muhammed Fadil | University Project | University of Wollongong in Dubai Graduate*

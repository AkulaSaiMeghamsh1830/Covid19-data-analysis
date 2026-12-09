# 🦠 COVID-19 Global Data Analysis

**An end-to-end data science project: cleaning, exploring, clustering and modelling country-level COVID-19 data.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20wrangling-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

Case counts explain about **80%** of the differences in COVID deaths per million between countries. The measured case fatality rate, on the other hand, mostly reflects *when* and *how widely* a country tested, not how deadly the virus was there.

---

## 📌 Key findings

| # | Finding |
|---|---------|
| 1 | **Burden is concentrated.** 10 countries hold ~70% of all cases. The USA alone has 5.0M cases and ~163K deaths. |
| 2 | **Per capita, the ranking changes.** Belgium (850 deaths per 1M), the UK (683) and Peru (619) are hardest hit. Qatar has the most cases per person (~39,900 per 1M) but only 63 deaths per 1M. |
| 3 | **Europe's 6.9% fatality rate is ~3× Asia's or Africa's (2.1–2.2%).** The likely reason is timing: Europe's spring outbreak was tested mostly in hospitals, so mild cases went uncounted. It does not show the virus was deadlier there. |
| 4 | **Three country profiles emerge** from K-means clustering: under-tested hotspots, widely tested countries with big outbreaks, and light outbreaks with low testing. |
| 5 | **Deaths per million are predictable** (cross-validated R² = 0.82, typical error ≈ 1.7×). **Fatality rate is not** (R² = 0.28), because it depends on age structure, hospital capacity and how deaths were counted, none of which are in this dataset. |

---

## 📂 Dataset

- **Source:** Worldometer COVID-19 country snapshot (`worldometer_data.csv`)
- **Size:** 209 rows (countries/territories) × 16 columns: population, total cases, deaths, recoveries, active and critical cases, tests, per-million rates, continent, WHO region
- **Date:** the file has no date column. The totals (19.2M cases, 713K deaths) match roughly **early August 2020**.

---

## 🔄 Pipeline

```mermaid
flowchart LR
    A["Raw CSV<br/>209 rows, 16 cols"] --> B["Clean<br/>drop ship and empty cols,<br/>flag bad test data"]
    B --> C["Feature engineering<br/>CFR, positivity,<br/>log transforms"]
    C --> D["EDA<br/>totals, continents,<br/>correlations"]
    C --> E["K-means<br/>3 country profiles"]
    C --> F["Regression<br/>deaths per million"]
    D --> G["Findings"]
    E --> G
    F --> G
```

---

## 📊 Visual results

### Where the cases are
![Top 10 countries by total cases](images/02_top10_cases.png)

### Per-capita burden tells a different story
![Deaths and cases per million, top 10](images/03_per_capita.png)

### What correlates with what
![Spearman correlation heatmap](images/04_correlation.png)

### Testing vs case fatality rate: no clear trend
High-CFR countries are mostly European, which hides the effect of testing. Timing is a confounder.

![Testing vs case fatality rate](images/05_testing_vs_cfr.png)

### Country profiles found by K-means
![K-means clusters, cases vs deaths per million](images/07_clusters.png)

### Model: predicted vs actual deaths per million
![Predicted vs actual deaths per million](images/09_predicted_vs_actual.png)

### What drives the predictions
![Feature importance](images/08_feature_importance.png)

---

## 🌍 Results at a glance

### By continent

| Continent | Cases per 1M | Deaths per 1M | Fatality rate |
|---|---:|---:|---:|
| North America | 10,041 | 390 | 3.9% |
| South America | 10,539 | 359 | 3.4% |
| Europe | 3,989 | 275 | **6.9%** |
| Asia | 1,478 | 32 | 2.1% |
| Africa | 753 | 17 | 2.2% |
| Australia/Oceania | 531 | 7 | 1.3% |

### Country profiles (K-means, k = 3, 126 countries with ≥ 1,000 cases and valid test data)

| Profile | Countries | Median cases per 1M | Median deaths per 1M | Median test positivity | Examples |
|---|---:|---:|---:|---:|---|
| Under-tested hotspots | 21 | 5,124 | 143 | 26.1% | Brazil, Mexico, Peru, Colombia |
| Widely tested, big outbreaks | 57 | 3,807 | 69 | 4.4% | USA, Russia, South Africa, Italy |
| Light outbreaks, low testing | 48 | 384 | 6 | 3.2% | India, Pakistan, Indonesia, Nigeria |

### Models (5-fold cross-validation, 130 countries)

| Model | Target | MAE | R² |
|---|---|---:|---:|
| Baseline (predict the mean) | log deaths per 1M | 0.61 | 0.00 |
| **Linear regression** | log deaths per 1M | **0.23** | **0.82** |
| Random forest | log deaths per 1M | 0.25 | 0.79 |
| Linear regression, without cases per 1M | log deaths per 1M | 0.30 | 0.72 |
| Random forest | case fatality rate (%) | 1.62 pts | 0.28 |

MAE is in log₁₀ units, so 0.23 means a typical prediction is off by a factor of about 1.7. The baseline is off by about 4×.

**Where the model is wrong is informative:** Belgium (850 actual vs ~206 predicted) and the UK (683 vs ~205) had far more deaths than their case and testing numbers suggest. Singapore (5 vs ~71) and Qatar (63 vs ~254) had far fewer, with cases concentrated in young migrant workers.

---

## 🛠️ Methodology

### 1. Data cleaning

| Issue | Action | Why |
|---|---|---|
| "Diamond Princess" row | Dropped | A cruise ship, not a country |
| `NewCases`, `NewDeaths`, `NewRecovered` ~98% empty | Dropped | Too little data to use |
| `TotalDeaths` blank for 21 small territories | Filled with 0 | Blank means no deaths reported |
| No recovery data for Spain, UK, Sweden, Netherlands | Left missing | Guessing would distort recovery rates |
| Test counts lower than case counts (Sudan, Yemen, Egypt, Guinea, Suriname, Guinea-Bissau) | Set test data to missing when positivity > 50% | More positives than tests is impossible, so the test figures are incomplete |
| Trailing space in "Brunei " | Stripped | Prevents grouping bugs |

Statistics and models use only countries with **at least 1,000 cases**, because ratios from tiny counts are noise.

### 2. Feature engineering
- **Case fatality rate (CFR)** = deaths ÷ cases × 100
- **Test positivity** = cases ÷ tests × 100
- **Recovery rate** = recovered ÷ cases × 100
- **log₁₀ transforms** of cases, deaths and tests per million and of population. These values span 4–6 orders of magnitude, so without the log a few extreme countries dominate both clustering and regression.

### 3. Clustering
Five standardised features (log cases/1M, log deaths/1M, log tests/1M, positivity, recovery rate) feed K-means. The silhouette score barely separates k = 2 (0.32) from k = 3 (0.30), so I chose **k = 3** for interpretability: the third group splits under-tested hotspots from well-tested outbreaks.

### 4. Modelling
Linear regression and random forest are compared against a mean baseline using 5-fold cross-validation, so every score comes from countries the model never saw. A **leakage check** drops cases per million, since more cases trivially means more deaths. The model still explains 72% of the variation from testing, positivity, population and continent. A simple model beat the random forest because the log-log relationship is close to linear and the sample is small.

---

## ⚠️ Limitations

- **One snapshot in time.** There is no time series, so no growth curves, waves or lag effects.
- **Inconsistent reporting.** Countries define cases and deaths differently. Belgium, for example, counted suspected COVID deaths.
- **Missing confounders.** Age structure, healthcare capacity and lockdown timing are not in the data.
- **Small sample.** About 130 usable countries. Results show association, not causation.

## 🚀 Next steps

- Join World Bank data (median age, hospital beds per 1,000) to test the explanations for differing fatality rates.
- Use a daily time series (for example Johns Hopkins) to forecast cases.
- Add an interactive dashboard (Plotly or Streamlit).

---

## 🗂️ Repository structure

```
covid19-data-analysis/
├── README.md
├── COVID19_Data_Science_Project.ipynb   # full analysis, with outputs
├── worldometer_data.csv                 # raw data
├── clean_covid.csv                      # cleaned data with engineered features
├── clusters.csv                         # country → cluster profile
├── requirements.txt
└── images/                              # charts used in this README
```

## ▶️ How to run

```bash
git clone https://github.com/<your-username>/covid19-data-analysis.git
cd covid19-data-analysis
pip install -r requirements.txt
jupyter notebook COVID19_Data_Science_Project.ipynb
```

`requirements.txt`:

```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

Run all cells top to bottom. The notebook also saves the charts into `images/`.

---

## 👤 Author

**[Your Name]**: [LinkedIn](https://www.linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)

## 📄 License

Released under the MIT License. Data belongs to Worldometer and is used here for educational analysis.

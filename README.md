# Predict Customer Personality to Boost Marketing Campaign using Machine Learning

Unsupervised customer segmentation project that clusters retail customers based on demographics, spending habits, purchasing behavior, and campaign engagement — enabling personalized marketing instead of one-size-fits-all campaigns.

**Author:** Faisal Khoirudin
[LinkedIn](https://www.linkedin.com/in/faisal-khoirudin) · [GitHub](https://github.com/faisal-khoirudin/) · faisalkhoirudinn@gmail.com

---

## 1. Business Problem

Marketing currently treats every customer the same way, which leads to:

- **Wasted spend** — offers reach customers unlikely to respond (e.g. catalog offers sent to web-only shoppers, premium offers sent to deal-seekers).
- **Missed retention** — high-value customers quietly disengage before recency flags them, by which point the relationship is already at risk.
- **Generic messaging** — blanket campaigns ignore real differences in what customers buy, how they buy, and why they respond.

**Goal:** segment customers into behaviorally distinct groups to enable personalized marketing, stronger retention, higher marketing ROI, and sharper product strategy.

## 2. Dataset

- **2,240 customers**, 29 raw features covering demographics, purchasing behavior, and marketing campaign history.
- Data collected from **July 2012 to June 2014**.
- Feature groups: Demographics (birth year, education, marital status, income, household composition), Purchasing Behavior (spend across 6 product categories, purchases by channel, web visits), Campaign History (response to 5 prior campaigns + latest offer, recency, complaints).

**Data quality issues identified:**
| Issue | Detail |
|---|---|
| Missing values | 24 missing `Income` records (~1.1%) |
| Constant features | `Z_CostContact`, `Z_Revenue` — no variance, no signal |
| Unrealistic ages | Birth years 1893, 1899, 1900 (100+ years old) |
| Income outlier | One record at 666,666,000 IDR |

## 3. Methodology

### 3.1 Data Preparation
- Dropped the 2 constant columns (`Z_CostContact`, `Z_Revenue`).
- Removed 24 records with missing `Income` (dropped rather than imputed, to protect segmentation integrity).
- Filtered out implausible birth years (`Year_Birth < 1940`) and the extreme income outlier.
- Converted `Dt_Customer` to datetime.
- Result: **2,212 clean records, 27 reliable features.**

### 3.2 Feature Engineering
From the 27 cleaned columns, **31 new features** were engineered across four dimensions (using enrollment reference year 2014):

- **Demographic (+7):** `Age`, `Generation` (Millennial → Silent Generation banding), `Total_Children`, `Family_Size`, `Has_Children`, `Customer_Tenure_Days/Years`
- **Spending (+5):** `Total_Spending`, `Total_Purchases`, `Avg_Spending_Per_Purchase`, `Fresh_Product_Ratio`, `Gold_Product_Ratio`
- **Purchasing Behavior (+5):** `Deal_Purchase_Ratio`, `Web_Purchase_Ratio`, `Catalog_Purchase_Ratio`, `Store_Purchase_Ratio`, `Purchase_Frequency`
- **Campaign Engagement (+4):** `Campaign_Acceptance_Rate`, `Conversion_Rate` (Response / Web Visits), `Total_Engagement_Score`, `Complaint_Indicator`

### 3.3 Exploratory Data Analysis
- **Univariate:** Income is roughly normal (peak 40–60M IDR); Age is unimodal, peaking in the 40s; Total Spending and Conversion Rate are heavily right-skewed (classic 80/20 pattern, most customers near-zero conversion).
- **Bivariate:** Strong positive relationship between Income and Total Spending, and between Total Purchases and Total Spending. Converted customers show higher median spending than non-converted ones. Income rises step-wise with campaigns accepted.
- **Multivariate (correlation heatmap):** Uncovered two opposing shopper archetypes — the **Catalog Shopper** (`Catalog_Purchase_Ratio` correlates +0.65 with Income, +0.72 with Spending — a premium channel) and the **Deal Shopper** (`Deal_Purchase_Ratio` correlates -0.67 with Income, -0.65 with Spending — a budget-conscious channel).

### 3.4 Feature Selection & Scaling
Narrowed 50 engineered features down to **16 non-redundant variables** spanning Demographic (5), Spending (5), Purchasing Behavior (4), and Campaign Engagement (2), dropping redundant/derived duplicates (e.g. `CLV_Proxy`, `Family_Size`). Features were standardized with `StandardScaler` (mean ≈ 0, std ≈ 1) so that distance-based clustering isn't dominated by large-magnitude features like Income.

### 3.5 Clustering
- **Algorithm:** K-Means (with Hierarchical Clustering and Gaussian Mixture Models used as a robustness check).
- **Determining K:** Evaluated k = 2–10 using Elbow Method, Silhouette Score, and Davies-Bouldin Index. All three metrics statistically favored k=2, but this was judged too coarse to be actionable (essentially just "big spenders vs. small spenders").
- **Final choice: k = 3**, selected for interpretability — it reveals a meaningful low/medium/high-value segmentation without over-fragmenting the base.
- Dimensionality reduced to 2 components via PCA for visualization only (clustering itself runs on the full 16-feature scaled space to preserve interpretability).

## 4. Customer Segments

| Segment | Share | Income | Total Spending | CLV Proxy | Conversion Rate | Profile |
|---|---|---|---|---|---|---|
| **Cluster 0 — Occasional Value Seekers** | 42.5% (n=940) | 33.1M IDR (lowest) | 85,884 IDR (lowest) | 256K IDR | 0.01 | Largest, lowest-value segment. Store-first (0.44), most deal-driven (0.26), catalog almost unused. Largest households. |
| **Cluster 1 — Steady Family Buyers** | 35.1% (n=776) | 58.2M IDR (mid) | 701,043 IDR (mid) | 1.94M IDR | 0.02 | Mid-tier income/spending with headroom not yet converted. Most digitally active (Web ratio 0.31). |
| **Cluster 2 — VIP Big Spenders** | 22.4% (n=496) | 77.9M IDR (highest) | 1.45M IDR (highest) | 5.98M IDR | 0.15 (highest) | Smallest but most valuable segment. Highest campaign acceptance (0.88), lowest deal reliance (0.06), only segment where catalog is a meaningful channel. |

### Segment Recommendations

**Cluster 0 — Occasional Value Seekers:** Win on price, not premium positioning. Push family-size value bundles through in-store deals/POS offers; avoid catalog investment; prioritize onboarding-style retention over broad campaigns.

**Cluster 1 — Steady Family Buyers:** Grow share-of-wallet via web-first digital personalization and retargeting; test catalog as a secondary channel; use frequency-based nudges to build purchasing habits.

**Cluster 2 — VIP Big Spenders:** Protect and deepen the relationship — this segment is already highly responsive. Maintain catalog + store premium/large-basket offers, run a VIP program with status perks rather than discounts, and monitor satisfaction proactively despite the zero complaint rate.

## 5. Repository Contents

| File | Description |
|---|---|
| `Predict_Customer_Personality_to_Boost_Marketing_Campaign_using_Machine_Learning.ipynb` | Full analysis notebook: data understanding, cleaning, feature engineering, EDA, clustering, evaluation, and profiling |
| `Predict_Customer_Personality_To_Boost_Marketing_Campaign_By_Using_Machine_Learning_pptx.pdf` | Business-facing presentation summarizing findings and recommendations |
| `marketing_campaign_data.csv` | Raw dataset (not included in repo — see Data section) |

## 6. Tech Stack

- **Language:** Python 3 (Jupyter Notebook)
- **Data handling:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Preprocessing / dimensionality reduction:** `scikit-learn` (`StandardScaler`, `PCA`)
- **Clustering:** `scikit-learn` (`KMeans`, `AgglomerativeClustering`), `GaussianMixture`
- **Evaluation:** `silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`

## 7. How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook "Predict_Customer_Personality_to_Boost_Marketing_Campaign_using_Machine_Learning.ipynb"
```

Place `marketing_campaign_data.csv` in the same directory as the notebook before running.

## 8. Key Takeaways

- Three statistically-grounded and business-actionable customer segments were identified from behavioral and demographic data.
- The smallest segment (VIP Big Spenders, 22.4%) drives disproportionate value and campaign responsiveness — a clear retention and premium-personalization priority.
- Channel preference (Catalog vs. Deal purchase ratio) emerged as a strong, previously underused signal for distinguishing premium vs. budget-conscious shoppers.
- Segment-specific strategies (channel, product tier, and retention tactics) replace the current one-size-fits-all campaign approach.

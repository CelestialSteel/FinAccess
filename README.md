# DataSprint 2026: Predicting Financial Health Outcomes in Kenya 🇰🇪

## 📋 Project Overview
This repository contains our team's end-to-end data science solution for the **Strathmore Data Community (SDC) x iLabAfrica DataSprint 2026**. 

Using a curated version of the **2024 FinAccess Household Survey** consisting of 20,871 Kenyan adults and 28 features, we built a multiclass machine learning model to predict whether an individual's financial situation has **Improved**, **Stayed the same**, or **Worsened**. Beyond accurate predictive modeling, this project surfaces the key socio-economic, digital, and structural drivers of financial health to deliver actionable insights to Kenyan policymakers, central banks, and development partners.

### 👥 Team Details
* **Team Name:** GOD DID!
* **Team Members:**
    * Griffin Wanjala Sitati
    * Ian Kiprotich
    * Devyan Jethwa

---

## 🛠️ Tooling & Environment
* **Language:** Python 3
* **Development Platform:** Google Colab / Jupyter Notebooks (`.ipynb`)
* **Core Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`

---

## 🔬 Methodology & The CRISP-DM Framework
We strictly adhered to the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** framework to move systematically from high-level objectives to robust predictive deployment:

### 1. Business & Data Understanding
* **Objective:** Multiclass classification identifying a person's 1-year financial trajectory.
* **Key Insight:** Over half of the survey respondents (52.6%) noted their financial situation had worsened. High structural class imbalance requires optimization beyond basic Accuracy to protect against minority-class failure.
* **Data Profile:** 20,871 records exploring demographics, livelihood (e.g., `monthly_income`), digital footprints (`mobile_money_access`), and institutional barriers.

### 2. Data Preparation & Engineering
* **Handling Systemic Missingness:** The column `barriers_bank` contained 27.5% missing records. This was not missing at random; it exclusively represented individuals who already maintain a bank account and thus face no entrance barrier. We meaningfully handled this by imputing missing indices with a new structural category: `'No barrier'`.
* **Socio-economic Scale Scaling:** Extreme variances in skewed continuous columns like `monthly_income` (ranging from KES 100 to KES 200,000) were scaled to ensure smooth vector convergence during modeling.
* **Categorical Encodings:** Multi-categorical variables (e.g., `county`, `education_level`, `marital_status`) were properly encoded via Target/One-Hot encoding strategies.
* **Data Integrity Baseline:** To adhere to rigorous data science principles, we completed all splits (Train/Test) *before* applying any preprocessing transformations or scaling parameters to prevent systemic **Data Leakage**.

### 3. Modeling Approach
We iterated from interpretable structural baselines to highly performant non-linear tree models:
* **Baseline:** Logistic Regression & Decision Trees for structural interpretability.
* **Champion Architecture:** Extreme Gradient Boosting (**XGBoost**) and **Random Forests**.
* **Handling Class Imbalance:** Because the majority class ('Worsened') dominates the distribution, we explicitly tuned model hyperparameters using `class_weight='balanced'` (for Random Forest) or scale tuning parameters to force the model to actively learn features mapping to 'Improved' and 'Stayed the same'.

### 4. Evaluation Strategy
* **Primary Metric:** **Weighted F1-Score**. This metric explicitly penalizes models that suffer from the *Accuracy Illusion* (e.g., blindly predicting 'Worsened' every time to score a deceptively high raw accuracy while remaining 100% useless in practice).
* **Validation Artifacts:** The final notebook extracts a localized Classification Report (class-by-class Precision and Recall) and a Visual Confusion Matrix to track exactly where model cross-classification confusion is occurring.

---

## Key Exploratory Findings & Visualizations
1.  **The Income Gradient:** There is a stark correlation between financial resilience and income bands. Individuals with a median monthly income around KES 5,000 exhibit high vulnerability to external shocks compared to higher brackets.
2.  **Digital Integration Catalyst:** Access to mobile money networks serves as the single strongest operational safety net against household financial degradation, signaling that digital infrastructure accelerates micro-economic stability.

---

##  Policy Recommendations
1.  **Targeted Financial Buffers for Shocks:** Since financial deterioration is highly driven by systemic shocks, the government and NGOs should build structured crop/drought micro-insurance models mapped directly to vulnerable rural counties.
2.  **Lowering Institutional Bank Entry Barriers:** Given that "Affordability" tracks heavily as an exclusion barrier in `barriers_bank`, financial institutions should eliminate account maintenance penalties and scale low-tier smartphone-driven digital banking.

---

*N/B -Visualizations are covered in the Jupyter Notebook*

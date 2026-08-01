# Health Insurance Premium Prediction — ML Documentation

Access Link :- https://ml-project-premium-prediction-1.streamlit.app/

Machine-learning side of the **Health Insurance Cost Predictor**. This document covers only the
data science work: how the data was cleaned, why the dataset was **split into two age segments
(Young: 18–25, and Rest: 26+)**, how a **separate model was trained for each segment**, and how
those trained models are **wired back into the app for live prediction**.

> **What the model predicts:** `annual_premium_amount` — the yearly premium in ₹.
> This is a **regression** problem, not classification. The `insurance_plan`
> (Bronze / Silver / Gold) is an **input feature**, not the output.

---

## 1. Repository Layout (ML files only)

```
project_1_model_retraining_resources/
│
├── premiums.xlsx                             # Raw source dataset (50,000 rows, 13 cols)
├── premiums_young.xlsx                       # Segment 1: age <= 25   (20,096 rows)
├── premiums_rest.xlsx                        # Segment 2: age >  25   (29,904 rows)
├── premiums_young_with_gr.xlsx               # Young segment + genetical_risk feature
│
├── ml_premium_prediction.ipynb               # STEP 1 — baseline model on the FULL dataset
├── data_segmentation.ipynb                   # STEP 2 — splits data into young / rest
├── ml_premium_prediction_young.ipynb         # STEP 3 — young-only model (failed, 73% error)
├── ml_premium_prediction_rest.ipynb          # STEP 3 — rest-only model (worked, 0.3% error)
├── ml_premium_prediction_young_with_gr.ipynb # STEP 4 — young model retrained w/ genetical_risk ✅ FINAL
├── ml_premium_prediction_rest_with_gr.ipynb  # STEP 4 — rest model retrained (consistent schema) ✅ FINAL
│
└── app/
    ├── prediction_helper.py                  # Inference layer — routes input to the right model
    ├── main.py                               # Streamlit UI (not covered in this README)
    └── artifacts/
        ├── model_young.joblib                # LinearRegression   (age <= 25)
        ├── model_rest.joblib                 # XGBRegressor       (age >  25)
        ├── scaler_young.joblib               # MinMaxScaler + cols_to_scale (young)
        └── scaler_rest.joblib                # MinMaxScaler + cols_to_scale (rest)
```

---

## 2. Dataset

**Source:** `premiums.xlsx` — 50,000 policyholder records, 13 columns.

| Column | Type | Description |
|---|---|---|
| `age` | numeric | Age of the policyholder |
| `gender` | nominal | Male / Female |
| `region` | nominal | Northeast / Northwest / Southeast / Southwest |
| `marital_status` | nominal | Married / Unmarried |
| `number_of_dependants` | numeric | Dependants covered |
| `bmi_category` | nominal | Normal / Overweight / Obesity / Underweight |
| `smoking_status` | nominal | No Smoking / Occasional / Regular |
| `employment_status` | nominal | Salaried / Self-Employed / Freelancer |
| `income_level` | ordinal | `<10L`, `10L - 25L`, `25L - 40L`, `> 40L` |
| `income_lakhs` | numeric | Annual income in lakhs |
| `medical_history` | text | e.g. `Diabetes & High blood pressure` |
| `insurance_plan` | ordinal | Bronze / Silver / Gold |
| `annual_premium_amount` | numeric | **TARGET** |
| `genetical_risk` | numeric | Added later (0–5) — see Section 6 |

---

## 3. Data Cleaning & EDA

Applied identically in every notebook so all models share the same preprocessing contract.

1. **Column standardisation** — `df.columns.str.replace(" ","_").str.lower()`
2. **Missing values** — a handful of NaNs in `smoking_status`, `employment_status`,
   `income_level`; dropped with `df.dropna()` (< 0.1% of rows).
3. **Duplicates** — checked with `df.duplicated()`; none found.
4. **`number_of_dependants` negatives** — values like `-3`, `-1` were data-entry sign errors.
   Fixed with `.abs()` instead of dropping, to preserve rows.
5. **`age` outliers** — impossible ages present (`224`, `356`, `136`, ...). Filtered to `age <= 100`.
6. **`income_lakhs` outliers** — IQR bounds (`upper = 67`) would have removed **3,559 legitimate
   high-income records**. Instead used a **99.9th-percentile cutoff (`= 100 lakhs`)**, which
   removes only **10 rows**. Business-driven choice: high earners are real customers, not noise.
7. **`smoking_status` category merge** — the column had 6 labels for 3 real categories:
   `'Smoking=0'`, `'Does Not Smoke'`, `'Not Smoking'` → all mapped to `'No Smoking'`.

---

## 4. Feature Engineering

### 4.1 Normalized Risk Score (from `medical_history`)

`medical_history` is free text holding up to two conditions (`"Diabetes & Thyroid"`). It is
converted into a single numeric 0–1 risk score:

```python
risk_scores = {
    "diabetes": 6,
    "heart disease": 8,
    "high blood pressure": 6,
    "thyroid": 5,
    "no disease": 0,
    "none": 0
}

# split on " & " into disease1 / disease2, lowercase, fill missing with 'none'
df2['total_risk_score'] = df2['disease1'].map(risk_scores) + df2['disease2'].map(risk_scores)

# min-max normalise -> 0 to 1
df2['normalized_risk_score'] = (total - min_score) / (max_score - min_score)   # min=0, max=14
```

`max_score = 14` comes from the worst realistic combination (heart disease `8` + diabetes / high
BP `6`). **This exact scoring logic is re-implemented in `prediction_helper.py` at inference
time** — see Section 8.

### 4.2 Encoding

| Encoding | Columns |
|---|---|
| **Ordinal map** | `insurance_plan` → `{Bronze:1, Silver:2, Gold:3}`<br>`income_level` → `{<10L:1, 10L-25L:2, 25L-40L:3, >40L:4}` |
| **One-hot** (`drop_first=True`) | `gender`, `region`, `marital_status`, `bmi_category`, `smoking_status`, `employment_status` |

`drop_first=True` avoids the dummy-variable trap. Dropped baselines: Female, Northeast, Married,
Normal BMI, No Smoking, Freelancer.

### 4.3 Feature Selection via VIF (multicollinearity)

After scaling, Variance Inflation Factor was computed:

| Column | VIF (before) | VIF (after dropping `income_level`) |
|---|---|---|
| `income_level` | **12.45** | — dropped — |
| `income_lakhs` | **11.18** | 2.48 |
| `age` | 4.57 | 4.55 |
| `insurance_plan` | 3.58 | 3.45 |

`income_level` and `income_lakhs` encode the same information. **`income_level` was dropped**
(VIF > 10), which pulled `income_lakhs` down to a healthy 2.48. Intermediate columns
`medical_history`, `disease1`, `disease2`, `total_risk_score` were also dropped after the risk
score was computed.

> ⚠️ **Important quirk:** `income_level` is dropped from the *feature set* but is still present in
> the *fitted scaler's* `cols_to_scale`. `prediction_helper.py` works around this — see Section 8.3.

---

## 5. Why Two Models? (The Segmentation Decision)

This is the core modelling decision in the project.

### 5.1 Step 1 — one model on the full dataset (`ml_premium_prediction.ipynb`)

| Model | Train R² | Test R² | RMSE |
|---|---|---|---|
| Linear Regression | 0.9282 | 0.9281 | 2,272 |
| Ridge (α=1) | 0.9282 | 0.9281 | 2,272 |
| XGBoost (tuned) | — | **0.9809** | 1,250 |

R² of 0.98 looks excellent — but R² is the wrong lens for an insurance pricing product. What
matters is **per-customer error**, because a 20% error means a real person is over- or
undercharged.

So an **extreme error analysis** was run: `diff_pct = (predicted - actual) / actual * 100`,
flagging anything beyond ±10%.

```
Extreme errors: 4,487 / 14,973 test rows  =  29.97%
Errors beyond ±50%: ~549 customers
```

**~30% of customers would be mispriced by 10% or more.** Not shippable.

### 5.2 Step 2 — diagnosing *who* the errors belong to

The extreme-error rows were pulled back through `scaler.inverse_transform()` to recover their
original (unscaled) values, then their age distribution was plotted:

```
df_reversed.age.describe()
   mean    21.80
   std      3.17
   min     18.00
   25%     20.00
   max     ~25
```

**The errors were not spread across the population — they were concentrated almost entirely in the
18–25 age band.** The model was accurate for older customers and badly wrong for young ones.

**Why this happens:** premiums for young customers are driven by factors the dataset didn't
capture. Their premiums are low, tightly clustered, and mostly explained by variables outside the
original 13 columns. Meanwhile the older segment's premium is driven strongly by `age`,
`insurance_plan` and health features — a relationship the model *could* learn. Forcing both
populations through one set of coefficients meant the older majority dominated the fit, and the
young segment was consistently mispriced.

### 5.3 Step 3 — the split (`data_segmentation.ipynb`)

```python
df = pd.read_excel("premiums.xlsx")

df_young = df[df.Age <= 25]     # 20,096 rows  -> premiums_young.xlsx
df_rest  = df[df.Age >  25]     # 29,904 rows  -> premiums_rest.xlsx
```

**The cut point of 25 was chosen from the error diagnosis above, not arbitrarily.** The extreme
error distribution ends right around age 25. Boundary is **inclusive of 25 in the young segment**
(`Age <= 25`), so young = **18–25 inclusive**, rest = **26–72**.

**The two categories are:**

| Segment | Age range | Rows | File |
|---|---|---|---|
| **Young** | 18–25 (inclusive) | 20,096 | `premiums_young.xlsx` |
| **Rest** | 26 and above | 29,904 | `premiums_rest.xlsx` |

### 5.4 Step 3b — training each segment independently

| Notebook | Segment | Best Test R² | Extreme errors (>±10%) | Verdict |
|---|---|---|---|---|
| `ml_premium_prediction_rest.ipynb` | age > 25 | **0.9970** (XGBoost) | **29 / 8,947 = 0.32%** | ✅ Solved |
| `ml_premium_prediction_young.ipynb` | age ≤ 25 | 0.6047 (LinearReg) | **4,404 / 6,026 = 73.08%** | ❌ Still broken |

This split proved the hypothesis and sharpened the problem:

- **Segment "rest" was never the problem.** Isolated from the young noise, it went from 30% extreme
  errors to **0.32%**. Splitting alone fixed this half completely.
- **Segment "young" was a genuine data problem, not a model problem.** R² collapsed to **0.60**
  and 73% of predictions were off by 10%+. Every algorithm tried (Linear Regression, XGBoost,
  RandomizedSearchCV-tuned XGBoost) landed at ~0.60. When every model converges to the same weak
  ceiling, the features — not the algorithm — are the limit.

The notebook concludes exactly this:

> *"By comparing distributions of results_df with extreme errors dataframe we don't get much
> insights. **May be we need more features**"*

### 5.5 Why keep two models instead of merging back?

Even after the young segment was fixed (Section 6), the two models are kept separate because:

1. **Different signal, different algorithm.** The young segment is best fit by **Linear
   Regression**; the rest segment by a **tuned XGBoost**. One model cannot be both.
2. **Different feature relevance.** `genetical_risk` is the dominant driver for the young segment
   and near-irrelevant for the rest segment.
3. **No cross-segment contamination.** The majority (rest, 60% of rows) no longer drags the
   minority's coefficients.
4. **Independent scalers.** Each segment's `MinMaxScaler` is fit on its own age range
   (18–25 vs 26–72), so scaled features are meaningful within their own population rather than
   being squeezed into a shared 18–72 range.
5. **Independent retraining.** Either model can be retrained and redeployed without touching the
   other.

---

## 6. Step 4 — Fixing the Young Model with `genetical_risk`

Acting on the "we need more features" conclusion, a new feature **`genetical_risk` (integer 0–5)**
was collected and added to the young dataset → `premiums_young_with_gr.xlsx`.

**Result (`ml_premium_prediction_young_with_gr.ipynb`):**

| Metric | Young (before GR) | Young (with GR) |
|---|---|---|
| Train R² | 0.6020 | **0.9883** |
| Test R² | 0.6047 | **0.9887** |
| Extreme errors (>±10%) | 4,404 = **73.08%** | 129 = **2.14%** |

R² jumped from **0.60 → 0.99** and extreme errors fell from **73% → 2%** from a single feature.
This confirms the earlier reasoning: the young segment was never an algorithm failure, it was a
missing-information failure.

**Model selected for young:** `LinearRegression` (`best_model = model_lr`).
Tuned XGBoost scored 0.9879 — statistically tied — so the simpler, more interpretable, faster
linear model was chosen.

**Rest model retrained too (`ml_premium_prediction_rest_with_gr.ipynb`)** — for **schema
consistency**, so both models accept the identical 18-column feature vector and the app needs only
one preprocessing path:

```python
# add artificial genetical_risk column to be consistent with young model
df['Genetical_Risk'] = 0
```

**Model selected for rest:** tuned `XGBRegressor` via `RandomizedSearchCV`
(`best_params_ = {'n_estimators': 50, 'max_depth': 5, 'learning_rate': 0.1}`), CV R² **0.9971**,
extreme errors **0.32%**.

> ⚠️ **Known limitation:** the rest model was trained with `genetical_risk` hard-set to `0` for
> every row, so it has **no learned relationship** with that feature. The app still collects it for
> 26+ users, but it has no effect on their predicted premium. To make it count, real
> `genetical_risk` data for the 26+ population must be collected and `ml_premium_prediction_rest_with_gr.ipynb`
> re-run.

---

## 7. Final Models

Both models are trained on a **70/30 split** with `random_state=10`.

### Young Model — `model_young.joblib`
- **Algorithm:** `LinearRegression`
- **Segment:** `age <= 25`
- **Training rows:** 14,060 train / 6,026 test
- **Test R²:** 0.9887 · **Extreme errors:** 2.14%
- **Scaler:** `scaler_young.joblib`

### Rest Model — `model_rest.joblib`
- **Algorithm:** `XGBRegressor(n_estimators=50, max_depth=5, learning_rate=0.1)`
- **Segment:** `age > 25`
- **Training rows:** 20,875 train / 8,947 test
- **Test R²:** 0.9971 · **Extreme errors:** 0.32%
- **Scaler:** `scaler_rest.joblib`

### The 18-feature vector (identical for both models, order matters)

```python
['age', 'number_of_dependants', 'income_lakhs', 'insurance_plan', 'genetical_risk',
 'normalized_risk_score', 'gender_Male', 'region_Northwest', 'region_Southeast',
 'region_Southwest', 'marital_status_Unmarried', 'bmi_category_Obesity',
 'bmi_category_Overweight', 'bmi_category_Underweight', 'smoking_status_Occasional',
 'smoking_status_Regular', 'employment_status_Salaried', 'employment_status_Self-Employed']
```

### Artifact export

```python
from joblib import dump

dump(best_model, "artifacts/model_young.joblib")

scaler_with_cols = {
    'scaler': scaler,               # the fitted MinMaxScaler
    'cols_to_scale': cols_to_scale  # the exact column list it was fit on
}
dump(scaler_with_cols, "artifacts/scaler_young.joblib")
```

The scaler is saved **as a dict bundled with its column list**, not bare. This guarantees inference
scales exactly the columns training scaled, in the same order — the single most common source of
train/serve skew.

---

## 8. Connecting the Model for Prediction

All inference lives in [`app/prediction_helper.py`](app/prediction_helper.py). It is the bridge
between raw user input and the two trained models.

### 8.1 Artifacts loaded once at import

```python
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")

model_young  = joblib.load(os.path.join(ARTIFACTS_DIR, "model_young.joblib"))
model_rest   = joblib.load(os.path.join(ARTIFACTS_DIR, "model_rest.joblib"))
scaler_young = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler_young.joblib"))
scaler_rest  = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler_rest.joblib"))
```

Loaded at module level, so the four artifacts are deserialised **once per process**, not once per
prediction. Paths are resolved relative to the file, so the app runs from any working directory.

### 8.2 Full prediction flow

```
 user input dict
        │
        ▼
 predict(input_dict)
        │
        ├──► preprocess_input(input_dict)
        │        │
        │        ├─ 1. build zero-filled DataFrame with the 18 expected columns
        │        ├─ 2. manually one-hot encode categoricals (mirrors get_dummies)
        │        ├─ 3. ordinal-encode insurance_plan {Bronze:1, Silver:2, Gold:3}
        │        ├─ 4. calculate_normalized_risk(medical_history)  -> 0..1
        │        └─ 5. handle_scaling(age, df)
        │                 │
        │                 └─► age <= 25 ? scaler_young : scaler_rest      ◄── ROUTE #1
        │
        └──► age <= 25 ? model_young.predict() : model_rest.predict()     ◄── ROUTE #2
                    │
                    ▼
              int(prediction[0])   ->   ₹ premium
```

### 8.3 The three key inference steps

**a) Rebuilding the feature vector by hand**

Training used `pd.get_dummies()`; inference cannot, because a single input row doesn't contain all
categories. Instead a zero-filled DataFrame with the exact 18 training columns is created and the
relevant flags are set to `1`:

```python
df = pd.DataFrame(0, columns=expected_columns, index=[0])

for key, value in input_dict.items():
    if key == 'Gender' and value == 'Male':
        df['gender_Male'] = 1
    elif key == 'BMI Category':
        if value == 'Obesity':    df['bmi_category_Obesity'] = 1
        elif value == 'Overweight': df['bmi_category_Overweight'] = 1
        ...
```

Because the frame starts at zero, the dropped baseline categories (Female, Northeast, Married,
Normal BMI, No Smoking, Freelancer) are represented correctly by all-zeros — exactly as
`drop_first=True` produced during training.

**b) Re-implementing the risk score**

`calculate_normalized_risk()` reproduces the notebook's feature engineering, with the same
dictionary and the same `max_score = 14` / `min_score = 0` hard-coded so a fresh single input
normalises to the identical scale used in training:

```python
diseases = medical_history.lower().split(" & ")
total_risk_score = sum(risk_scores.get(d, 0) for d in diseases)
normalized_risk_score = (total_risk_score - 0) / (14 - 0)
```

**c) Age-based routing + the `income_level` workaround**

```python
def handle_scaling(age, df):
    scaler_object = scaler_young if age <= 25 else scaler_rest     # pick the segment's scaler

    cols_to_scale = scaler_object['cols_to_scale']
    scaler        = scaler_object['scaler']

    df['income_level'] = None          # scaler was fit on 6 cols incl. income_level
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    df.drop('income_level', axis='columns', inplace=True)   # not a model feature — drop again

    return df
```

`income_level` was dropped as a *feature* (VIF > 10) **after** the scaler had already been fit on
it. A `MinMaxScaler` requires the same column count it was fit with, so a dummy `income_level`
column is temporarily added, then dropped before the frame reaches the model. It never influences
the prediction.

**d) The routing decision**

```python
def predict(input_dict):
    input_df = preprocess_input(input_dict)

    if input_dict['Age'] <= 25:
        prediction = model_young.predict(input_df)    # LinearRegression
    else:
        prediction = model_rest.predict(input_df)     # XGBRegressor

    return int(prediction[0])
```

**The same `age <= 25` boundary appears in three places and must stay in sync:**

| Location | Purpose |
|---|---|
| `data_segmentation.ipynb` → `df[df.Age <= 25]` | Which rows train which model |
| `prediction_helper.handle_scaling()` | Which scaler transforms the input |
| `prediction_helper.predict()` | Which model produces the prediction |

If the segment boundary ever changes, all three must change together — otherwise input would be
scaled with one segment's scaler and scored by the other segment's model.

### 8.4 Calling it

```python
from prediction_helper import predict

input_dict = {
    'Age': 22,
    'Number of Dependants': 1,
    'Income in Lakhs': 12,
    'Genetical Risk': 3,
    'Insurance Plan': 'Silver',
    'Employment Status': 'Salaried',
    'Gender': 'Male',
    'Marital Status': 'Unmarried',
    'BMI Category': 'Normal',
    'Smoking Status': 'No Smoking',
    'Region': 'Northwest',
    'Medical History': 'Diabetes'
}

premium = predict(input_dict)   # -> int, e.g. 9243
```

Dictionary keys are **case- and space-sensitive** — they are matched literally inside
`preprocess_input()`. `input_dict['Medical History']` and `input_dict['Age']` are accessed directly
and are **required**; the rest fall back to their zero/baseline defaults if absent.

---

## 9. Reproducing / Retraining

**Dependencies:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `statsmodels`, `matplotlib`,
`seaborn`, `joblib`, `openpyxl` (for `.xlsx`).

**Order of execution:**

```
1. ml_premium_prediction.ipynb                 # baseline + extreme error diagnosis
2. data_segmentation.ipynb                     # produces premiums_young.xlsx / premiums_rest.xlsx
3. ml_premium_prediction_young.ipynb           # (diagnostic — shows the young segment failing)
   ml_premium_prediction_rest.ipynb            # (diagnostic — shows the rest segment solved)
4. ml_premium_prediction_young_with_gr.ipynb   # FINAL -> artifacts/model_young.joblib  + scaler_young.joblib
   ml_premium_prediction_rest_with_gr.ipynb    # FINAL -> artifacts/model_rest.joblib   + scaler_rest.joblib
```

Only step 4 needs re-running to refresh production artifacts. Steps 1 and 3 are kept as the
documented evidence trail for why the segmentation exists.

Notebooks write to a relative `artifacts/` directory — run them from a location where that
resolves to `app/artifacts/`, or copy the four `.joblib` files there afterwards.

**Retraining checklist:**
- Keep `random_state=10` on the split for comparable metrics.
- Keep `cols_to_scale` and the 18-column order unchanged, or update `expected_columns` in
  `prediction_helper.py` to match.
- Always re-export the scaler alongside the model — a model and a scaler from different runs
  will produce silently wrong predictions.
- Re-check the **extreme error rate**, not just R². R² of 0.98 hid a 30% mispricing rate in the
  very first model.

---

## 10. Results Summary

| Stage | Model | Test R² | Extreme errors (>±10%) |
|---|---|---|---|
| Baseline — full dataset | XGBoost (tuned) | 0.9809 | **29.97%** ❌ |
| Split — rest (26+) | XGBoost (tuned) | 0.9970 | **0.32%** ✅ |
| Split — young (18–25) | LinearRegression | 0.6047 | **73.08%** ❌ |
| Young + `genetical_risk` | LinearRegression | **0.9887** | **2.14%** ✅ |
| Rest + `genetical_risk` (final) | XGBoost (tuned) | **0.9971** | **0.32%** ✅ |

**Headline:** overall mispricing rate went from **~30% of customers → ~1%**, through two changes —
**segmenting the population by age at 25**, and **adding the `genetical_risk` feature to the young
segment.**

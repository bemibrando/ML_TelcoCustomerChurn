# KPI — Metrics Framework for Machine Learning Experimentation

## Goal

This document defines the technical metrics framework used when experimenting with predictive models, focused on imbalanced classification problems (e.g. churn). The goal is to keep experiments comparable, traceable in MLflow, and aligned between statistical performance and business impact.

---

## 1. Primary Metrics (Model Selection)

The primary metrics are the main reference when comparing models during experimentation.

## 1.1 PR AUC (Precision-Recall Area Under Curve)

### Definition

The area under the Precision x Recall curve across thresholds.

### What it captures

* The model's ability to find the positive class while keeping positive predictions accurate.
* The quality of the ranking of the cases most likely to churn.
* The trade-off between coverage and operational waste.

### Business relevance

In retention campaigns, false positives cost money. PR AUC matters especially on imbalanced data, because it penalises models that catch churners with low precision.

### Guideline

Main technical KPI for datasets where churn is the minority class.

---

## 1.2 ROC AUC (Receiver Operating Characteristic Area Under Curve)

### Definition

The area under the TPR x FPR curve across thresholds.

### What it captures

* Overall ability to separate churners from non-churners.
* The probability of ranking a churner above a non-churner.

### Business relevance

Useful to compare the overall discriminative power of models. Complements PR AUC.

### Guideline

Second primary technical KPI, for benchmarking algorithms.

---

## 2. Secondary Metrics (Threshold / Operations)

These metrics are used for extra interpretation, threshold tuning and operational analysis.

## 2.1 Recall

### Definition

Share of actual churners that were correctly identified.

### What it captures

* Campaign coverage.
* How many at-risk customers were found.

### Business relevance

Low recall means lost retention opportunities.

---

## 2.2 F1-Score

### Definition

Harmonic mean of precision and recall.

### What it captures

* Balance between coverage and accuracy.
* Performance at the current threshold.

### Business relevance

Useful when balancing the cost of contacting customers against catching churners.

---

## 2.3 Fit Time

### Definition

Model training time.

### What it captures

* Compute cost.
* Experimentation efficiency.
* Operational scalability.

### Business relevance

A marginally better model that is much slower may not pay off operationally.

---

## 2.4 Score Time / Predict Time

### Definition

Time needed to generate predictions.

### What it captures

* Inference latency.
* Feasibility of batch or real-time scoring.

### Business relevance

Matters for short operational windows and online applications.

---

## 3. Visual and Diagnostic Metrics

These analyses should be generated and logged as MLflow artifacts for every relevant experiment.

## 3.1 ROC Curve

* Sensitivity vs. false-positive rate.
* Overall discrimination diagnostic.

## 3.2 Precision-Recall Curve

* More informative on imbalanced classes.
* Evaluates performance on the churn class.

## 3.3 Learning Curves

* Training vs. validation performance by sample size.
* Underfitting / overfitting diagnostic.

## 3.4 Validation Curves

* Sensitivity of performance to hyperparameters.
* Supports controlled tuning.

## 3.5 Feature Importance

* Main drivers of the model.
* Interpretability and business support.
* Native (trees) or via permutation importance / SHAP.

---

## 4. Decision Hierarchy During Experimentation

## Phase 1 — Model screening

1. PR AUC
2. ROC AUC
3. Fit time

## Phase 2 — Operational tuning

1. Recall
2. F1-score
3. Precision at specific thresholds

## Phase 3 — Interpretation and robustness

1. Diagnostic curves
2. Importances
3. Stability checks

---

## 5. MLflow Logging

Each experiment should log:

### Metrics

* pr_auc
* roc_auc
* recall
* f1_score
* fit_time
* score_time

### Params

* algorithm
* hyperparameters
* enabled features
* dataset version

### Artifacts

* roc_curve.png
* pr_curve.png
* learning_curve.png
* validation_curve.png
* feature_importance.png
* confusion_matrix.png

---

## 6. Final Guideline

During experimentation, prioritise threshold-independent metrics (PR AUC / ROC AUC). For the operational decision, add threshold-dependent metrics (recall, F1, precision) and then economic metrics (ROI, revenue saved, churn avoided).

---

## 7. Economic Metrics

This section defines the economic metrics used to evaluate retention campaigns driven by the model's predictions. The goal is to translate the confusion matrix into financial impact, separating recovered value, lost value, operational cost, waste on false positives and return on investment.

### 7.1 Assumptions

The definitions below assume that:

* the campaign contacts every customer predicted as churn;
* `TP + FP` is the total number of contacted customers;
* `p_i` is the predicted churn probability of customer `i`;
* `CLTV_i` is the value of customer `i`;
* the campaign's retention rate is the expected share of contacted churners who are actually retained;
* the campaign's operational cost is modelled as a **cost per contact**;
* the base scenario uses `activation_cost = 50` and `retention_rate = 0.10`.

### 7.2 Recoverable Value at Risk

**Definition**

Financial value at risk within the churners the model correctly identified.

**Formula**

`VR = Σ (p_i x CLTV_i), for i in TP`

**Interpretation**

The amount that could be recovered among the customers the model chose to contact who really belong to the churn class.

### 7.3 Expected Recovered Value

**Definition**

Expected value recovered by the campaign once the retention rate is taken into account.

**Formula**

`Vrec = VR x retention_rate`

**Interpretation**

Not every contacted churner is saved. The expected recovered value is only the share of the value at risk that the campaign keeps, on average.

### 7.4 Lost Value

**Definition**

Expected value lost on real churners left out of the campaign because of model errors.

**Formula**

`VP = Σ (p_i x CLTV_i), for i in FN`

**Interpretation**

The missed opportunity caused by false negatives: customers who would churn but were not contacted because the model classified them as non-churn.

### 7.5 Cost per Contact

**Definition**

Unit cost assumed to reach one customer in the retention campaign.

**Formula**

`CMCA = activation_cost`

**Interpretation**

The average cost per contacted customer is no longer a share of a fixed budget: it is a constant operational cost per contact.

### 7.6 Total Campaign Cost

**Definition**

Total investment needed to run the campaign at the analysed threshold.

**Formula**

`total_campaign_cost = (TP + FP) x activation_cost`

**Interpretation**

The more customers the model decides to contact, the higher the total campaign cost. This makes the economic trade-off between coverage and operational waste explicit.

### 7.7 Value Wasted on False Positives

**Definition**

The part of the campaign investment spent on customers contacted unnecessarily.

**Formula**

`VD = FP x activation_cost`

**Interpretation**

Measures the operational waste caused by false positives: customers who received retention effort but would not have churned anyway.

### 7.8 Net Economic Impact

**Definition**

Economic balance of the strategy, considering recovered value, lost value and total contact cost.

**Formula**

`IEL = Vrec - VP - total_campaign_cost`

**Interpretation**

Shows whether the contact policy induced by the model protects enough value to make up for both the missed churners and the operational cost of the campaign.

### 7.9 Campaign ROI

**Definition**

Return on the total campaign investment, considering recovered value, the loss from false negatives and the total contact cost.

**Formula**

`ROI = (Vrec - VP - total_campaign_cost) / total_campaign_cost`

**Interpretation**

ROI answers whether, after paying the full cost of contacting the customers predicted as churn, the model-driven strategy still produces a positive financial return.

### 7.10 Role of Each Confusion-Matrix Cell

* `TP`: hold the recoverable value and feed `VR` and `Vrec`.
* `FP`: increase the total campaign cost and feed `VD`.
* `FN`: are missed opportunities and feed `VP`.
* `TN`: produce neither recovery nor direct cost in the current formulation.

### 7.11 Recommended Use in the Final Model Notebook

In the MVP model consolidation notebook, we recommend:

* comparing models on the holdout using `Vrec`, `VP`, `VD`, `IEL`, `ROI` and `total_campaign_cost`;
* analysing the effect of the default threshold (`0.5`) versus the optimised threshold;
* testing how sensitive the economic result is to different retention-rate and cost-per-contact assumptions.

> The metric abbreviations (`VR`, `Vrec`, `VP`, `VD`, `IEL`, `CMCA`) are kept as in the code
> (`src/utils/exp.py::compute_campaign_economics`) so the docs and the logged metrics match.

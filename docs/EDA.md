# EDA - The Churn Story

## Goal

This document consolidates the exploratory analysis done in [`notebooks/01_exploratory_data_analysis.ipynb`](../notebooks/01_exploratory_data_analysis.ipynb) and turns the notebook outputs into a decision-oriented business reading.

The EDA set out to answer three questions:

1. Where is churn most concentrated?
2. Which variables carry real predictive signal?
3. Which hypotheses are worth turning into feature engineering in the next step?

## Executive Summary

The main story in the dataset is clear: churn is not random. It concentrates in new customers on flexible contracts, with fiber internet, less support coverage and more payment friction.

The shape of the problem suggests a risk funnel:

1. The customer has a short tenure.
2. Stays on a `Month-to-month` contract.
3. Uses `Fiber optic`, which churns far above average.
4. Does not subscribe to protection layers such as `Online Security` and `Tech Support`.
5. Pays by `Electronic check`, with no automation.

When these appear together, churn risk grows substantially. At the other end, long-tenured customers on long contracts, with automatic payment and support services, form the most stable group.

## Data and Data Quality

### Overview

- `7,043` rows and `33` columns.
- Only `Churn Reason` has relevant structural missingness: `73.46%`.
- After treatment, `Total Charges` became `float` with `7,032` non-null values, so `11` records are missing in this variable.
- There are no duplicated rows.

### Quality reading

- `Country` and `State` are constant across the whole dataset (`United States` and `California`), so they do not discriminate anything for the model.
- `City` has `1,129` categories, confirming high cardinality.
- `Zip Code`, `Latitude`, `Longitude` and `Lat Long` are also high-cardinality and behave more like geographic identifiers than good raw features.
- `Churn Reason` is post-event and cannot be used by the predictive model.
- `Churn Score` and `CLTV` need care, as they may carry derived information and cause leakage.

## Variable Groups in the Notebook

The notebook organised the variables into the following groups.

### Geographic variables

- `Country`
- `State`
- `City`
- `Zip Code`
- `Latitude`
- `Longitude`
- `Lat Long`

### Demographic variables

- `Gender`
- `Senior Citizen`
- `Partner`
- `Dependents`

### Customer-relationship variables

- `Tenure Months`
- `Contract`
- `Paperless Billing`
- `Payment Method`

### Subscribed-service variables

- `Phone Service`
- `Multiple Lines`
- `Internet Service`
- `Online Security`
- `Online Backup`
- `Device Protection`
- `Tech Support`
- `Streaming TV`
- `Streaming Movies`

### Financial variables

- `Monthly Charges`
- `Total Charges`

### Derived variables / scores

- `Churn Score`
- `CLTV`

### Churn-related and post-event variables

- `Churn Label`
- `Churn Value`
- `Churn Reason`

### Technical / identification variables

- `CustomerID`
- `Count`

### Subset used in the bivariate analyses

After the initial cleaning, the notebook worked mainly with:

- Numeric: `Tenure Months`, `Monthly Charges`, `Total Charges`, `Churn Value`, `Churn Score`, `CLTV`
- Categorical: `City`, `Gender`, `Senior Citizen`, `Partner`, `Dependents`, `Phone Service`, `Multiple Lines`, `Internet Service`, `Online Security`, `Online Backup`, `Device Protection`, `Tech Support`, `Streaming TV`, `Streaming Movies`, `Contract`, `Paperless Billing`, `Payment Method`

## The Story Behind the Analyses

### 1. Geographic variables

Country/state does not explain churn, because the whole dataset sits in the same place: `United States` and `California`.

The geographic signal shows up in `City`, but raw `City` is not usable for direct modelling:

- `City` has `1,129` categories.
- The regional grouping in the notebook showed different churn rates:
  - `socal`: `29.89%`
  - `central`: `27.78%`
  - `norcal`: `26.99%`
  - `other`: `26.18%`

Among the highest-volume cities, churn rates were high in `San Diego` (`33.3%`), `Glendale` (`32.5%`), `Pasadena` (`30.0%`), `San Francisco` (`29.8%`) and `Los Angeles` (`29.5%`).

**Conclusion:** there is a geographic signal, but it needs regularisation via clustering, frequency or target encoding. `City` should not be used raw.

### 2. Demographic and family variables

The bivariate analyses showed little difference between men and women:

- `Female`: `26.92%`
- `Male`: `26.16%`

Family-structure variables, however, show a strong signal:

- `Senior Citizen = Yes`: `41.68%`
- `Senior Citizen = No`: `23.61%`
- `Partner = No`: `32.96%`
- `Partner = Yes`: `19.66%`
- `Dependents = No`: `32.55%`
- `Dependents = Yes`: `6.52%`

**Conclusion:** `Gender` is likely to have low predictive value. `Dependents`, `Partner` and, to a lesser extent, `Senior Citizen` help capture how stable the customer's relationship with the operator is.

### 3. Service types

This is where one of the strongest signals in the dataset appears.

#### Internet and protection services

- `Internet Service = Fiber optic`: `41.89%`
- `Internet Service = DSL`: `18.96%`
- `Internet Service = No`: `7.40%`

- `Online Security = No`: `41.77%`
- `Online Security = Yes`: `14.61%`

- `Tech Support = No`: `41.64%`
- `Tech Support = Yes`: `15.17%`

- `Online Backup = No`: `39.93%`
- `Online Backup = Yes`: `21.53%`

- `Device Protection = No`: `39.13%`
- `Device Protection = Yes`: `22.50%`

#### Consumption and phone services

- `Phone Service` barely changes churn: `26.71%` vs `24.93%`
- `Multiple Lines` changes it a little: `28.61%` for `Yes` vs `25.04%` for `No`
- `Streaming TV` and `Streaming Movies` show a difference, but much smaller than the support variables

**Conclusion:** churn is far more associated with missing protection and support layers than with entertainment or phone services. This supports the hypothesis that the problem mixes price sensitivity with service experience.

### 4. Financial variables

#### Contract and billing

Contract type is one of the main churn separators:

- `Month-to-month`: `42.71%`
- `One year`: `11.27%`
- `Two year`: `2.83%`

Payment method also makes a relevant difference:

- `Electronic check`: `45.29%`
- `Mailed check`: `19.11%`
- `Bank transfer (automatic)`: `16.71%`
- `Credit card (automatic)`: `15.24%`

And paperless billing also signals risk:

- `Paperless Billing = Yes`: `33.57%`
- `Paperless Billing = No`: `16.33%`

**Conclusion:** churn is much higher when the customer can leave easily, has little payment automation and a low switching cost. `Contract` and `Payment Method` are natural candidates for strong features.

#### Revenue and monetisation

The notebook's charts and boxplots point to two main readings:

- `Monthly Charges` is positively related to churn, but not linearly.
- `Tenure Months` acts as a protective variable: the longer a customer stays, the lower the risk tends to be.

The descriptive output supports this:

- `Tenure Months`: median `29`, maximum `72`
- `Monthly Charges`: median `70.35`
- `Total Charges`: median `1,397.48`

**Conclusion:** the relationship between price and churn depends on the customer's stage. A high price weighs more on recent customers than on mature ones.

### 5. CLTV, Churn Score and churn reasons

#### CLTV

`CLTV` has high cardinality (`3,438` unique values) and strong multicollinearity with other numeric variables. Since the project does not use `CLTV` as a model feature, it should stay out of the main predictive pipeline and be treated as business metadata.

#### Churn Score

`Churn Score` also showed high cardinality (`85` unique values) and was among the numeric variables with high VIF. It may carry useful signal, but must be treated as a controlled experiment, never as an "automatic" baseline feature.

#### Churn reasons

The most frequent churn reasons support the business story:

- Competition accounted for about `33.2%` of cases, adding up:
  - `Competitor offered higher download speeds`
  - `Competitor offered more data`
  - `Competitor made better offer`
  - `Competitor had better devices`
- Support and service problems accounted for about `19.6%`, adding up:
  - `Attitude of support person`
  - `Attitude of service provider`
  - `Poor expertise of phone support`
  - `Poor expertise of online support`

**Conclusion:** churn seems to come from a combination of competitive pressure, perceived value and support experience.

## Reading the Notebook's Tests

### Chi-square + Cramér's V

The association test for categorical variables was one of the most consistent outputs of the notebook.

The variables most strongly associated with churn were:

- `City`: `Cramer_V = 0.4185`
- `Contract`: `0.4101`
- `Online Security`: `0.3474`
- `Tech Support`: `0.3429`
- `Internet Service`: `0.3225`
- `Payment Method`: `0.3034`

At the other end:

- `Phone Service`: not significant (`p = 0.3388`)
- `Gender`: not significant (`p = 0.4866`)
- `Multiple Lines`: significant but very weak (`Cramer_V = 0.0401`)

**Conclusion:** the core of churn lies in contract, internet, support, payment and geography. `Gender` and `Phone Service` can be treated as low priority.

### Pairplot and correlation matrix

Visually, the charts reinforced three patterns:

- `Tenure Months` is inversely related to churn.
- `Monthly Charges` places churners at a higher billing level.
- `Total Charges` mixes the effect of tenure and accumulated spend, so it should not be read in isolation.

**Conclusion:** the problem has signal, but it does not look purely linear. Interactions and monotonic transformations should help.

### VIF - multicollinearity

The highest VIFs were:

- `Total Charges`: `14.74`
- `Tenure Months`: `13.75`
- `Monthly Charges`: `13.68`
- `CLTV`: `11.51`
- `Churn Score`: `11.32`

**Conclusion:** the numeric variables are highly redundant. This favours regularisation, feature selection and transformed versions over simply stacking everything into the model.

### Information Value (IV)

After the `IV` formula in the `IVAnalysis` class was fixed, the results became consistent with the notebook's other tests. The earlier bug was the sign of `IV` under the `good_over_bad` convention, which flipped the aggregated values and made almost everything look `Useless`.

With the corrected calculation, `IV` confirms the same core variables already identified by churn rate, chi-square and the decision tree:

- `City`: `2.253`
- `Contract`: `1.239`
- `Online Security`: `0.718`
- `Tech Support`: `0.700`
- `Internet Service`: `0.618`
- `Online Backup`: `0.529`
- `Device Protection`: `0.500`
- `Dependents`: `0.459`
- `Payment Method`: `0.457`

At the bottom of the list, the values still point to little predictive use:

- `Multiple Lines`: `0.008`
- `Phone Service`: `0.001`
- `Gender`: about `0.000`

**Conclusion:** `IV` is useful again as complementary evidence for prioritisation. It still should not be read alone. `City` in particular needs care: its very high value is consistent with real signal, but it can also be inflated by extreme cardinality and rare categories. The right reading is that geography matters, but it has to enter the model in a regularised form.

### Decision tree for exploratory importance

The highest importances were:

1. `Tenure Months` - `0.3719`
2. `Internet Service_Fiber optic` - `0.2903`
3. `Dependents_Yes` - `0.0854`
4. `Monthly Charges` - `0.0409`
5. `Total Charges` - `0.0408`
6. `Contract_Two year` - `0.0224`
7. `Payment Method_Electronic check` - `0.0222`

The notebook itself summarised the drivers as:

- Tier 1: `Tenure Months`, `Contract`, `Internet Service`, `Online Security`, `Tech Support`
- Tier 2: `Dependents`, `Payment Method`, `Online Backup`, `Device Protection`
- Tier 3: `Monthly Charges`, `Paperless Billing`, `Partner`, `Senior Citizen`
- Tier 4: `Gender`, `Phone Service`, `Multiple Lines`

**Conclusion:** the tree confirms the EDA story and helps order the feature backlog.

## Main Conclusions

- The current churn rate in the dataset is `26.54%`.
- Churn risk decreases over time; new customers are the most fragile.
- `Contract` is one of the strongest variables: long contracts cut churn drastically.
- `Fiber optic` is strongly associated with churn, especially when the customer has no protection or support services.
- `Payment Method` clearly separates risk groups, mainly `Electronic check`.
- `Dependents` and `Partner` act as proxies for relationship stability.
- `Gender` and `Phone Service` have low explanatory value and can be low priority.
- With the corrected `IV`, `Contract`, `Online Security`, `Tech Support`, `Internet Service`, `Payment Method` and `Dependents` get extra statistical support.
- `City` carries signal but needs treatment because of its high cardinality.
- `CLTV` should not be a model feature in this flow; its role is economic, not predictive.
- `Churn Score` can be tested in a controlled ablation, because of the leakage risk.
- There is significant multicollinearity among the numeric variables, so selection and transformation must be part of the next phase.

## Hypotheses to Test in Feature Engineering

1. The effect of `Tenure Months` is non-linear, so binning and log transforms should beat the raw variable alone.
2. The risk of `Fiber optic` grows when protection layers such as `Online Security`, `Tech Support`, `Online Backup` and `Device Protection` are missing.
3. `Month-to-month` + `Electronic check` together is a much stronger churn profile than either variable alone.
4. Family signals such as `Partner` and `Dependents` may be better captured by a synthetic household-stability feature.
5. Customers do not cancel just because of a high price; they cancel when a high price shows up early in their journey, so interactions between `Monthly Charges` and `Tenure Months` should help.
6. The geographic signal exists but needs regularisation; a city encoding should work better than raw one-hot.
7. Support services should bring more gain than entertainment services, so protection-focused scores should be more useful than general consumption scores.
8. Combinations of contractual and operational friction, such as `Month-to-month` + `Electronic check` or `Paperless Billing` + `Electronic check`, should capture stronger risk than each column alone.
9. The very high `IV` of `City` suggests testing not only a continuous encoding but also geographic risk bands, to reduce sensitivity to rare categories.
10. `Churn Score` may raise apparent performance, possibly artificially; it must be tested in a round separate from the baseline.

## Candidate Features for the Next Phase

A consolidated list of about 15 features suggested for experimentation. With the corrected `IV`, the prioritisation below leans on the variables that now look strong consistently across several tests. `high_risk_high_value` was left out because it depends on `CLTV`, and `CLTV` is not part of the predictive set in this flow.

| Feature | Status | EDA rationale | Note |
| --- | --- | --- | --- |
| `contract_ordinal` | Already planned | `Contract` is very strong in churn rate, tree, chi-square and IV | Current mapping: `Month-to-month=2`, `One year=1`, `Two year=0` |
| `tenure_group_ordinal` | Already planned | Risk falls over time and the relationship is monotonic | Current mapping: `new=2`, `mid=1`, `loyal=0` |
| `tenure_log` | Already planned | Captures the non-linearity of tenure | Good candidate for linear models |
| `city_target_rate` | Already planned | `City` is very strong in IV again, but needs regularisation | Do it inside the pipeline to avoid leakage |
| `city_region_cluster` | New | The `socal/norcal/central/other` grouping showed churn differences | A more interpretable alternative to target encoding |
| `city_risk_band` | New | The high IV of `City` suggests testing more stable geographic risk bands | E.g. top/mid/low-risk cities learned on training |
| `digital_protection_score` | Already planned | `Online Security`, `Tech Support`, `Online Backup` and `Device Protection` are strong in IV | Prefer a protection-focused score over an entertainment one |
| `support_gap_count` | New | The number of missing protections may capture accumulated risk | Count how many of `Security`, `Support`, `Backup`, `Protection` are `No` |
| `fiber_no_support_flag` | Already planned | Fiber without support is a critical combination | Strong interaction candidate |
| `family_stability_flag` | Already planned | `Partner` and `Dependents` signal greater stability | Simple and interpretable |
| `payment_automatic_flag` | New | Automatic payments have lower churn | `Bank transfer` or `Credit card` |
| `electronic_check_flag` | New | `Electronic check` has the highest churn rate and relevant IV within `Payment Method` | May beat keeping only the raw one-hot |
| `paperless_echeck_flag` | New | Combines digital billing with manual payment, a more volatile profile | Looks like an operational-friction interaction |
| `price_pressure_ratio` | New | Price weighs more early in the journey | Example: `Monthly Charges / (Tenure Months + 1)` |

## Final Direction for the FE Phase

If the backlog needs prioritising, the order suggested by the EDA is:

1. Tenure and contract features.
2. Protection and support features.
3. Payment features.
4. Family-stability features.
5. Regularised geographic features.
6. Experimental features with leakage risk, such as `Churn Score`, only in a controlled ablation.

In practice, the best next step is not to add dozens of new variables at once, but to build themed test blocks and measure the incremental gain of each feature family.

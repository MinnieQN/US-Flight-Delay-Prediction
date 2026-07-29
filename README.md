# Flight Delay Prediction with PySpark

Predicting U.S. flight departure delays (>15 minutes) on 5.6M+ flight records using a distributed machine learning pipeline built entirely in PySpark.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USERNAME/REPO/blob/main/Flight_Delay_Prediction.ipynb)

---

## Overview

This project investigates the key drivers behind airline flight delays in the United States and builds models to predict whether a flight will depart 15+ minutes late (`DEP_DEL15`). Because the dataset contains millions of records, the entire pipeline — cleaning, EDA, feature engineering, and model training — runs on Apache Spark so that all data can be processed in parallel rather than working from a downsampled subset.

**Key challenge:** the target is imbalanced (18.9% delayed vs. 81.1% on-time), which makes accuracy a misleading metric and biases models toward the majority class.

## Dataset

[2019 Airline Delays w/ Weather and Airport Detail](https://www.kaggle.com/datasets/threnjen/2019-airline-delays-and-cancellations) (Kaggle)

- ~5.58M flight records after cleaning
- Features spanning airline operations (carrier, concurrent flights, monthly volumes), aircraft characteristics (seats, plane age, segment number), weather (precipitation, snow, snow depth, temperature, wind), and staffing ratios

## Tech Stack

`Python` · `PySpark` · `Spark SQL` · `Spark MLlib` · `Matplotlib` · Google Colab

## Pipeline

| Stage | What it does |
|---|---|
| **Data loading** | Kaggle API → Spark DataFrame; joins the airports list to derive origin state |
| **Cleaning** | Deduplication, missing-value handling, rescaling staffing ratios, removing invalid values |
| **Partitioning** | Profiles rows-per-partition, repartitions, and enables Adaptive Query Execution to prevent skewed tasks from bottlenecking training |
| **EDA** | Distributed aggregations for delay rates by month, day, hour, carrier, and region; correlation matrix |
| **Feature engineering** | Time-of-day bucketing, month-name categoricals, airport→region grouping, one-hot encoding, standardization, PCA |
| **Imbalance handling** | Inverse-frequency class weighting (keeps all rows — no downsampling) |
| **Modeling** | Logistic Regression baseline, Random Forest, Gradient Boosted Trees, tuned on recall of the delayed class |

## Results

| Model | Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| **Random Forest** | **0.715** | 0.248 | 0.368 | 0.643 | 0.536 |
| **Gradient Boosted Trees** | 0.660 | **0.258** | **0.371** | **0.653** | **0.577** |
| Logistic Regression (baseline) | 0.654 | 0.249 | 0.361 | 0.631 | 0.562 |

Recall on delayed flights improved from **0.654** (Logistic Regression baseline) to **0.715** (Random Forest) — a gain of **6.0 percentage points**.

Models are evaluated primarily on **recall of the delayed class** rather than accuracy: predicting "on-time" for every flight would yield 81.1% accuracy while catching zero delays.

## Key Findings

- **Time of day is the strongest driver.** Delay rates climb from ~7% for overnight departures to ~28% in the early evening, consistent with delays cascading through an aircraft's daily schedule.
- **Seasonality is non-uniform.** June (24.3%) and February (22.0%) are worst; September (13.5%) is best — aligning with summer travel peaks and winter storms.
- **Carrier matters substantially.** Delay rates range from ~9% (Hawaiian) to ~26% (Frontier), a near-threefold spread.
- **Linear correlations understate feature value.** All numeric features correlate weakly with the target (max 0.119), but the relationships are non-linear — tree ensembles extract signal that a linear model cannot.
- **Trade-off between models.** Random Forest catches the most delays; Gradient Boosted Trees ranks at-risk flights more reliably (best ROC-AUC, precision, and F1).

## Running the Notebook

1. Open the notebook in Google Colab (badge above) or locally with Jupyter.
2. Obtain a Kaggle API token (`kaggle.json`) from your [Kaggle account settings](https://www.kaggle.com/settings).
3. Place `kaggle.json` in your Google Drive (the notebook mounts Drive and copies it to `~/.kaggle/`).
4. Run all cells. PySpark installs automatically in the first cell.

> **Note:** `kaggle.json` and dataset CSVs are excluded via `.gitignore` — supply your own credentials.

## Limitations & Future Work

All three models cluster within a narrow band (precision ~0.25, ROC-AUC 0.63–0.65), suggesting the ceiling is set by the available features rather than the algorithms. The dataset describes the *conditions* around a flight but not the *state of the operation* that day.

Future directions:

- Add upstream-delay features (whether the same aircraft's previous flight arrived late) to capture cascading effects directly, since `SEGMENT_NUMBER` only proxies for this
- Regroup airports by congestion level or hub status instead of geographic region, which washed out airport-level variation
- Tune the classification threshold explicitly to move along the precision-recall trade-off rather than leaving it to class weights

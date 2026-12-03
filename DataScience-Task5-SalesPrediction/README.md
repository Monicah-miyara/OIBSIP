# 📈 Sales Prediction Using Python
**OIBSIP · Data Science Track · Task 5**

Predict product **Sales** from advertising spend on **TV, Radio and Newspaper**, and identify which channel matters most.

## Tech stack
Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter Notebook

## Dataset
The classic *Advertising* dataset (200 markets; spend in $ thousands, sales in thousand units). Stored in `data/Advertising.csv`. No missing values or duplicates.

## What the notebook does
1. EDA: null check, descriptive statistics, **pairplot**, individual **scatter plots** (Sales vs TV / Radio / Newspaper), **correlation heatmap**.
2. 80/20 train/test split.
3. **Linear Regression** baseline, plus **Polynomial Regression (degree 2)** and **Random Forest**.
4. Evaluate with MAE, RMSE, R² (and 5-fold cross-validated R²).
5. **Residual plots** for the best model and for the linear baseline.
6. **Interpretation** via standardised coefficients, Random Forest permutation importance and bootstrap confidence intervals.

## Results (hold-out test set, 40 markets)
| Model | MAE | RMSE | R² (test) | CV R² |
|---|---|---|---|---|
| Polynomial Regression (deg 2) | 0.526 | 0.643 | 0.987 | 0.983 |
| Random Forest | 0.662 | 0.791 | 0.980 | 0.978 |
| Linear Regression | 1.461 | 1.782 | 0.899 | 0.883 |

* **Best model: Polynomial Regression (degree 2)**; the linear baseline's residuals show a clear U-shape (systematic error), while the best model's residuals are random around zero. The gain comes from non-linear / TV × Radio interaction effects.
* **TV has the highest impact on sales, followed by Radio.** Newspaper has essentially no independent effect (coefficient ≈ 0; its bootstrap interval spans zero).
* Per extra $1k, Radio is associated with ~4× more sales than TV, but TV budgets are much larger. This is observational data, so these are associations, not proven causal effects.

## Screenshots
| | |
|---|---|
| ![Pairplot](images/01_pairplot.png) | ![Sales vs channels](images/02_sales_vs_channels.png) |
| ![Heatmap](images/03_correlation_heatmap.png) | ![Residuals](images/05_residuals.png) |
| ![Channel impact](images/07_channel_impact.png) | ![Linear residuals](images/06_linear_residuals.png) |

## Folder structure
```
DataScience-Task5-SalesPrediction/
├── SalesPrediction.ipynb
├── README.md
├── requirements.txt
├── data/Advertising.csv
├── images/
└── outputs/ (model_results.csv, channel_impact.csv)
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook SalesPrediction.ipynb
```

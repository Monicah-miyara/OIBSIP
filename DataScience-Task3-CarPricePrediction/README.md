# 🚗 Car Price Prediction with Machine Learning
**OIBSIP · Data Science Track · Task 3**

Predict the selling price of a used car (India, prices in INR) from its brand, age, mileage, fuel type, transmission, seller type and number of previous owners.

## Tech stack
Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter Notebook

## Dataset
CarDekho *Vehicle dataset* (4,340 listings, 3,577 after removing 763 duplicates). Stored in `data/car_price.csv`; originally published on Kaggle ("Vehicle dataset from cardekho").

## What the notebook does
1. **Cleaning:** null check (none), 763 duplicates removed, categorical values standardised (e.g. `Petrol` vs `petrol`).
2. **Feature engineering:** `Car_Age` = 2020 − `Year` (2020 is the newest year in the data); `Brand` extracted from the car-name column.
3. **EDA:** price distribution, price vs fuel type (box plot), price vs car age (scatter), price by brand.
4. **Encoding:** ordinal encoding for `Owner`, one-hot encoding for fuel, seller type, transmission and brand.
5. **Correlation heatmap**, 80/20 train/test split.
6. **Models:** Linear Regression, Random Forest, Gradient Boosting, each trained on `log(price)` (heavily right-skewed target) with predictions converted back to rupees.
7. **Evaluation:** MAE, RMSE, R² on the test set, plus 5-fold cross-validation.
8. **Feature importance** chart for the best model.

## Results (hold-out test set, 20%)
| Model | MAE (INR) | RMSE (INR) | R² (test) | R² (train) | CV MAE (INR) | CV R² |
|---|---|---|---|---|---|---|
| Gradient Boosting | ₹140,459 | ₹349,513 | 0.621 | 0.890 | ₹134,561 | 0.694 |
| Linear Regression | ₹144,715 | ₹305,431 | 0.710 | 0.718 | ₹136,848 | 0.698 |
| Random Forest | ₹152,107 | ₹362,992 | 0.591 | 0.813 | ₹146,131 | 0.626 |

* **Best model: Gradient Boosting**, selected by the lowest MAE (rule fixed in advance; R² and RMSE are dominated by a few luxury cars). Typical error ≈ ₹1.4 lakh.
* **Honest caveat:** Linear Regression is close and actually has the better R² / RMSE. The dataset lacks engine size, power and condition, so R² stays around 0.6–0.7 and luxury cars are under-predicted.
* Most important features: car age, manual transmission, diesel fuel, kilometres driven.

## Screenshots
| | |
|---|---|
| ![Price distribution](images/01_price_distribution.png) | ![Price vs fuel](images/02_price_vs_fuel.png) |
| ![Price vs age](images/03_price_vs_age.png) | ![Correlation heatmap](images/05_correlation_heatmap.png) |
| ![Model comparison](images/06_model_comparison.png) | ![Feature importance](images/08_feature_importance.png) |

## Folder structure
```
DataScience-Task3-CarPricePrediction/
├── CarPricePrediction.ipynb   # full, commented, executed notebook
├── README.md
├── requirements.txt
├── data/car_price.csv
├── images/                    # saved charts
└── outputs/model_results.csv  # metrics table
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook CarPricePrediction.ipynb
```

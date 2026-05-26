# Beijing Housing Price Prediction

Predicting apartment prices in Beijing using a 2017 dataset from Lianjia. This project implements a full machine learning pipeline, from data cleaning and exploratory spatial analysis to model optimization and persistence.

## Project Overview
The primary goal is to build a regression model that accurately estimates the total price of apartments in Beijing based on features such as location, size, and property condition.

### Key Steps
1.  **Data Preparation**: Cleaning, handling missing values, and outlier removal.
2.  **Exploratory Data Analysis (EDA)**: Visualizing price trends, spatial distribution, and feature correlations.
3.  **Preprocessing Pipeline**: Custom transformers for encoding categorical variables and scaling numerical features.
4.  **Modeling**: Implementing and comparing multiple regression algorithms.
5.  **Evaluation**: Using Root Mean Squared Error (RMSE) and cross-validation to assess performance.

## Dataset
The dataset (located in `data/housing_data2017.csv`) includes various features:
- **Spatial**: Longitude (`lon`), Latitude (`lat`).
- **Structure**: Square footage (`square`), Number of rooms (`livingroom`, `drawingroom`, `kitchen`, `bathroom`).
- **Property Details**: `buildingtype`, `constructiontime`, `renovationcondition`, `elevator`, `subway` proximity.
- **Target**: `totalprice` (in 10,000 RMB).

## Implementation Details

### Data Cleaning
- Redundant columns (e.g., URLs, IDs, internal codes) were dropped.
- Outliers in `totalPrice` were trimmed using the 1st and 95th percentiles to improve model stability.
- Specific building types (like 'bungalow') with minimal representation were removed.

### Preprocessing Pipeline
A robust `sklearn.pipeline.Pipeline` was used:
- **Numerical Features**: Median imputation followed by `StandardScaler`.
- **Categorical Features**: Mode imputation followed by a custom `MyMultiOutputLabelBinarizer` which handles both binary and multi-class encoding within the pipeline.

### Models
The following models were trained and compared:
- **Linear Regression**: Baseline regression performance.
- **Decision Tree Regressor**: Captures non-linear relationships but prone to overfitting.
- **Random Forest Regressor**: An ensemble approach that significantly improved accuracy.

## Results & Evaluation
- **Baseline RMSE**: ~179.0 (predicted by mean value).
- **Linear Regression RMSE**: ~139.4.
- **Random Forest RMSE**: Improved performance over individual trees, though hyperparameter tuning (via `GridSearchCV`) was employed to mitigate overfitting.

## Project Structure
- `Beijing_Housing.ipynb`: Original Jupyter notebook with full analysis and visualizations.
- `Beijing_Housing.py`: Refactored Python script for the modeling pipeline.
- `data/`: Directory containing the housing datasets.
- `*.pkl`: Saved model files for future inference.
- `README.md`: This documentation.
---

<!-- Add a disclaimer -->
  > *This project was originally published on my old github account (/yasante)*

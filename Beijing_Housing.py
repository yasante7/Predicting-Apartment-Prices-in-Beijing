import numpy as np
import pandas as pd
import seaborn as sns
import plotly.express as px
import matplotlib.pyplot as plt
import warnings
import joblib
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, LabelBinarizer, StandardScaler
from sklearn.tree import DecisionTreeRegressor 
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

warnings.filterwarnings('ignore')

class MyMultiOutputLabelBinarizer(BaseEstimator, TransformerMixin):
    def __init__(self, *args, **kwargs):
        self.encoders = {}
        self.args = args
        self.kwargs = kwargs
    
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        for column in X.columns:
            unique_values = X[column].unique()
            if len(unique_values) > 2:
                label_binarizer = LabelBinarizer(*self.args, **self.kwargs)
                label_binarizer.fit(X[column])
                self.encoders[column] = label_binarizer
            else:
                label_encoder = LabelEncoder()
                label_encoder.fit(X[column])
                self.encoders[column] = label_encoder
        return self

    def transform(self, X, y=None):
        X = pd.DataFrame(X)
        transformed_data = pd.DataFrame()

        for column in X.columns:
            if column in self.encoders:
                encoder = self.encoders[column]
                transformed_column = encoder.transform(X[column])
                if isinstance(encoder, LabelBinarizer) and len(encoder.classes_) > 2:
                    df_encoded = pd.DataFrame(transformed_column, columns=encoder.classes_)
                    # Avoid duplicate column names if necessary
                    for col in df_encoded.columns:
                        if col in transformed_data.columns:
                            df_encoded.rename(columns={col: col + '_' + str(column)}, inplace=True)
                    transformed_data = pd.concat([transformed_data, df_encoded], axis=1)
                else:
                    transformed_data[column] = transformed_column.ravel()
        return transformed_data

def clean_data(data):
    # drop columns
    data = data.drop(columns = ['url', 'id', 'buildingType_codes', 'renovationCondition_code', 'price_per_sq',
                                'ladderRatio', 'fiveYearsProperty_code', 'subway_code', 'elevator_code','Com._id',
                                'constructionTime', 'buildingStructure', 'tradeTime'])
    
    # Remove Bungalow from buildingType column
    data = data.drop(data[data['buildingType'] == 'bungalow'].index)
   
    # trim df based on totalPrice quantiles
    lower, upper = data['totalPrice'].quantile([0.01, 0.95])
    keep = data['totalPrice'].between(lower, upper)
    data = data[keep]
    
    # lower column names
    data.columns = data.columns.str.lower()
    
    return data

def main():
    # Loading data
    print("Loading data...")
    df_raw = pd.read_csv('data/housing_data2017.csv', low_memory=False, na_values='?')
    
    # Clean data
    print("Cleaning data...")
    df = clean_data(df_raw)
    
    # Splitting the dataset
    print("Splitting dataset...")
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    
    attributes = train.drop('totalprice', axis=1)
    label = train['totalprice'].copy()
    
    num_cols = attributes.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = attributes.select_dtypes(include=['object']).columns.tolist()
    
    # Create transformers for categorical and numerical data
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('label_binarizer', MyMultiOutputLabelBinarizer())
    ])

    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Combine transformers into a preprocessor using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ])

    # Create the final pipeline including preprocessing steps
    pipeline = Pipeline(steps=[('preprocessor', preprocessor)])

    # Fit and transform the data
    print("Preprocessing data...")
    X = pipeline.fit_transform(attributes)
    
    # Baseline Model
    mean_label = label.mean()
    baseln_pred_label = [mean_label for i in range(len(label))]
    baseline_mse = mean_squared_error(label, baseln_pred_label)
    baseline_rmse = np.ceil(np.sqrt(baseline_mse))
    print(f'Baseline RMSE: {baseline_rmse}')
    
    # Linear Regression
    print("Training Linear Regression...")
    lin_reg = LinearRegression()
    lin_reg.fit(X, label)
    lin_pred = lin_reg.predict(X)
    lin_rmse = np.sqrt(mean_squared_error(label, lin_pred))
    print(f'Linear Regression RMSE: {lin_rmse}')
    
    # Decision Tree
    print("Training Decision Tree...")
    tree_reg = DecisionTreeRegressor()
    tree_reg.fit(X, label)
    tree_pred = tree_reg.predict(X)
    tree_rmse = np.sqrt(mean_squared_error(label, tree_pred))
    print(f'Decision Tree RMSE: {tree_rmse}')
    
    # Random Forest
    print("Training Random Forest...")
    forest_reg = RandomForestRegressor(n_estimators=10, random_state=42)
    forest_reg.fit(X, label)
    forest_pred = forest_reg.predict(X)
    forest_rmse = np.sqrt(mean_squared_error(label, forest_pred))
    print(f'Random Forest RMSE (initial): {forest_rmse}')
    
    # Saving models
    print("Saving models...")
    joblib.dump(lin_reg, 'linear_reg.pkl')
    joblib.dump(tree_reg, 'decisiontree_reg.pkl')
    joblib.dump(forest_reg, 'randomforest_reg.pkl')
    
    # Test Data Evaluation
    print("Evaluating on test data...")
    test_attributes = test.drop('totalprice', axis=1)
    test_label = test['totalprice'].copy()
    
    X_test = pipeline.transform(test_attributes)
    test_pred = forest_reg.predict(X_test)
    final_rmse = np.sqrt(mean_squared_error(test_label, test_pred))
    print(f'Final RMSE on Test Data (Random Forest): {final_rmse}')

if __name__ == "__main__":
    main()

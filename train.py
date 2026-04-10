import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    return df

def feature_engineering(df):
    print("Performing feature engineering...")
    
    # 1. Extract release month from release_date
    # Note: If release_date is not in the CSV, we skip this step as per dataset observation.
    if 'release_date' in df.columns:
        df['release_date'] = pd.to_datetime(df['release_date'])
        df['release_month'] = df['release_date'].dt.month
    else:
        # release_date was not found in the initial CSV inspection
        pass

    # 2. Create budget_to_revenue_ratio and log_budget
    # Using domestic_revenue as a proxy for the ratio calculation.
    df['budget_to_revenue_ratio'] = df['budget'] / (df['domestic_revenue'] + 1)
    df['log_budget'] = np.log1p(df['budget'])
    
    return df

def preprocess_data(df):
    print("Preprocessing data...")
    # Target variable
    target = 'world_revenue'
    
    # Drop rows where target is missing
    df = df.dropna(subset=[target])
    
    # Apply feature engineering
    df = feature_engineering(df)
    
    # Define features
    features = ['distributor', 'opening_revenue', 'opening_theaters', 'budget', 'MPAA', 
                'genres', 'release_days', 'budget_to_revenue_ratio', 'log_budget']
    
    if 'release_month' in df.columns:
        features.append('release_month')
    
    X = df[features]
    y = df[target]
    
    # Identify numerical and categorical columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    # 4. Normalize numerical features (StandardScaler)
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # 3. Encode genres using one-hot encoding
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Bundle preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    return X, y, preprocessor

def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    return {'Model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2}

def main():
    # Load dataset
    file_path = 'boxoffice.csv'
    df = load_data(file_path)
    
    # Preprocess and feature engineering
    X, y, preprocessor = preprocess_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost Regressor': XGBRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    trained_pipelines = {}
    
    print("Training models...")
    for name, model in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                 ('model', model)])
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline
        
        # Evaluate
        result = evaluate_model(name, pipeline, X_test, y_test)
        results.append(result)
    
    # Print comparison table
    results_df = pd.DataFrame(results)
    print("\nModel Comparison Table (with Feature Engineering):")
    print(results_df.to_string(index=False))
    
    # Save best model pipeline
    best_model_name = results_df.loc[results_df['R2'].idxmax(), 'Model']
    print(f"\nBest model: {best_model_name}")
    
    best_pipeline = trained_pipelines[best_model_name]
    
    if not os.path.exists('models'):
        os.makedirs('models')
        
    save_path = 'models/movie_revenue_pipeline.pkl'
    joblib.dump(best_pipeline, save_path)
    print(f"Full pipeline (preprocessing + model) saved to {save_path}")

if __name__ == "__main__":
    main()

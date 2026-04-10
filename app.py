import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(page_title="Box Office Revenue Predictor", page_icon="🎬", layout="wide")

# Title and description
st.title("🎬 Box Office Revenue Predictor")
st.markdown("""
This application uses Machine Learning to predict a movie's worldwide revenue based on its features.
Enter the movie details below to get started!
""")

# Load the saved pipeline
@st.cache_resource
def load_pipeline():
    pipeline_path = 'models/movie_revenue_pipeline.pkl'
    if os.path.exists(pipeline_path):
        return joblib.load(pipeline_path)
    return None

# Load dataset for EDA
@st.cache_data
def load_raw_data():
    if os.path.exists('boxoffice.csv'):
        return pd.read_csv('boxoffice.csv')
    return None

pipeline = load_pipeline()
df_raw = load_raw_data()

if pipeline is None:
    st.error("Error: Model pipeline not found at `models/movie_revenue_pipeline.pkl`. Please run the training script first.")
else:
    # --- INPUT SECTION (Main Area) ---
    st.header("🎞️ Movie Details")
    
    # Use columns for a cleaner layout in the main area
    col_in1, col_in2, col_in3 = st.columns(3)
    
    with col_in1:
        budget = st.slider("Budget (USD)", 
                          min_value=5000000, 
                          max_value=300000000, 
                          value=50000000, 
                          step=1000000)
        genre = st.selectbox("Genre", 
                            options=['Action', 'Animation', 'Comedy', 'Drama', 'Horror', 'Thriller'])
        distributor = st.selectbox("Distributor", 
                                  options=['Warner Bros.', 'Disney', 'Sony', 'Universal', 'Paramount'])

    with col_in2:
        release_month = st.selectbox("Release Month", 
                                    options=list(range(1, 13)), 
                                    format_func=lambda x: [
                                        "January", "February", "March", "April", "May", "June",
                                        "July", "August", "September", "October", "November", "December"
                                    ][x-1])
        mpaa = st.selectbox("MPAA Rating", 
                           options=['G', 'PG', 'PG-13', 'R', 'NC-17'])
        release_days = st.number_input("Days in Exhibition", 
                                      min_value=1, 
                                      max_value=200, 
                                      value=100)

    with col_in3:
        opening_revenue = st.number_input("Opening Revenue (USD)", 
                                         min_value=100000, 
                                         max_value=200000000, 
                                         value=10000000)
        opening_theaters = st.number_input("Opening Theaters", 
                                          min_value=10, 
                                          max_value=5000, 
                                          value=2000)
        domestic_revenue = st.number_input("Estimated Domestic Revenue (USD)", 
                                          min_value=100000, 
                                          max_value=300000000, 
                                          value=20000000)

    # Prediction button
    predict_clicked = st.button("🚀 Predict Revenue", use_container_width=True)

    # --- DYNAMIC RESULTS SECTION ---
    if predict_clicked:
        # Create DataFrame with inputs
        input_data = {
            'distributor': [distributor],
            'opening_revenue': [opening_revenue],
            'opening_theaters': [opening_theaters],
            'budget': [budget],
            'MPAA': [mpaa],
            'genres': [genre],
            'release_days': [release_days],
            'domestic_revenue': [domestic_revenue]
        }
        
        df_input = pd.DataFrame(input_data)
        
        # Apply Feature Engineering
        df_input['budget_to_revenue_ratio'] = df_input['budget'] / (df_input['domestic_revenue'] + 1)
        df_input['log_budget'] = np.log1p(df_input['budget'])
        
        # Filter columns for the pipeline
        expected_features = pipeline.named_steps['preprocessor'].transformers_[0][2] + \
                           pipeline.named_steps['preprocessor'].transformers_[1][2]
        df_final = df_input[expected_features]
        
        try:
            prediction = pipeline.predict(df_final)[0]
            
            st.divider()
            st.header("🔮 Prediction Result")
            
            res_col1, res_col2 = st.columns([1, 1])
            
            with res_col1:
                st.write(f"### Predicted Worldwide Revenue")
                st.write(f"## :green[${prediction:,.2f}]")
            
            with res_col2:
                st.write("### Movie Status")
                if prediction > 3 * budget:
                    st.success("🎯 **HIT!** (Exceeded expectations)")
                elif prediction > 1.5 * budget:
                    st.info("⚖️ **AVERAGE** (Performed reasonably)")
                else:
                    st.error("📉 **FLOP** (Underperformed)")

            # --- FEATURE IMPORTANCE SECTION ---
            st.divider()
            st.header("🔍 Feature Importance / Impact")
            
            model = pipeline.named_steps['model']
            preprocessor = pipeline.named_steps['preprocessor']
            
            try:
                feature_names = preprocessor.get_feature_names_out()
                
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    importance_type = "Importance"
                elif hasattr(model, 'coef_'):
                    importances = model.coef_
                    importance_type = "Coefficient (Impact)"
                else:
                    importances = None
                
                if importances is not None:
                    feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Value': importances})
                    feat_imp_df['Abs_Value'] = feat_imp_df['Value'].abs()
                    feat_imp_df = feat_imp_df.sort_values(by='Abs_Value', ascending=False).head(10)
                    
                    fig_imp, ax_imp = plt.subplots(figsize=(10, 5))
                    sns.barplot(data=feat_imp_df, x='Value', y='Feature', ax=ax_imp, palette='viridis')
                    ax_imp.set_title(f"Top 10 Influential Factors")
                    st.pyplot(fig_imp)
            except Exception as e_feat:
                st.warning(f"Could not extract feature importance: {e_feat}")
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")

    # --- EDA SECTION (Always visible at the starting) ---
    if df_raw is not None:
        st.divider()
        st.header("📊 Exploratory Data Analysis (EDA)")
        
        eda_col1, eda_col2 = st.columns(2)
        
        with eda_col1:
            st.subheader("Dataset Preview")
            st.dataframe(df_raw.head(10))
            st.write(f"Total records in historical data: {len(df_raw)}")

        with eda_col2:
            st.subheader("Revenue Distribution")
            fig_dist, ax_dist = plt.subplots(figsize=(10, 6))
            sns.histplot(df_raw['world_revenue'], bins=30, kde=True, ax=ax_dist, color='skyblue')
            ax_dist.set_title("Historical Distribution of Worldwide Revenue")
            st.pyplot(fig_dist)

        st.subheader("Historical Budget vs Revenue Correlation")
        fig_scat, ax_scat = plt.subplots(figsize=(12, 5))
        sns.scatterplot(data=df_raw, x='budget', y='world_revenue', alpha=0.5, ax=ax_scat, color='coral')
        ax_scat.set_title("Budget vs Revenue (Historical Data)")
        st.pyplot(fig_scat)

st.markdown("---")
st.info("Developed for Box Office prediction with ML.")

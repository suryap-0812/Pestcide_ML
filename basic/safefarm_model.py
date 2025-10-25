# Safefarn - Pesticide Safety Prediction Model
# Domain: Machine Learning - Environmental Monitoring
# SDGs: SDG 3 (Good Health and Well-being), SDG 12 (Responsible Consumption and Production)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, classification_report, confusion_matrix
from sklearn.preprocessing import OneHotEncoder
import warnings
warnings.filterwarnings('ignore')

class SafefarmPesticideModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.safety_model = None
        self.risk_classifier = None
        
    def load_and_prepare_data(self):
        """Load and prepare datasets for pesticide safety prediction"""
        print("Loading datasets...")
        
        # Load datasets
        crop_data = pd.read_csv('data_sets/Crop and fertilizer dataset.csv')
        pesticide_data = pd.read_csv('data_sets/Dataset.csv')
        
        print(f"Crop dataset shape: {crop_data.shape}")
        print(f"Pesticide dataset shape: {pesticide_data.shape}")
        
        return crop_data, pesticide_data
    
    def engineer_features(self, crop_data, pesticide_data):
        """Engineer features for pesticide safety prediction"""
        print("Engineering features...")
        
        # Process crop data - create soil health indicators
        crop_features = crop_data.copy()
        
        # Calculate NPK ratio (important for soil health)
        crop_features['NPK_ratio'] = (crop_features['Nitrogen'] + 
                                     crop_features['Phosphorus'] + 
                                     crop_features['Potassium']) / 3
        
        # pH classification (acidic, neutral, alkaline)
        crop_features['pH_category'] = pd.cut(crop_features['pH'], 
                                            bins=[0, 6.5, 7.5, 14], 
                                            labels=['Acidic', 'Neutral', 'Alkaline'])
        
        # Temperature stress indicator
        crop_features['temp_stress'] = np.where(
            (crop_features['Temperature'] < 15) | (crop_features['Temperature'] > 35), 1, 0)
        
        # Rainfall category
        crop_features['rainfall_category'] = pd.cut(crop_features['Rainfall'],
                                                   bins=[0, 800, 1200, 2000, np.inf],
                                                   labels=['Low', 'Medium', 'High', 'Very_High'])
        
        # Process pesticide data - aggregate by efficiency groups
        pesticide_summary = pesticide_data.groupby(['Area', 'Efficiency Group']).agg({
            'value': 'mean',
            'Food loss percentage': 'mean',
            'Efficiency_Ratio': 'mean'
        }).reset_index()
        
        # Create safety features based on pesticide efficiency
        safety_features = []
        
        for idx, row in crop_features.iterrows():
            # Create synthetic safety scores based on environmental factors
            base_safety = 100  # Start with maximum safety
            
            # Soil health impact
            if row['pH'] < 6.0 or row['pH'] > 8.0:
                base_safety -= 15  # Extreme pH reduces safety
            
            # NPK balance impact
            npk_balance = abs(row['Nitrogen'] - row['Phosphorus']) + abs(row['Phosphorus'] - row['Potassium'])
            if npk_balance > 50:
                base_safety -= 10  # Imbalanced nutrients
            
            # Temperature stress impact
            if row['temp_stress'] == 1:
                base_safety -= 20  # Temperature stress increases pesticide risk
            
            # Rainfall impact (too much or too little increases risk)
            if row['Rainfall'] < 600 or row['Rainfall'] > 1800:
                base_safety -= 15
            
            # Crop-specific adjustments
            crop_risk = {
                'Sugarcane': 5, 'Rice': 8, 'Cotton': 15, 'Wheat': 3,
                'Maize': 5, 'Soybean': 7, 'Tomato': 12, 'Potato': 10
            }
            base_safety -= crop_risk.get(row['Crop'], 5)
            
            # Fertilizer impact on pesticide effectiveness
            fertilizer_safety = {
                'Urea': -5, 'DAP': -3, 'MOP': -2, 'NPK': -7,
                'Organic': 5, 'Compost': 8
            }
            base_safety += fertilizer_safety.get(row['Fertilizer'], 0)
            
            # Ensure safety score is between 0-100
            safety_score = max(0, min(100, base_safety + np.random.normal(0, 5)))
            
            # Create risk level based on safety score
            if safety_score >= 80:
                risk_level = 'Low'
            elif safety_score >= 60:
                risk_level = 'Medium' 
            elif safety_score >= 40:
                risk_level = 'High'
            else:
                risk_level = 'Critical'
            
            safety_features.append({
                'safety_index': safety_score,
                'risk_level': risk_level,
                'environmental_stress': row['temp_stress'],
                'soil_ph': row['pH'],
                'npk_ratio': row['NPK_ratio'],
                'rainfall': row['Rainfall'],
                'temperature': row['Temperature'],
                'crop': row['Crop'],
                'soil_color': row['Soil_color'],
                'fertilizer': row['Fertilizer'],
                'ph_category': row['pH_category'],
                'rainfall_category': row['rainfall_category']
            })
        
        safety_df = pd.DataFrame(safety_features)
        
        # Combine with original crop data (avoid duplicating columns)
        final_dataset = crop_features.copy()
        
        # Add only the new safety-related columns
        safety_columns = ['safety_index', 'risk_level', 'environmental_stress', 'npk_ratio']
        for col in safety_columns:
            if col in safety_df.columns:
                final_dataset[col] = safety_df[col].values
        
        return final_dataset
    
    def prepare_model_data(self, dataset):
        """Prepare data for machine learning models"""
        print("Preparing data for modeling...")
        
        # Select features for modeling
        feature_columns = ['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 
                          'Temperature', 'NPK_ratio', 'environmental_stress']
        
        categorical_features = ['Crop', 'Soil_color', 'Fertilizer', 'ph_category', 'rainfall_category']
        
        # Encode categorical variables
        for col in categorical_features:
            if col in dataset.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    dataset[f'{col}_encoded'] = self.label_encoders[col].fit_transform(dataset[col].astype(str))
                else:
                    dataset[f'{col}_encoded'] = self.label_encoders[col].transform(dataset[col].astype(str))
                feature_columns.append(f'{col}_encoded')
        
        # Prepare features and targets
        X = dataset[feature_columns]
        y_safety = dataset['safety_index']  # Regression target
        y_risk = dataset['risk_level']      # Classification target
        
        return X, y_safety, y_risk, feature_columns
    
    def train_models(self, X, y_safety, y_risk):
        """Train both regression and classification models"""
        print("Training models...")
        
        # Split data
        X_train, X_test, y_safety_train, y_safety_test, y_risk_train, y_risk_test = train_test_split(
            X, y_safety, y_risk, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train safety index regression model
        print("Training safety index regression model...")
        self.safety_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.safety_model.fit(X_train_scaled, y_safety_train)
        
        # Train risk level classification model
        print("Training risk level classification model...")
        self.risk_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.risk_classifier.fit(X_train_scaled, y_risk_train)
        
        # Evaluate models
        self.evaluate_models(X_test_scaled, y_safety_test, y_risk_test)
        
        return X_train_scaled, X_test_scaled, y_safety_train, y_safety_test, y_risk_train, y_risk_test
    
    def evaluate_models(self, X_test, y_safety_test, y_risk_test):
        """Evaluate model performance"""
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        
        # Safety Index Regression Evaluation
        safety_pred = self.safety_model.predict(X_test)
        safety_mse = mean_squared_error(y_safety_test, safety_pred)
        safety_r2 = r2_score(y_safety_test, safety_pred)
        
        print(f"\nSAFETY INDEX REGRESSION MODEL:")
        print(f"Mean Squared Error: {safety_mse:.2f}")
        print(f"R² Score: {safety_r2:.3f}")
        print(f"RMSE: {np.sqrt(safety_mse):.2f}")
        
        # Risk Level Classification Evaluation
        risk_pred = self.risk_classifier.predict(X_test)
        
        print(f"\nRISK LEVEL CLASSIFICATION MODEL:")
        print("\nClassification Report:")
        print(classification_report(y_risk_test, risk_pred))
        
        return safety_pred, risk_pred
    
    def predict_safety(self, input_data):
        """Predict safety index and risk level for new data"""
        if self.safety_model is None or self.risk_classifier is None:
            raise ValueError("Models not trained yet!")
        
        # Scale input data
        input_scaled = self.scaler.transform(input_data)
        
        # Predict safety index and risk level
        safety_score = self.safety_model.predict(input_scaled)[0]
        risk_level = self.risk_classifier.predict(input_scaled)[0]
        
        return safety_score, risk_level
    
    def create_visualizations(self, dataset, X_test, y_safety_test, safety_pred, y_risk_test, risk_pred):
        """Create visualizations for the model results"""
        print("Creating visualizations...")
        
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Safefarm Pesticide Safety Prediction Model Results', fontsize=16, fontweight='bold')
        
        # 1. Safety Index Distribution
        axes[0,0].hist(dataset['safety_index'], bins=30, alpha=0.7, color='green', edgecolor='black')
        axes[0,0].set_title('Distribution of Safety Index Scores')
        axes[0,0].set_xlabel('Safety Index (0-100)')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].axvline(dataset['safety_index'].mean(), color='red', linestyle='--', 
                         label=f'Mean: {dataset["safety_index"].mean():.1f}')
        axes[0,0].legend()
        
        # 2. Risk Level Distribution
        risk_counts = dataset['risk_level'].value_counts()
        colors = ['green', 'yellow', 'orange', 'red']
        axes[0,1].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', 
                     colors=colors, startangle=90)
        axes[0,1].set_title('Distribution of Risk Levels')
        
        # 3. Actual vs Predicted Safety Index
        axes[0,2].scatter(y_safety_test, safety_pred, alpha=0.6, color='blue')
        axes[0,2].plot([y_safety_test.min(), y_safety_test.max()], 
                      [y_safety_test.min(), y_safety_test.max()], 'r--', lw=2)
        axes[0,2].set_xlabel('Actual Safety Index')
        axes[0,2].set_ylabel('Predicted Safety Index')
        axes[0,2].set_title('Safety Index: Actual vs Predicted')
        
        # 4. Feature Importance for Safety Model
        feature_names = ['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 
                        'Temperature', 'NPK_ratio', 'Env_stress', 'Crop', 'Soil', 
                        'Fertilizer', 'pH_cat', 'Rain_cat']
        importance = self.safety_model.feature_importances_
        sorted_idx = np.argsort(importance)[-10:]  # Top 10 features
        
        axes[1,0].barh(range(len(sorted_idx)), importance[sorted_idx], color='lightblue')
        axes[1,0].set_yticks(range(len(sorted_idx)))
        axes[1,0].set_yticklabels([feature_names[i] for i in sorted_idx])
        axes[1,0].set_xlabel('Feature Importance')
        axes[1,0].set_title('Top 10 Feature Importance (Safety Model)')
        
        # 5. Confusion Matrix for Risk Classification
        cm = confusion_matrix(y_risk_test, risk_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Critical', 'High', 'Low', 'Medium'],
                   yticklabels=['Critical', 'High', 'Low', 'Medium'],
                   ax=axes[1,1])
        axes[1,1].set_title('Risk Level Classification - Confusion Matrix')
        axes[1,1].set_xlabel('Predicted')
        axes[1,1].set_ylabel('Actual')
        
        # 6. Safety Index by Crop Type
        crop_safety = dataset.groupby('Crop')['safety_index'].mean().sort_values()
        axes[1,2].barh(range(len(crop_safety)), crop_safety.values, color='lightgreen')
        axes[1,2].set_yticks(range(len(crop_safety)))
        axes[1,2].set_yticklabels(crop_safety.index)
        axes[1,2].set_xlabel('Average Safety Index')
        axes[1,2].set_title('Average Safety Index by Crop Type')
        
        plt.tight_layout()
        plt.savefig('safefarm_model_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def generate_safety_report(self, dataset):
        """Generate a comprehensive safety analysis report"""
        print("\n" + "="*60)
        print("SAFEFARM PESTICIDE SAFETY ANALYSIS REPORT")
        print("="*60)
        
        print(f"\nDataset Overview:")
        print(f"Total samples analyzed: {len(dataset)}")
        print(f"Average safety index: {dataset['safety_index'].mean():.2f}")
        print(f"Safety index range: {dataset['safety_index'].min():.2f} - {dataset['safety_index'].max():.2f}")
        
        print(f"\nRisk Level Distribution:")
        risk_dist = dataset['risk_level'].value_counts(normalize=True) * 100
        for risk, pct in risk_dist.items():
            print(f"  {risk}: {pct:.1f}%")
        
        print(f"\nCrop Safety Analysis:")
        crop_analysis = dataset.groupby('Crop').agg({
            'safety_index': ['mean', 'std', 'count'],
            'risk_level': lambda x: (x == 'Critical').sum()
        }).round(2)
        print(crop_analysis)
        
        print(f"\nSoil Health Impact:")
        soil_analysis = dataset.groupby('pH_category')['safety_index'].mean()
        for ph_cat, safety in soil_analysis.items():
            print(f"  {ph_cat} soil: {safety:.2f}")
        
        print(f"\nRecommendations:")
        high_risk_crops = dataset[dataset['risk_level'].isin(['High', 'Critical'])]['Crop'].value_counts().head(3)
        print("  High-risk crops requiring attention:")
        for crop, count in high_risk_crops.items():
            print(f"    - {crop}: {count} high-risk instances")
        
        print("\n  Key safety factors:")
        print("    - Maintain soil pH between 6.5-7.5 for optimal safety")
        print("    - Balance NPK ratios to reduce pesticide dependency")
        print("    - Monitor temperature stress conditions")
        print("    - Adjust pesticide application based on rainfall patterns")

def main():
    """Main function to run the Safefarm pesticide safety prediction model"""
    print("🌱 SAFEFARM - PESTICIDE SAFETY PREDICTION MODEL 🌱")
    print("Supporting SDG 3 (Good Health) & SDG 12 (Responsible Production)")
    print("="*60)
    
    # Initialize model
    model = SafefarmPesticideModel()
    
    # Load and prepare data
    crop_data, pesticide_data = model.load_and_prepare_data()
    
    # Engineer features
    dataset = model.engineer_features(crop_data, pesticide_data)
    
    # Prepare model data
    X, y_safety, y_risk, feature_columns = model.prepare_model_data(dataset)
    
    # Train models
    X_train, X_test, y_safety_train, y_safety_test, y_risk_train, y_risk_test = model.train_models(X, y_safety, y_risk)
    
    # Get predictions for visualization
    safety_pred = model.safety_model.predict(X_test)
    risk_pred = model.risk_classifier.predict(X_test)
    
    # Create visualizations
    model.create_visualizations(dataset, X_test, y_safety_test, safety_pred, y_risk_test, risk_pred)
    
    # Generate report
    model.generate_safety_report(dataset)
    
    # Save the model and dataset for future use
    import pickle
    with open('safefarm_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    dataset.to_csv('safefarm_processed_data.csv', index=False)
    
    print(f"\n✅ Model training completed successfully!")
    print(f"📊 Results saved as 'safefarm_model_results.png'")
    print(f"💾 Model saved as 'safefarm_model.pkl'")
    print(f"📄 Processed data saved as 'safefarm_processed_data.csv'")
    
    return model, dataset

if __name__ == "__main__":
    model, dataset = main()
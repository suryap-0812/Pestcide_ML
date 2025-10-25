# Safefarm Pesticide Safety Prediction - Simplified Demo
# Standalone demo for pesticide safety prediction

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class SafefarmDemo:
    def __init__(self):
        self.safety_model = None
        self.risk_classifier = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_and_train_model(self):
        """Load data and train a simplified model for demo"""
        print("Loading and training Safefarm model...")
        
        # Load the processed data if available, otherwise create sample data
        try:
            dataset = pd.read_csv('safefarm_processed_data.csv')
            print("✅ Loaded processed data")
        except:
            print("Creating sample training data...")
            dataset = self.create_sample_data()
        
        # Prepare features
        feature_columns = ['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 
                          'Temperature', 'NPK_ratio', 'environmental_stress']
        
        categorical_features = ['Crop', 'Soil_color', 'Fertilizer', 'pH_category', 'rainfall_category']
        
        # Encode categorical variables
        for col in categorical_features:
            if col in dataset.columns:
                self.label_encoders[col] = LabelEncoder()
                dataset[f'{col}_encoded'] = self.label_encoders[col].fit_transform(dataset[col].astype(str))
                feature_columns.append(f'{col}_encoded')
        
        # Prepare data
        X = dataset[feature_columns]
        y_safety = dataset['safety_index']
        y_risk = dataset['risk_level']
        
        # Train models
        X_scaled = self.scaler.fit_transform(X)
        
        self.safety_model = RandomForestRegressor(n_estimators=50, random_state=42)
        self.safety_model.fit(X_scaled, y_safety)
        
        self.risk_classifier = RandomForestClassifier(n_estimators=50, random_state=42)
        self.risk_classifier.fit(X_scaled, y_risk)
        
        print("✅ Model trained successfully!")
        
    def create_sample_data(self):
        """Create sample training data for demonstration"""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'Nitrogen': np.random.normal(85, 15, n_samples),
            'Phosphorus': np.random.normal(55, 10, n_samples), 
            'Potassium': np.random.normal(95, 12, n_samples),
            'pH': np.random.normal(7.0, 0.8, n_samples),
            'Rainfall': np.random.normal(1200, 300, n_samples),
            'Temperature': np.random.normal(25, 8, n_samples),
            'Crop': np.random.choice(['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane'], n_samples),
            'Soil_color': np.random.choice(['Black', 'Red', 'Brown', 'Yellow'], n_samples),
            'Fertilizer': np.random.choice(['Urea', 'DAP', 'NPK', 'MOP', 'Organic'], n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Calculate derived features
        df['NPK_ratio'] = (df['Nitrogen'] + df['Phosphorus'] + df['Potassium']) / 3
        df['environmental_stress'] = ((df['Temperature'] < 15) | (df['Temperature'] > 35)).astype(int)
        
        # pH categories
        df['pH_category'] = pd.cut(df['pH'], bins=[0, 6.5, 7.5, 14], 
                                  labels=['Acidic', 'Neutral', 'Alkaline'])
        
        # Rainfall categories  
        df['rainfall_category'] = pd.cut(df['Rainfall'], bins=[0, 800, 1200, 2000, np.inf],
                                        labels=['Low', 'Medium', 'High', 'Very_High'])
        
        # Calculate safety index
        df['safety_index'] = 100 - (
            np.abs(df['pH'] - 7.0) * 10 +
            df['environmental_stress'] * 20 +
            np.maximum(0, (df['Rainfall'] - 1500) / 100) +
            np.maximum(0, (1000 - df['Rainfall']) / 100) +
            np.random.normal(0, 5, n_samples)
        )
        df['safety_index'] = np.clip(df['safety_index'], 0, 100)
        
        # Calculate risk levels
        df['risk_level'] = pd.cut(df['safety_index'], 
                                 bins=[0, 40, 60, 80, 100],
                                 labels=['Critical', 'High', 'Medium', 'Low'])
        
        return df
        
    def predict_safety(self, nitrogen, phosphorus, potassium, ph, rainfall, 
                      temperature, crop, soil_color, fertilizer):
        """Predict pesticide safety"""
        
        # Calculate derived features
        npk_ratio = (nitrogen + phosphorus + potassium) / 3
        environmental_stress = 1 if (temperature < 15 or temperature > 35) else 0
        
        # Categories
        if ph <= 6.5:
            ph_category = 'Acidic'
        elif ph <= 7.5:
            ph_category = 'Neutral' 
        else:
            ph_category = 'Alkaline'
            
        if rainfall <= 800:
            rainfall_category = 'Low'
        elif rainfall <= 1200:
            rainfall_category = 'Medium'
        elif rainfall <= 2000:
            rainfall_category = 'High'
        else:
            rainfall_category = 'Very_High'
        
        # Prepare input
        input_data = pd.DataFrame([{
            'Nitrogen': nitrogen,
            'Phosphorus': phosphorus,
            'Potassium': potassium,
            'pH': ph,
            'Rainfall': rainfall,
            'Temperature': temperature,
            'NPK_ratio': npk_ratio,
            'environmental_stress': environmental_stress,
            'Crop': crop,
            'Soil_color': soil_color,
            'Fertilizer': fertilizer,
            'pH_category': ph_category,
            'rainfall_category': rainfall_category
        }])
        
        # Encode categorical features
        feature_columns = ['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 
                          'Temperature', 'NPK_ratio', 'environmental_stress']
        
        for col in ['Crop', 'Soil_color', 'Fertilizer', 'pH_category', 'rainfall_category']:
            if col in self.label_encoders:
                try:
                    encoded_val = self.label_encoders[col].transform([input_data[col].iloc[0]])[0]
                except:
                    encoded_val = 0
                input_data[f'{col}_encoded'] = encoded_val
                feature_columns.append(f'{col}_encoded')
        
        # Scale and predict
        X = self.scaler.transform(input_data[feature_columns])
        
        safety_score = self.safety_model.predict(X)[0]
        risk_level = self.risk_classifier.predict(X)[0]
        
        return safety_score, risk_level

def generate_recommendations(nitrogen, phosphorus, potassium, ph, rainfall, 
                           temperature, crop, safety_score, risk_level):
    """Generate safety recommendations"""
    
    recommendations = []
    
    # Risk level recommendations
    if risk_level == 'Critical':
        recommendations.append("🚨 CRITICAL RISK: Immediate intervention required!")
        recommendations.append("• Avoid pesticide application until conditions improve")
        recommendations.append("• Implement emergency soil/crop protection measures")
    elif risk_level == 'High':
        recommendations.append("⚠️ HIGH RISK: Exercise extreme caution")
        recommendations.append("• Use reduced pesticide concentrations (50-75% of normal)")
        recommendations.append("• Increase monitoring frequency to daily")
    elif risk_level == 'Medium':
        recommendations.append("⚡ MEDIUM RISK: Standard precautions required")
        recommendations.append("• Follow recommended application rates")
        recommendations.append("• Monitor weather conditions closely")
    else:
        recommendations.append("✅ LOW RISK: Safe for standard application")
        recommendations.append("• Maintain current best practices")
    
    # Specific parameter recommendations
    if ph < 6.0:
        recommendations.append(f"• Soil too acidic (pH {ph:.1f}). Apply lime to raise pH")
    elif ph > 8.0:
        recommendations.append(f"• Soil too alkaline (pH {ph:.1f}). Apply sulfur to lower pH")
    
    if abs(nitrogen - phosphorus) > 30:
        recommendations.append("• NPK imbalance detected. Consider balanced fertilization")
    
    if temperature < 15:
        recommendations.append(f"• Low temperature ({temperature}°C) reduces pesticide efficacy")
    elif temperature > 35:
        recommendations.append(f"• High temperature ({temperature}°C) increases volatilization risk")
    
    if rainfall < 600:
        recommendations.append("• Low rainfall may concentrate pesticides in soil")
    elif rainfall > 1800:
        recommendations.append("• High rainfall may cause pesticide runoff")
    
    # Crop-specific advice
    high_risk_crops = ['Cotton', 'Tomato', 'Rice']
    if crop in high_risk_crops:
        recommendations.append(f"• {crop} requires extra monitoring due to higher pesticide sensitivity")
    
    return recommendations

def run_demo():
    """Run the Safefarm demo"""
    
    print("🌱 SAFEFARM - PESTICIDE SAFETY PREDICTION MODEL 🌱")
    print("Supporting SDG 3 (Good Health) & SDG 12 (Responsible Production)")
    print("="*60)
    
    # Initialize and train model
    demo = SafefarmDemo()
    demo.load_and_train_model()
    
    # Demo test cases
    test_cases = [
        {
            'name': 'Optimal Conditions (Expected: Low Risk)',
            'params': (85, 55, 105, 7.0, 1000, 25, 'Wheat', 'Black', 'NPK')
        },
        {
            'name': 'High Risk Scenario (Expected: High Risk)',
            'params': (120, 30, 80, 8.5, 2000, 38, 'Cotton', 'Red', 'Urea')
        },
        {
            'name': 'Moderate Conditions (Expected: Medium Risk)',
            'params': (70, 45, 90, 6.2, 800, 32, 'Rice', 'Brown', 'DAP')
        },
        {
            'name': 'Low Input Agriculture (Expected: Low-Medium Risk)',
            'params': (60, 40, 70, 6.8, 900, 22, 'Maize', 'Black', 'Organic')
        }
    ]
    
    print("\n📊 DEMONSTRATION WITH SAMPLE SCENARIOS:")
    print("="*60)
    
    for i, case in enumerate(test_cases, 1):
        name = case['name']
        nitrogen, phosphorus, potassium, ph, rainfall, temperature, crop, soil_color, fertilizer = case['params']
        
        print(f"\n{i}. {name}")
        print("-" * len(name))
        print(f"Parameters: N={nitrogen}, P={phosphorus}, K={potassium}, pH={ph}")
        print(f"           Rainfall={rainfall}mm, Temp={temperature}°C")
        print(f"           Crop={crop}, Soil={soil_color}, Fertilizer={fertilizer}")
        
        # Make prediction
        safety_score, risk_level = demo.predict_safety(
            nitrogen, phosphorus, potassium, ph, rainfall, temperature,
            crop, soil_color, fertilizer
        )
        
        print(f"\n🎯 RESULTS:")
        print(f"   Safety Index: {safety_score:.1f}/100")
        print(f"   Risk Level: {risk_level}")
        
        # Generate recommendations
        recommendations = generate_recommendations(
            nitrogen, phosphorus, potassium, ph, rainfall, temperature, 
            crop, safety_score, risk_level
        )
        
        print(f"\n📋 RECOMMENDATIONS:")
        for rec in recommendations[:4]:  # Show top 4 recommendations
            print(f"   {rec}")
    
    # Interactive option
    print("\n" + "="*60)
    print("💡 MODEL BENEFITS:")
    print("• Predicts pesticide safety before application")
    print("• Reduces environmental contamination risk")
    print("• Supports farmer decision-making")
    print("• Promotes sustainable agriculture practices")
    print("• Contributes to SDG 3 (Health) and SDG 12 (Sustainability)")
    
    print(f"\n✅ Safefarm Demo Completed Successfully!")
    print(f"📈 This model helps ensure safe pesticide usage for better health and environment!")

if __name__ == "__main__":
    run_demo()
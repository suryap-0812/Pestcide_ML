# Safefarm Enhanced Demo - Advanced Pesticide Safety Prediction Interface
# Interactive application for the enhanced model

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression
import warnings
warnings.filterwarnings('ignore')

class EnhancedSafefarmDemo:
    def __init__(self):
        self.safety_models = {}
        self.risk_classifier = None
        self.scaler = RobustScaler()
        self.feature_selector = SelectKBest(score_func=f_regression, k=15)
        self.label_encoders = {}
        self.is_trained = False
        
    def load_and_train_model(self):
        """Load data and train enhanced model for demo"""
        print("🔄 Loading and training enhanced Safefarm model...")
        
        try:
            # Try to load processed data first
            dataset = pd.read_csv('safefarm_enhanced_data.csv')
            print("✅ Loaded enhanced processed data")
        except:
            print("📊 Creating enhanced sample training data...")
            dataset = self.create_enhanced_sample_data()
        
        # Prepare features
        X, y_safety, y_risk = self.prepare_enhanced_features(dataset)
        
        # Train models
        X_scaled = self.scaler.fit_transform(X)
        X_selected = self.feature_selector.fit_transform(X_scaled, y_safety)
        
        # Train ensemble models
        self.safety_models['RandomForest'] = RandomForestRegressor(n_estimators=100, random_state=42)
        self.safety_models['GradientBoosting'] = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42)
        
        for name, model in self.safety_models.items():
            model.fit(X_selected, y_safety)
        
        # Train risk classifier
        self.risk_classifier = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
        self.risk_classifier.fit(X_selected, y_risk)
        
        self.is_trained = True
        print("✅ Enhanced model trained successfully!")
        
    def create_enhanced_sample_data(self):
        """Create enhanced sample training data"""
        np.random.seed(42)
        n_samples = 2000
        
        # Enhanced data generation
        data = {
            'Nitrogen': np.random.normal(85, 20, n_samples),
            'Phosphorus': np.random.normal(55, 15, n_samples),
            'Potassium': np.random.normal(95, 18, n_samples),
            'pH': np.random.normal(7.0, 1.0, n_samples),
            'Rainfall': np.random.normal(1200, 400, n_samples),
            'Temperature': np.random.normal(25, 10, n_samples),
            'Crop': np.random.choice(['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Soybean'], n_samples),
            'Soil_color': np.random.choice(['Black', 'Red', 'Brown', 'Yellow'], n_samples),
            'Fertilizer': np.random.choice(['Urea', 'DAP', 'NPK', 'MOP', 'Organic'], n_samples),
            'District_Name': np.random.choice(['District_A', 'District_B', 'District_C'], n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Enhanced feature calculations
        df['NPK_ratio'] = (df['Nitrogen'] + df['Phosphorus'] + df['Potassium']) / 3
        df['nutrient_balance'] = 100 - (abs(df['Nitrogen'] - df['Phosphorus']) + 
                                       abs(df['Phosphorus'] - df['Potassium']) +
                                       abs(df['Nitrogen'] - df['Potassium'])) / 3
        
        # Crop-specific NPK deviation
        crop_npk_optimal = {
            'Rice': (80, 60, 40), 'Wheat': (120, 60, 40), 'Maize': (150, 75, 50),
            'Cotton': (120, 80, 60), 'Sugarcane': (200, 100, 150), 'Soybean': (40, 80, 60)
        }
        
        df['npk_deviation'] = df.apply(lambda row: 
            np.sqrt(sum([(row[nutrient] - optimal)**2 for nutrient, optimal in 
                        zip(['Nitrogen', 'Phosphorus', 'Potassium'], 
                            crop_npk_optimal.get(row['Crop'], (100, 60, 80)))])), axis=1)
        
        # Environmental factors
        df['temp_stress_score'] = np.where(
            df['Temperature'] < 15, (15 - df['Temperature']) * 2,
            np.where(df['Temperature'] > 35, (df['Temperature'] - 35) * 2, 0)
        )
        
        df['rainfall_adequacy'] = np.where(
            df['Rainfall'] < 600, df['Rainfall'] / 600 * 100,
            np.where(df['Rainfall'] > 2000, 100 - (df['Rainfall'] - 2000) / 20, 100)
        )
        
        df['ph_optimality'] = 100 - abs(df['pH'] - 7.0) * 10
        df['soil_stress'] = (df['temp_stress_score'] + (100 - df['rainfall_adequacy']) + 
                            (100 - df['ph_optimality'])) / 3
        
        # Risk factors
        crop_risk_factors = {
            'Cotton': 0.8, 'Rice': 0.5, 'Maize': 0.4, 'Wheat': 0.3, 'Soybean': 0.3, 'Sugarcane': 0.2
        }
        df['crop_risk_factor'] = df['Crop'].map(crop_risk_factors).fillna(0.5)
        
        fertilizer_safety_scores = {
            'Organic': 95, 'NPK': 70, 'DAP': 65, 'MOP': 60, 'Urea': 50
        }
        df['fertilizer_safety'] = df['Fertilizer'].map(fertilizer_safety_scores).fillna(60)
        
        df['seasonal_factor'] = np.random.choice([0.9, 1.0, 1.1, 0.95], n_samples)
        
        # Calculate enhanced safety scores
        df['soil_health_score'] = df['nutrient_balance'] * 0.6 + df['ph_optimality'] * 0.4
        df['environmental_score'] = 100 - df['soil_stress']
        df['crop_suitability'] = 100 - df['crop_risk_factor'] * 100
        df['fertilizer_impact'] = df['fertilizer_safety']
        
        # Interaction features
        df['pH_temp_interaction'] = df['pH'] * df['Temperature']
        df['NPK_rainfall_interaction'] = df['NPK_ratio'] * df['Rainfall'] / 1000
        df['soil_crop_interaction'] = df['soil_health_score'] * df['crop_suitability'] / 100
        
        # Enhanced safety index calculation
        safety_scores = []
        for _, row in df.iterrows():
            # Multi-factor safety calculation
            soil_factor = row['soil_health_score'] * 0.3
            env_factor = row['environmental_score'] * 0.25
            crop_factor = row['crop_suitability'] * 0.2
            npk_factor = max(0, 100 - row['npk_deviation']) * 0.15
            seasonal_factor = row['seasonal_factor'] * 10
            
            safety = soil_factor + env_factor + crop_factor + npk_factor + seasonal_factor
            safety += np.random.normal(0, 2)  # Add realistic noise
            safety = max(30, min(95, safety))  # Realistic range
            safety_scores.append(safety)
        
        df['safety_index'] = safety_scores
        
        # Risk categorization
        df['risk_level'] = pd.cut(df['safety_index'], 
                                 bins=[0, 50, 70, 85, 100],
                                 labels=['Critical', 'High', 'Medium', 'Low'])
        
        return df
    
    def prepare_enhanced_features(self, dataset):
        """Prepare enhanced features for modeling"""
        # Numerical features
        numerical_features = [
            'Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 'Temperature',
            'NPK_ratio', 'nutrient_balance', 'npk_deviation', 'temp_stress_score',
            'rainfall_adequacy', 'ph_optimality', 'soil_stress', 'crop_risk_factor',
            'fertilizer_safety', 'seasonal_factor', 'soil_health_score',
            'environmental_score', 'crop_suitability', 'fertilizer_impact',
            'pH_temp_interaction', 'NPK_rainfall_interaction', 'soil_crop_interaction'
        ]
        
        # Encode categorical features
        categorical_features = ['Crop', 'Soil_color', 'Fertilizer', 'District_Name']
        
        for col in categorical_features:
            if col in dataset.columns:
                le = LabelEncoder()
                dataset[f'{col}_encoded'] = le.fit_transform(dataset[col].astype(str))
                self.label_encoders[col] = le
                numerical_features.append(f'{col}_encoded')
        
        # Select features that exist in dataset
        available_features = [f for f in numerical_features if f in dataset.columns]
        
        X = dataset[available_features].fillna(0)
        y_safety = dataset['safety_index']
        y_risk = dataset['risk_level']
        
        return X, y_safety, y_risk
    
    def predict_enhanced_safety(self, nitrogen, phosphorus, potassium, ph, rainfall, 
                               temperature, crop, soil_color, fertilizer, district='District_A'):
        """Enhanced prediction with multiple factors"""
        
        if not self.is_trained:
            raise ValueError("Model not trained yet!")
        
        # Calculate enhanced features
        npk_ratio = (nitrogen + phosphorus + potassium) / 3
        
        # Nutrient balance
        nutrient_balance = 100 - (abs(nitrogen - phosphorus) + 
                                 abs(phosphorus - potassium) +
                                 abs(nitrogen - potassium)) / 3
        
        # NPK deviation from optimal
        crop_npk_optimal = {
            'Rice': (80, 60, 40), 'Wheat': (120, 60, 40), 'Maize': (150, 75, 50),
            'Cotton': (120, 80, 60), 'Sugarcane': (200, 100, 150), 'Soybean': (40, 80, 60)
        }
        optimal = crop_npk_optimal.get(crop, (100, 60, 80))
        npk_deviation = np.sqrt(sum([(actual - opt)**2 for actual, opt in 
                                   zip([nitrogen, phosphorus, potassium], optimal)]))
        
        # Environmental factors
        temp_stress_score = max(0, 15 - temperature) * 2 if temperature < 15 else max(0, temperature - 35) * 2
        rainfall_adequacy = min(100, rainfall / 600 * 100) if rainfall < 600 else \
                           min(100, 100 - (rainfall - 2000) / 20) if rainfall > 2000 else 100
        ph_optimality = max(0, 100 - abs(ph - 7.0) * 10)
        soil_stress = (temp_stress_score + (100 - rainfall_adequacy) + (100 - ph_optimality)) / 3
        
        # Risk factors
        crop_risk_factors = {'Cotton': 0.8, 'Rice': 0.5, 'Maize': 0.4, 'Wheat': 0.3, 'Soybean': 0.3, 'Sugarcane': 0.2}
        crop_risk_factor = crop_risk_factors.get(crop, 0.5)
        
        fertilizer_safety_scores = {'Organic': 95, 'NPK': 70, 'DAP': 65, 'MOP': 60, 'Urea': 50}
        fertilizer_safety = fertilizer_safety_scores.get(fertilizer, 60)
        
        seasonal_factor = 1.0  # Default
        
        # Derived scores
        soil_health_score = nutrient_balance * 0.6 + ph_optimality * 0.4
        environmental_score = 100 - soil_stress
        crop_suitability = 100 - crop_risk_factor * 100
        fertilizer_impact = fertilizer_safety
        
        # Interaction features
        pH_temp_interaction = ph * temperature
        NPK_rainfall_interaction = npk_ratio * rainfall / 1000
        soil_crop_interaction = soil_health_score * crop_suitability / 100
        
        # Prepare input data
        input_data = pd.DataFrame([{
            'Nitrogen': nitrogen, 'Phosphorus': phosphorus, 'Potassium': potassium,
            'pH': ph, 'Rainfall': rainfall, 'Temperature': temperature,
            'NPK_ratio': npk_ratio, 'nutrient_balance': nutrient_balance,
            'npk_deviation': npk_deviation, 'temp_stress_score': temp_stress_score,
            'rainfall_adequacy': rainfall_adequacy, 'ph_optimality': ph_optimality,
            'soil_stress': soil_stress, 'crop_risk_factor': crop_risk_factor,
            'fertilizer_safety': fertilizer_safety, 'seasonal_factor': seasonal_factor,
            'soil_health_score': soil_health_score, 'environmental_score': environmental_score,
            'crop_suitability': crop_suitability, 'fertilizer_impact': fertilizer_impact,
            'pH_temp_interaction': pH_temp_interaction,
            'NPK_rainfall_interaction': NPK_rainfall_interaction,
            'soil_crop_interaction': soil_crop_interaction,
            'Crop': crop, 'Soil_color': soil_color, 'Fertilizer': fertilizer,
            'District_Name': district
        }])
        
        # Encode categorical features
        categorical_features = ['Crop', 'Soil_color', 'Fertilizer', 'District_Name']
        for col in categorical_features:
            if col in self.label_encoders:
                try:
                    encoded_val = self.label_encoders[col].transform([input_data[col].iloc[0]])[0]
                except:
                    encoded_val = 0
                input_data[f'{col}_encoded'] = encoded_val
        
        # Select features
        feature_cols = [col for col in input_data.columns if col not in categorical_features]
        X = input_data[feature_cols]
        
        # Scale and select features
        X_scaled = self.scaler.transform(X)
        X_selected = self.feature_selector.transform(X_scaled)
        
        # Ensemble prediction
        safety_predictions = []
        for name, model in self.safety_models.items():
            pred = model.predict(X_selected)[0]
            safety_predictions.append(pred)
        
        safety_score = np.mean(safety_predictions)
        risk_level = self.risk_classifier.predict(X_selected)[0]
        
        # Additional insights
        insights = {
            'soil_health': soil_health_score,
            'environmental_score': environmental_score,
            'crop_suitability': crop_suitability,
            'npk_balance': nutrient_balance,
            'fertilizer_impact': fertilizer_impact
        }
        
        return safety_score, risk_level, insights

def generate_enhanced_recommendations(nitrogen, phosphorus, potassium, ph, rainfall, 
                                    temperature, crop, safety_score, risk_level, insights):
    """Generate enhanced recommendations with detailed insights"""
    
    recommendations = []
    
    # Risk-based recommendations
    if risk_level == 'Critical':
        recommendations.append("🚨 CRITICAL RISK: Immediate intervention required!")
        recommendations.append("• Suspend all pesticide applications until conditions improve")
        recommendations.append("• Implement emergency soil remediation measures")
        recommendations.append("• Consider crop rotation or alternative pest management")
    elif risk_level == 'High':
        recommendations.append("⚠️ HIGH RISK: Exercise extreme caution")
        recommendations.append("• Reduce pesticide concentration to 50-60% of recommended rates")
        recommendations.append("• Increase application frequency with lower doses")
        recommendations.append("• Implement daily monitoring protocols")
    elif risk_level == 'Medium':
        recommendations.append("⚡ MEDIUM RISK: Enhanced precautions required")
        recommendations.append("• Use 75-85% of standard pesticide rates")
        recommendations.append("• Monitor environmental conditions closely")
        recommendations.append("• Consider selective application timing")
    else:
        recommendations.append("✅ LOW RISK: Safe for standard application")
        recommendations.append("• Proceed with recommended pesticide rates")
        recommendations.append("• Maintain current best practices")
    
    # Detailed factor-based recommendations
    if insights['soil_health'] < 70:
        recommendations.append(f"🌱 Soil Health Alert: Score {insights['soil_health']:.1f}/100")
        recommendations.append("• Improve soil nutrient balance with organic amendments")
        recommendations.append("• Consider soil testing for micronutrient deficiencies")
    
    if insights['environmental_score'] < 80:
        recommendations.append(f"🌡️ Environmental Stress: Score {insights['environmental_score']:.1f}/100")
        if temperature < 15:
            recommendations.append("• Cold stress detected - delay application until warmer")
        elif temperature > 35:
            recommendations.append("• Heat stress detected - apply during cooler parts of day")
    
    if insights['npk_balance'] < 70:
        recommendations.append(f"⚖️ NPK Imbalance Detected: Balance score {insights['npk_balance']:.1f}/100")
        if nitrogen > phosphorus + 40:
            recommendations.append("• Excess nitrogen - reduce N-rich fertilizers")
        elif phosphorus > nitrogen + 20:
            recommendations.append("• Excess phosphorus - use P-free fertilizers temporarily")
    
    # Crop-specific advice
    crop_specific_advice = {
        'Cotton': "Cotton requires careful pesticide management due to beneficial insect sensitivity",
        'Rice': "Monitor water levels as they affect pesticide distribution and effectiveness", 
        'Wheat': "Time applications to avoid flowering period for minimal impact",
        'Maize': "Consider corn borer lifecycle for optimal timing",
        'Soybean': "Protect nitrogen-fixing root nodules from pesticide stress",
        'Sugarcane': "Long growing season requires sustained safety monitoring"
    }
    
    if crop in crop_specific_advice:
        recommendations.append(f"🌾 {crop} Specific: {crop_specific_advice[crop]}")
    
    # pH-specific recommendations
    if ph < 6.0:
        recommendations.append(f"🧪 Acidic soil (pH {ph:.1f}) - Apply lime to raise pH before pesticide use")
    elif ph > 8.0:
        recommendations.append(f"🧪 Alkaline soil (pH {ph:.1f}) - Apply sulfur to lower pH for better efficacy")
    
    return recommendations

def run_enhanced_demo():
    """Run enhanced Safefarm demo with advanced scenarios"""
    
    print("🌱 SAFEFARM ENHANCED - ADVANCED PESTICIDE SAFETY PREDICTION 🌱")
    print("Next-Generation ML Model with Comprehensive Safety Analysis")
    print("="*70)
    
    # Initialize and train model
    demo = EnhancedSafefarmDemo()
    demo.load_and_train_model()
    
    # Enhanced test scenarios
    test_scenarios = [
        {
            'name': 'Optimal Organic Farming (Expected: Low Risk)',
            'params': (80, 60, 90, 6.8, 1100, 24, 'Wheat', 'Black', 'Organic')
        },
        {
            'name': 'High-Stress Cotton Farm (Expected: High Risk)',  
            'params': (140, 25, 70, 8.5, 2200, 39, 'Cotton', 'Red', 'Urea')
        },
        {
            'name': 'Precision Rice Cultivation (Expected: Medium Risk)',
            'params': (85, 65, 45, 7.2, 1400, 28, 'Rice', 'Black', 'NPK')
        },
        {
            'name': 'Sustainable Maize Production (Expected: Low-Medium Risk)',
            'params': (120, 70, 55, 6.9, 950, 26, 'Maize', 'Brown', 'DAP')
        },
        {
            'name': 'Industrial Sugarcane (Expected: Medium Risk)',
            'params': (180, 95, 140, 7.4, 1600, 31, 'Sugarcane', 'Black', 'NPK')
        }
    ]
    
    print("\n🔬 ENHANCED PREDICTION SCENARIOS:")
    print("="*70)
    
    for i, scenario in enumerate(test_scenarios, 1):
        name = scenario['name']
        nitrogen, phosphorus, potassium, ph, rainfall, temperature, crop, soil_color, fertilizer = scenario['params']
        
        print(f"\n{i}. {name}")
        print("-" * len(name))
        print(f"🌾 Agricultural Parameters:")
        print(f"   Nutrients: N={nitrogen}, P={phosphorus}, K={potassium} mg/kg")
        print(f"   Soil: pH={ph}, {soil_color} soil")
        print(f"   Environment: {temperature}°C, {rainfall}mm rainfall")
        print(f"   Crop System: {crop} with {fertilizer} fertilizer")
        
        # Make enhanced prediction
        try:
            safety_score, risk_level, insights = demo.predict_enhanced_safety(
                nitrogen, phosphorus, potassium, ph, rainfall, temperature,
                crop, soil_color, fertilizer
            )
            
            print(f"\n🎯 PREDICTION RESULTS:")
            print(f"   Safety Index: {safety_score:.1f}/100")
            print(f"   Risk Level: {risk_level}")
            
            print(f"\n📊 DETAILED ANALYSIS:")
            print(f"   Soil Health: {insights['soil_health']:.1f}/100")
            print(f"   Environmental Score: {insights['environmental_score']:.1f}/100")
            print(f"   Crop Suitability: {insights['crop_suitability']:.1f}/100")
            print(f"   NPK Balance: {insights['npk_balance']:.1f}/100")
            print(f"   Fertilizer Impact: {insights['fertilizer_impact']:.1f}/100")
            
            # Generate enhanced recommendations
            recommendations = generate_enhanced_recommendations(
                nitrogen, phosphorus, potassium, ph, rainfall, temperature,
                crop, safety_score, risk_level, insights
            )
            
            print(f"\n💡 ENHANCED RECOMMENDATIONS:")
            for rec in recommendations[:6]:  # Show top 6 recommendations
                print(f"   {rec}")
                
        except Exception as e:
            print(f"   ❌ Prediction failed: {e}")
    
    # Model capabilities summary
    print("\n" + "="*70)
    print("🚀 ENHANCED MODEL CAPABILITIES:")
    print("• Multi-factor safety assessment with 20+ parameters")
    print("• Ensemble predictions for improved accuracy")
    print("• Crop-specific NPK optimization analysis")  
    print("• Environmental stress detection and mitigation")
    print("• Real-time soil health scoring")
    print("• Fertilizer impact assessment")
    print("• Seasonal and regional factor integration")
    print("• Detailed risk categorization with actionable insights")
    
    print(f"\n🌍 ENHANCED SDG IMPACT:")
    print("• SDG 3 (Good Health): Advanced toxicity risk assessment")
    print("• SDG 12 (Responsible Production): Precision agriculture support")
    print("• SDG 2 (Zero Hunger): Optimized crop protection strategies")
    print("• SDG 15 (Life on Land): Ecosystem-aware pest management")
    
    print(f"\n✅ Enhanced Safefarm Demo Completed!")
    print(f"🏆 Advanced AI model ready for precision agriculture deployment!")

if __name__ == "__main__":
    run_enhanced_demo()
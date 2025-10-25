# SAFEFARM - Pesticide Safety Prediction Model (Complete)
# Domain: Machine Learning - Environmental Monitoring
# SDGs: SDG 3 (Good Health), SDG 12 (Responsible Production)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error
from sklearn.feature_selection import SelectKBest, f_regression
import warnings
warnings.filterwarnings('ignore')

print(" SAFEFARM - Pesticide Safety Prediction Model")
print("=" * 50)

# ================================
# 1. DATA LOADING & EXPLORATION
# ================================

# Load datasets
crop_fertilizer_df = pd.read_csv('data_sets/Crop and fertilizer dataset.csv')
pesticide_df = pd.read_csv('data_sets/Dataset.csv')

print(f" Crop & Fertilizer data: {crop_fertilizer_df.shape}")
print(f" Pesticide data: {pesticide_df.shape}")
print(f" Missing values: {crop_fertilizer_df.isnull().sum().sum()}")

# ================================
# 2. BASIC FEATURE ENGINEERING
# ================================

def create_basic_features(df):
    """Create basic engineered features"""
    df = df.copy()
    
    # NPK ratios and balance
    df['NPK_sum'] = df['Nitrogen'] + df['Phosphorus'] + df['Potassium']
    df['NP_ratio'] = df['Nitrogen'] / (df['Phosphorus'] + 1)
    df['NK_ratio'] = df['Nitrogen'] / (df['Potassium'] + 1)
    df['PK_ratio'] = df['Phosphorus'] / (df['Potassium'] + 1)
    
    # Categorical features
    df['pH_category'] = pd.cut(df['pH'], bins=[0, 6.5, 7.5, 14], 
                              labels=['Acidic', 'Neutral', 'Alkaline'])
    df['temp_category'] = pd.cut(df['Temperature'], 
                               bins=[0, 20, 30, 100], 
                               labels=['Cool', 'Moderate', 'Hot'])
    df['rainfall_category'] = pd.cut(df['Rainfall'],
                                   bins=[0, 800, 1500, 5000],
                                   labels=['Low', 'Medium', 'High'])
    
    # Nutrient balance (0-100 scale)
    optimal_n, optimal_p, optimal_k = 100, 50, 80
    df['nutrient_balance'] = 100 - abs(df['Nitrogen'] - optimal_n) - abs(df['Phosphorus'] - optimal_p) - abs(df['Potassium'] - optimal_k)
    df['nutrient_balance'] = df['nutrient_balance'].clip(0, 100)
    
    return df

# ================================
# 3. ENHANCED FEATURE ENGINEERING
# ================================

def create_enhanced_features(df):
    """Create advanced engineered features"""
    df = create_basic_features(df)
    
    # Advanced NPK interactions
    df['NPK_product'] = df['Nitrogen'] * df['Phosphorus'] * df['Potassium']
    df['NPK_geometric_mean'] = (df['Nitrogen'] * df['Phosphorus'] * df['Potassium']) ** (1/3)
    df['N_dominance'] = df['Nitrogen'] / df['NPK_sum']
    df['P_dominance'] = df['Phosphorus'] / df['NPK_sum']
    df['K_dominance'] = df['Potassium'] / df['NPK_sum']
    
    # Environmental stress indicators
    df['temp_stress'] = np.abs(df['Temperature'] - 25)
    df['ph_stress'] = np.abs(df['pH'] - 7.0)
    df['rainfall_stress'] = np.abs(df['Rainfall'] - 1250)
    df['total_stress'] = df['temp_stress'] + df['ph_stress'] + (df['rainfall_stress'] / 100)
    
    # Nutrient adequacy scores
    df['N_adequacy'] = 100 * np.exp(-((df['Nitrogen'] - 100) / 50) ** 2)
    df['P_adequacy'] = 100 * np.exp(-((df['Phosphorus'] - 50) / 25) ** 2)
    df['K_adequacy'] = 100 * np.exp(-((df['Potassium'] - 80) / 40) ** 2)
    df['overall_adequacy'] = (df['N_adequacy'] + df['P_adequacy'] + df['K_adequacy']) / 3
    
    # Environmental optimization
    df['temp_optimization'] = 100 * np.exp(-((df['Temperature'] - 25) / 10) ** 2)
    df['rainfall_optimization'] = 100 * np.exp(-((df['Rainfall'] - 1250) / 500) ** 2)
    df['ph_optimization'] = 100 * np.exp(-((df['pH'] - 7.0) / 1.5) ** 2)
    df['env_optimization'] = (df['temp_optimization'] + df['rainfall_optimization'] + df['ph_optimization']) / 3
    
    return df

# ================================
# 4. TARGET VARIABLE CREATION
# ================================

def create_safety_targets(df, enhanced=False):
    """Create safety index and risk level targets"""
    df = df.copy()
    
    if enhanced:
        # Enhanced multi-component safety assessment
        soil_health = (df['overall_adequacy'] + df['ph_optimization']) / 2
        environmental_score = df['env_optimization']
        nutrient_balance_score = df['nutrient_balance']
        stress_penalty = 100 - df['total_stress'].clip(0, 100)
        
        # Weighted safety index
        df['safety_index'] = (soil_health * 0.3 + environmental_score * 0.3 + 
                             nutrient_balance_score * 0.25 + stress_penalty * 0.15)
        
        # Store component scores
        df['soil_health'] = soil_health.clip(0, 100)
        df['environmental_score'] = environmental_score.clip(0, 100)
        df['nutrient_balance_score'] = nutrient_balance_score.clip(0, 100)
    else:
        # Basic safety assessment
        ph_score = 100 - abs(df['pH'] - 7.0) * 20
        temp_score = 100 - abs(df['Temperature'] - 25) * 3
        rainfall_score = df['Rainfall'].apply(lambda x: 100 if 1000 <= x <= 1500 else max(0, 100 - abs(x - 1250) * 0.05))
        
        df['safety_index'] = np.mean([ph_score.clip(0, 100), temp_score.clip(0, 100), 
                                     rainfall_score, df['nutrient_balance']], axis=0)
    
    df['safety_index'] = df['safety_index'].clip(0, 100)
    
    # Risk categories
    df['risk_level'] = pd.cut(df['safety_index'], 
                             bins=[0, 50, 70, 85, 100],
                             labels=['Critical', 'High', 'Medium', 'Low'])
    
    return df

# ================================
# 5. DATA PREPARATION
# ================================

def prepare_features(df, enhanced=False):
    """Prepare features for model training"""
    if enhanced:
        feature_columns = ['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 'Temperature',
                          'NPK_sum', 'NP_ratio', 'NK_ratio', 'PK_ratio', 'NPK_geometric_mean',
                          'N_dominance', 'P_dominance', 'K_dominance', 'temp_stress', 'ph_stress',
                          'total_stress', 'N_adequacy', 'P_adequacy', 'K_adequacy', 'overall_adequacy',
                          'temp_optimization', 'rainfall_optimization', 'ph_optimization', 'env_optimization']
    else:
        feature_columns = ['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 'Temperature',
                          'NPK_sum', 'NP_ratio', 'NK_ratio', 'PK_ratio', 'nutrient_balance']
    
    X = df[feature_columns].copy()
    
    # Encode categorical variables
    le_crop = LabelEncoder()
    le_soil = LabelEncoder()
    le_fert = LabelEncoder()
    
    X['Crop_encoded'] = le_crop.fit_transform(df['Crop'])
    X['Soil_color_encoded'] = le_soil.fit_transform(df['Soil_color'])
    X['Fertilizer_encoded'] = le_fert.fit_transform(df['Fertilizer'])
    
    return X, le_crop, le_soil, le_fert

# ================================
# 6. ENSEMBLE PREDICTION FUNCTIONS
# ================================

def ensemble_predict_regression(models, X):
    """Ensemble regression prediction"""
    predictions = np.array([model.predict(X) for model in models.values()])
    return np.mean(predictions, axis=0)

def ensemble_predict_classification(models, X):
    """Ensemble classification prediction using majority voting"""
    predictions = []
    for model in models.values():
        pred = model.predict(X)
        predictions.append(pred)
    
    predictions = np.array(predictions).T
    final_predictions = []
    for sample_preds in predictions:
        unique_preds, counts = np.unique(sample_preds, return_counts=True)
        majority_pred = unique_preds[np.argmax(counts)]
        final_predictions.append(majority_pred)
    
    return np.array(final_predictions)

# ================================
# 7. BASIC MODEL TRAINING
# ================================

print("\n TRAINING BASIC MODEL...")

# Prepare basic data
basic_data = create_basic_features(crop_fertilizer_df)
basic_data = create_safety_targets(basic_data, enhanced=False)

X_basic, le_crop_basic, le_soil_basic, le_fert_basic = prepare_features(basic_data, enhanced=False)
y_reg_basic = basic_data['safety_index']
y_clf_basic = basic_data['risk_level']

# Split data
X_train_b, X_test_b, y_reg_train_b, y_reg_test_b, y_clf_train_b, y_clf_test_b = train_test_split(
    X_basic, y_reg_basic, y_clf_basic, test_size=0.2, random_state=42)

# Train basic models
basic_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
basic_classifier = RandomForestClassifier(n_estimators=100, random_state=42)

basic_regressor.fit(X_train_b, y_reg_train_b)
basic_classifier.fit(X_train_b, y_clf_train_b)

# Evaluate basic models
y_reg_pred_b = basic_regressor.predict(X_test_b)
y_clf_pred_b = basic_classifier.predict(X_test_b)

basic_r2 = r2_score(y_reg_test_b, y_reg_pred_b)
basic_accuracy = accuracy_score(y_clf_test_b, y_clf_pred_b)

print(f" Basic Model - R²: {basic_r2:.3f}, Accuracy: {basic_accuracy:.3f}")

# ================================
# 8. ENHANCED MODEL TRAINING
# ================================

print("\n TRAINING ENHANCED MODEL...")

# Prepare enhanced data
enhanced_data = create_enhanced_features(crop_fertilizer_df)
enhanced_data = create_safety_targets(enhanced_data, enhanced=True)

X_enhanced, le_crop_enh, le_soil_enh, le_fert_enh = prepare_features(enhanced_data, enhanced=True)
y_reg_enhanced = enhanced_data['safety_index']
y_clf_enhanced = enhanced_data['risk_level']

# Feature selection
selector = SelectKBest(score_func=f_regression, k=15)
X_selected = selector.fit_transform(X_enhanced, y_reg_enhanced)
selected_features = X_enhanced.columns[selector.get_support()].tolist()

# Split data
X_train_e, X_test_e, y_reg_train_e, y_reg_test_e, y_clf_train_e, y_clf_test_e = train_test_split(
    X_selected, y_reg_enhanced, y_clf_enhanced, test_size=0.2, random_state=42)

# Train ensemble models
ensemble_regressors = {
    'rf': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    'gb': GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42),
    'ridge': Ridge(alpha=1.0, random_state=42)
}

ensemble_classifiers = {
    'rf': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    'gb': GradientBoostingClassifier(n_estimators=100, max_depth=6, random_state=42),
    'lr': LogisticRegression(random_state=42, max_iter=1000)
}

# Train models
for name, model in ensemble_regressors.items():
    model.fit(X_train_e, y_reg_train_e)

for name, model in ensemble_classifiers.items():
    model.fit(X_train_e, y_clf_train_e)

# Evaluate enhanced models
y_reg_pred_e = ensemble_predict_regression(ensemble_regressors, X_test_e)
y_clf_pred_e = ensemble_predict_classification(ensemble_classifiers, X_test_e)

enhanced_r2 = r2_score(y_reg_test_e, y_reg_pred_e)
enhanced_accuracy = accuracy_score(y_clf_test_e, y_clf_pred_e)

print(f"Enhanced Model - R²: {enhanced_r2:.3f}, Accuracy: {enhanced_accuracy:.3f}")

# ================================
# 9. PREDICTION FUNCTIONS
# ================================

def predict_basic_safety(nitrogen, phosphorus, potassium, ph, rainfall, temperature, 
                        crop, soil_color, fertilizer):
    """Predict safety using basic model"""
    input_data = pd.DataFrame({
        'Nitrogen': [nitrogen], 'Phosphorus': [phosphorus], 'Potassium': [potassium],
        'pH': [ph], 'Rainfall': [rainfall], 'Temperature': [temperature],
        'Crop': [crop], 'Soil_color': [soil_color], 'Fertilizer': [fertilizer]
    })
    
    input_data = create_basic_features(input_data)
    X, _, _, _ = prepare_features(input_data, enhanced=False)
    
    # Use trained encoders
    X['Crop_encoded'] = le_crop_basic.transform([crop])[0]
    X['Soil_color_encoded'] = le_soil_basic.transform([soil_color])[0]
    X['Fertilizer_encoded'] = le_fert_basic.transform([fertilizer])[0]
    
    safety_score = basic_regressor.predict(X)[0]
    risk_level = basic_classifier.predict(X)[0]
    
    return safety_score, risk_level

def predict_enhanced_safety(nitrogen, phosphorus, potassium, ph, rainfall, temperature,
                           crop, soil_color, fertilizer):
    """Predict safety using enhanced model with insights"""
    input_data = pd.DataFrame({
        'Nitrogen': [nitrogen], 'Phosphorus': [phosphorus], 'Potassium': [potassium],
        'pH': [ph], 'Rainfall': [rainfall], 'Temperature': [temperature],
        'Crop': [crop], 'Soil_color': [soil_color], 'Fertilizer': [fertilizer]
    })
    
    input_data = create_enhanced_features(input_data)
    input_data = create_safety_targets(input_data, enhanced=True)
    
    X_full, _, _, _ = prepare_features(input_data, enhanced=True)
    X_selected_input = selector.transform(X_full)
    
    safety_score = ensemble_predict_regression(ensemble_regressors, X_selected_input)[0]
    risk_level = ensemble_predict_classification(ensemble_classifiers, X_selected_input)[0]
    
    insights = {
        'soil_health': input_data['soil_health'].iloc[0],
        'environmental_score': input_data['environmental_score'].iloc[0],
        'crop_suitability': input_data['overall_adequacy'].iloc[0],
        'npk_balance': input_data['nutrient_balance_score'].iloc[0],
        'fertilizer_impact': 100 - input_data['total_stress'].iloc[0]
    }
    
    return safety_score, risk_level, insights

# ================================
# 10. DEMO PREDICTIONS
# ================================

print("\nDEMO PREDICTIONS:")
print("=" * 40)

# Test scenarios
scenarios = [
    ('Optimal Wheat', (120, 60, 80, 6.8, 1200, 24, 'Wheat', 'Black', 'NPK')),
    ('High-Risk Cotton', (150, 90, 120, 8.2, 800, 35, 'Cotton', 'Red', 'Urea')),
    ('Moderate Rice', (100, 45, 70, 7.0, 1500, 28, 'Rice', 'Alluvial', 'DAP'))
]

for name, params in scenarios:
    print(f"\n {name}:")
    
    try:
        # Basic prediction
        basic_score, basic_risk = predict_basic_safety(*params)
        print(f"   Basic Model: {basic_score:.1f}/100, Risk: {basic_risk}")
        
        # Enhanced prediction
        enh_score, enh_risk, insights = predict_enhanced_safety(*params)
        print(f"   Enhanced Model: {enh_score:.1f}/100, Risk: {enh_risk}")
        print(f"   Insights: Soil={insights['soil_health']:.1f}, Env={insights['environmental_score']:.1f}")
        
    except Exception as e:
        print(f"   Error: {e}")

# ================================
# 11. RESULTS VISUALIZATION
# ================================

plt.figure(figsize=(15, 10))

# Model comparison
plt.subplot(2, 3, 1)
models = ['Basic', 'Enhanced']
accuracies = [basic_accuracy, enhanced_accuracy]
plt.bar(models, accuracies, color=['lightblue', 'lightgreen'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center')

plt.subplot(2, 3, 2)
r2_scores = [basic_r2, enhanced_r2]
plt.bar(models, r2_scores, color=['lightcoral', 'gold'])
plt.title('R² Score Comparison')
plt.ylabel('R² Score')
for i, v in enumerate(r2_scores):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center')

# Feature importance
plt.subplot(2, 3, 3)
if len(selected_features) > 0:
    feature_importance = ensemble_regressors['rf'].feature_importances_
    top_features = sorted(zip(selected_features, feature_importance), 
                         key=lambda x: x[1], reverse=True)[:8]
    features, importances = zip(*top_features)
    plt.barh(range(len(features)), importances)
    plt.yticks(range(len(features)), features)
    plt.title('Top Features (Enhanced Model)')

# Dataset distribution
plt.subplot(2, 3, 4)
crop_counts = crop_fertilizer_df['Crop'].value_counts().head(8)
plt.bar(crop_counts.index, crop_counts.values, color='lightgreen')
plt.title('Top Crops Distribution')
plt.xticks(rotation=45)

plt.subplot(2, 3, 5)
soil_counts = crop_fertilizer_df['Soil_color'].value_counts()
plt.pie(soil_counts.values, labels=soil_counts.index, autopct='%1.1f%%')
plt.title('Soil Color Distribution')

plt.subplot(2, 3, 6)
risk_dist = enhanced_data['risk_level'].value_counts()
plt.bar(risk_dist.index, risk_dist.values, color='orange')
plt.title('Risk Level Distribution')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('safefarm_complete_results.png', dpi=300, bbox_inches='tight')
plt.show()

# ================================
# 12. FINAL SUMMARY
# ================================

print("\n SAFEFARM PROJECT COMPLETE!")
print("=" * 50)
print(f" BASIC MODEL: R²={basic_r2:.3f}, Accuracy={basic_accuracy:.3f}")
print(f" ENHANCED MODEL: R²={enhanced_r2:.3f}, Accuracy={enhanced_accuracy:.3f}")
print(f" IMPROVEMENT: +{((enhanced_accuracy - basic_accuracy) * 100):.1f}% accuracy")
print(f" DATASET: {len(enhanced_data):,} samples processed")
print(f" FEATURES: {len(selected_features)} optimized features")
print("\n SDG IMPACT: Promoting safer, sustainable agriculture")
print(" Ready for production use!")

# Save models and data
print("\n Saving models and results...")
import pickle

# Save basic model
with open('safefarm_basic_model.pkl', 'wb') as f:
    pickle.dump({
        'regressor': basic_regressor,
        'classifier': basic_classifier,
        'encoders': (le_crop_basic, le_soil_basic, le_fert_basic)
    }, f)

# Save enhanced model
with open('safefarm_enhanced_model.pkl', 'wb') as f:
    pickle.dump({
        'regressors': ensemble_regressors,
        'classifiers': ensemble_classifiers,
        'selector': selector,
        'selected_features': selected_features,
        'encoders': (le_crop_enh, le_soil_enh, le_fert_enh)
    }, f)

# Save processed data
enhanced_data.to_csv('safefarm_complete_data.csv', index=False)

print(" All files saved successfully!")
print("\n Your Safefarm project is complete and ready!")

# Original Raw Data:        11 columns
#  Core Input Features:       9 features
#  Basic Model:              13 features  
#  Enhanced Full:            27 features
#  Enhanced Optimized:       15 features (selected)
#  Target Variables:          2 outputs
#  Component Scores:          3 insights
#  Final Dataset:           ~35+ total columns
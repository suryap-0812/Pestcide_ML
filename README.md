# SAFEFARM - Pesticide Safety Prediction Model

## 🌱 Project Overview

**Safefarm** is an AI/ML-powered pesticide safety prediction system that determines whether pesticide usage levels are within safe limits based on environmental and agricultural parameters. This project directly supports:

- **SDG 3**: Good Health and Well-being
- **SDG 12**: Responsible Consumption and Production

## 🎯 Problem Statement

Develop a regression/classification model that predicts whether pesticide usage levels are within safe limits based on parameters like:
- Chemical type
- Concentration
- Soil condition  
- Crop type
- Environmental factors

## 📊 Dataset Analysis

### Dataset 1: Crop and Fertilizer Dataset (4,513 records)
- **Features**: District, Soil color, NPK levels, pH, Rainfall, Temperature, Crop, Fertilizer
- **Crops**: 16 types (Sugarcane, Rice, Cotton, Wheat, Maize, etc.)
- **Fertilizers**: 19 types (Urea, DAP, NPK, MOP, Organic, etc.)

### Dataset 2: Pesticide Usage Dataset (5,393 records)
- **Features**: Area, Pesticide types, Usage patterns, Efficiency groups
- **Pesticide Types**: 32 categories including Insecticides, Herbicides, Fungicides
- **Efficiency Groups**: Over-spenders, Vulnerable, Efficient, Hidden Gems

## 🔬 Model Architecture

### Feature Engineering
1. **NPK Ratio**: Nutrient balance indicator
2. **pH Classification**: Acidic/Neutral/Alkaline soil categories
3. **Environmental Stress**: Temperature-based stress indicator
4. **Rainfall Categories**: Low/Medium/High/Very High
5. **Safety Index**: Composite score (0-100) based on multiple factors

### Machine Learning Models

#### 1. Safety Index Regression Model
- **Algorithm**: Random Forest Regressor
- **Performance**: 
  - R² Score: 0.712
  - RMSE: 5.50
  - Mean Squared Error: 30.20

#### 2. Risk Level Classification Model  
- **Algorithm**: Random Forest Classifier
- **Performance**:
  - Overall Accuracy: 75%
  - Risk Categories: Critical, High, Medium, Low
  - Weighted F1-Score: 0.75

## 🎯 Model Output

### Safety Index Score (0-100)
- **80-100**: Low Risk (Safe for standard application)
- **60-79**: Medium Risk (Standard precautions required)
- **40-59**: High Risk (Extreme caution needed)
- **0-39**: Critical Risk (Immediate intervention required)

### Risk Level Classification
- **Low**: 62.3% of samples
- **Medium**: 35.4% of samples  
- **High**: 2.1% of samples
- **Critical**: 0.2% of samples

## 📈 Key Findings

### Crop Safety Analysis
- **Highest Risk Crops**: Cotton (72.5 avg safety), Maize (74.9)
- **Safest Crops**: Masoor (91.5 avg safety), Groundnut (89.9)
- **High-Risk Instances**: Cotton (52), Maize (29), Rice (12)

### Soil Health Impact
- **Acidic Soil**: 82.8 average safety index
- **Neutral Soil**: 83.2 average safety index
- **Alkaline Soil**: 68.5 average safety index (highest risk)

### Feature Importance
Top factors affecting pesticide safety:
1. Soil pH levels
2. NPK nutrient balance
3. Temperature conditions
4. Rainfall patterns
5. Crop type sensitivity

## 🛡️ Safety Recommendations

### Risk-Based Guidelines
- **Critical Risk**: Postpone pesticide application, implement IPM
- **High Risk**: Use 50-75% of normal concentrations, daily monitoring
- **Medium Risk**: Follow standard rates, monitor weather conditions
- **Low Risk**: Maintain best practices, standard application safe

### Parameter-Specific Advice
- **pH Management**: Maintain 6.5-7.5 for optimal safety
- **NPK Balance**: Monitor nutrient ratios to reduce pesticide dependency
- **Temperature**: Avoid application during extreme temperatures (<15°C or >35°C)
- **Rainfall**: Adjust timing based on precipitation patterns

## 🔧 Technical Implementation

### Organized Project Structure
```
📁 Pesti_ml/
├── � basic/                          # Basic Model (R²=0.712, 75% accuracy)
│   ├── 🤖 safefarm_model.py          # Main training script
│   ├── 🎮 safefarm_demo_standalone.py # Demo application
│   ├── � safefarm_model.pkl          # Trained model (generated)
│   ├── 📄 safefarm_processed_data.csv # Processed data (generated)
│   ├── �📈 safefarm_model_results.png  # Visualizations (generated)
│   └── 📖 README.md                   # Basic model documentation
├── 📂 enhanced/                       # Enhanced Model (86% accuracy, ensemble)
│   ├── 🤖 safefarm_enhanced_model.py  # Advanced training script
│   ├── 🎮 safefarm_enhanced_demo.py   # Advanced demo application
│   ├── 💾 safefarm_enhanced_model.pkl # Ensemble model (generated)
│   ├── 📄 safefarm_enhanced_data.csv  # Enhanced data (generated)
│   ├── � safefarm_enhanced_results.png # Advanced visualizations (generated)
│   └── 📖 README.md                   # Enhanced model documentation
├── 📂 common/                         # Shared Utilities
│   ├── 📊 analyze_data.py             # Dataset exploration
│   ├── ✅ validate_project.py         # Project validation
│   └── 📖 README.md                   # Utilities documentation
├── 📂 data_sets/                      # Original Datasets
│   ├── 📊 Crop and fertilizer dataset.csv
│   └── 📊 Dataset.csv
└── 📖 Documentation Files (README.md, USAGE_GUIDE.md, etc.)
```

### Key Dependencies
```python
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

## 🚀 Usage

### Basic Model (Learning & Development)
```bash
cd basic
python safefarm_model.py              # Train basic model
python safefarm_demo_standalone.py    # Run basic demo
```

### Enhanced Model (Production Ready)
```bash
cd enhanced
python safefarm_enhanced_model.py     # Train advanced model
python safefarm_enhanced_demo.py      # Run advanced demo
```

### Utilities & Validation
```bash
cd common
python analyze_data.py                # Analyze datasets
python validate_project.py            # Validate project
```

### Making Predictions
```python
from safefarm_demo_standalone import SafefarmDemo

demo = SafefarmDemo()
demo.load_and_train_model()

safety_score, risk_level = demo.predict_safety(
    nitrogen=85, phosphorus=55, potassium=105,
    ph=7.0, rainfall=1000, temperature=25,
    crop='Wheat', soil_color='Black', fertilizer='NPK'
)
```

## 📊 Visualization Results

The model generates comprehensive visualizations including:
1. Safety index distribution
2. Risk level pie chart
3. Actual vs predicted scatter plot
4. Feature importance rankings
5. Confusion matrix for classification
6. Crop-wise safety analysis

## 🌍 Impact on SDGs

### SDG 3: Good Health and Well-being
- Reduces exposure to harmful pesticide residues
- Protects farmer and consumer health
- Minimizes contamination of food products
- Supports preventive healthcare through safer agriculture

### SDG 12: Responsible Consumption and Production
- Promotes sustainable pesticide usage
- Reduces environmental contamination
- Optimizes resource utilization
- Encourages precision agriculture practices

## 🔮 Future Enhancements

1. **Real-time Weather Integration**: Connect with weather APIs for live conditions
2. **Mobile Application**: Develop farmer-friendly mobile interface
3. **IoT Sensor Integration**: Connect with soil and weather sensors
4. **Regional Customization**: Adapt models for specific geographic regions
5. **Multi-language Support**: Expand accessibility for global farmers

## 📞 Project Deliverables

✅ **Regression Model**: Predicts safety index scores (0-100)  
✅ **Classification Model**: Categorizes risk levels (Critical/High/Medium/Low)  
✅ **Interactive Demo**: User-friendly prediction interface  
✅ **Comprehensive Analysis**: Detailed crop and soil safety insights  
✅ **Visualization Dashboard**: Complete model performance visualization  
✅ **Safety Recommendations**: Actionable guidelines for farmers  

## 🏆 Model Performance Summary

| Metric | Regression Model | Classification Model |
|--------|-----------------|---------------------|
| Primary Score | R² = 0.712 | Accuracy = 75% |
| Error Rate | RMSE = 5.50 | Weighted F1 = 0.75 |
| Model Type | Random Forest | Random Forest |
| Features | 13 engineered | 13 engineered |

---

**Safefarm** represents a significant step towards sustainable agriculture, combining machine learning with environmental science to ensure safer pesticide usage for healthier communities and ecosystems. 🌱💚
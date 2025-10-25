# SAFEFARM - Usage Guide (Organized Structure)

## � Project Structure

```
📁 Pesti_ml/
├── 📂 basic/                          # Basic model (R²=0.712, 75% accuracy)
│   ├── safefarm_model.py
│   ├── safefarm_demo_standalone.py
│   └── README.md
├── 📂 enhanced/                       # Enhanced model (86% accuracy, ensemble)
│   ├── safefarm_enhanced_model.py
│   ├── safefarm_enhanced_demo.py
│   └── README.md
├── 📂 common/                         # Shared utilities
│   ├── analyze_data.py
│   ├── validate_project.py
│   └── README.md
├── 📂 data_sets/                      # Original datasets
│   ├── Crop and fertilizer dataset.csv
│   └── Dataset.csv
└── 📖 Documentation files (README.md, USAGE_GUIDE.md, etc.)
```

## 🚀 Getting Started

### **BASIC MODEL (Good for Learning):**
```bash
cd basic
python safefarm_model.py          # Train basic model
python safefarm_demo_standalone.py # Run basic demo
```

### **🆕 ENHANCED MODEL (Recommended for Production):**
```bash
cd enhanced
python safefarm_enhanced_model.py  # Train advanced model
python safefarm_enhanced_demo.py   # Run advanced demo
```

### **COMMON UTILITIES:**
```bash
cd common
python analyze_data.py             # Analyze datasets
python validate_project.py         # Validate entire project
```

## 🎯 Making Predictions

### Basic Model Example:
```bash
cd basic
```
```python
from safefarm_demo_standalone import SafefarmDemo

# Initialize and train basic model
demo = SafefarmDemo()
demo.load_and_train_model()

# Make prediction
safety_score, risk_level = demo.predict_safety(
    nitrogen=85, phosphorus=55, potassium=105,
    ph=7.0, rainfall=1000, temperature=25,
    crop='Wheat', soil_color='Black', fertilizer='NPK'
)

print(f"Safety Score: {safety_score:.1f}/100")
print(f"Risk Level: {risk_level}")
```

### 🆕 Enhanced Model Example (Recommended):
```bash
cd enhanced
```
```python
from safefarm_enhanced_demo import EnhancedSafefarmDemo

# Initialize enhanced model
demo = EnhancedSafefarmDemo()
demo.load_and_train_model()

# Make enhanced prediction with detailed insights
safety_score, risk_level, insights = demo.predict_enhanced_safety(
    nitrogen=120, phosphorus=70, potassium=55,
    ph=6.9, rainfall=950, temperature=26,
    crop='Maize', soil_color='Brown', fertilizer='DAP'
)

print(f"Safety Score: {safety_score:.1f}/100")
print(f"Risk Level: {risk_level}")
print(f"Soil Health: {insights['soil_health']:.1f}/100")
print(f"Environmental Score: {insights['environmental_score']:.1f}/100")
print(f"Crop Suitability: {insights['crop_suitability']:.1f}/100")
```

## 📊 Understanding Results

### Safety Index (0-100)
- **90-100**: Excellent safety conditions
- **80-89**: Good safety, standard practices
- **70-79**: Moderate safety, monitor closely
- **60-69**: Increased risk, extra precautions
- **50-59**: High risk, reduce application
- **<50**: Critical risk, avoid application

### Risk Levels
- **Low**: Safe for standard pesticide application
- **Medium**: Standard precautions required
- **High**: Extreme caution, reduced concentrations
- **Critical**: Immediate intervention required

## 🌱 Input Parameters Guide

### Soil Nutrients (mg/kg)
- **Nitrogen**: 50-150 (typical range)
- **Phosphorus**: 30-80 (typical range)  
- **Potassium**: 60-120 (typical range)

### Environmental Conditions
- **pH**: 5.0-9.0 (6.5-7.5 optimal)
- **Rainfall**: 400-2500mm (1000-1500mm optimal)
- **Temperature**: 10-45°C (20-30°C optimal)

### Categorical Inputs
- **Crops**: Rice, Wheat, Maize, Cotton, Sugarcane, Soybean, etc.
- **Soil Colors**: Black, Red, Brown, Yellow, Alluvial
- **Fertilizers**: Urea, DAP, NPK, MOP, Organic, Compost

## 🔧 Troubleshooting

### Common Issues:
1. **Module not found**: 
   - Ensure virtual environment is activated
   - Make sure you're in the correct folder (basic/ or enhanced/)
2. **File not found**: 
   - Run from the appropriate subdirectory
   - Check that datasets are in data_sets/ folder
3. **Prediction errors**: 
   - Check input parameter ranges
   - Ensure model is trained first
4. **Model loading issues**: 
   - Re-run training script to regenerate models

### Folder Navigation:
- **For basic model**: Always `cd basic` first
- **For enhanced model**: Always `cd enhanced` first  
- **For utilities**: Use `cd common` first
- **For data**: Data files remain in root `data_sets/` folder

### Required Files by Folder:
**Root**: `data_sets/Crop and fertilizer dataset.csv`, `data_sets/Dataset.csv`
**Basic**: Training generates `.pkl`, `.csv`, `.png` files
**Enhanced**: Training generates enhanced versions of output files

## 📈 Model Performance

### Basic Model:
- **Accuracy**: 75% for risk classification
- **R² Score**: 0.712 for safety index regression
- **Features**: 13 engineered parameters

### 🆕 Enhanced Model:
- **Accuracy**: 86% for risk classification (**+11% improvement**)
- **R² Score**: 0.511 (ensemble optimized for reliability)
- **Features**: 27 → 15 selected (advanced feature engineering)
- **Models**: Ensemble of Random Forest + Gradient Boosting + Ridge
- **Insights**: Multi-dimensional safety breakdown

## 🌍 Impact
This model supports:
- **SDG 3**: Good Health and Well-being
- **SDG 12**: Responsible Consumption and Production

---
✅ **Ready to use for pesticide safety assessment!**
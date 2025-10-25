# SAFEFARM BASIC MODEL

## 📝 Overview
This folder contains the basic version of the Safefarm pesticide safety prediction model.

## 📁 Files
- **`safefarm_model.py`** - Main model training script
- **`safefarm_demo_standalone.py`** - Interactive demo application
- **`safefarm_model.pkl`** - Trained model (generated after training)
- **`safefarm_processed_data.csv`** - Processed dataset (generated after training)
- **`safefarm_model_results.png`** - Visualization results (generated after training)

## 🚀 Quick Start

### 1. Train the Basic Model
```bash
cd basic
python safefarm_model.py
```

### 2. Run the Demo
```bash
python safefarm_demo_standalone.py
```

## 📊 Model Performance
- **R² Score**: 0.712 for safety index regression
- **Accuracy**: 75% for risk level classification
- **Features**: 13 engineered parameters
- **Algorithm**: Random Forest (Regression + Classification)

## 🎯 Capabilities
- Predicts safety index scores (0-100)
- Categorizes risk levels (Low/Medium/High/Critical)
- Provides basic safety recommendations
- Uses soil, weather, and crop parameters

## 💡 Use Case
Perfect for:
- Learning machine learning concepts
- Basic agricultural safety assessment
- Quick prototyping and testing
- Educational demonstrations
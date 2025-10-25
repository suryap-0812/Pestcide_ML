from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any
import pandas as pd
import numpy as np
import pickle
import uvicorn
from datetime import datetime

# Import your model functions from Smain.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Smain import (
    create_basic_features, 
    create_enhanced_features, 
    create_safety_targets, 
    prepare_features,
    ensemble_predict_regression,
    ensemble_predict_classification
)

# Initialize FastAPI app
app = FastAPI(
    title="Safefarm Pesticide Safety API",
    description="AI-powered pesticide safety prediction for sustainable agriculture",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware to allow web UI connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Global variables to store models
models_loaded = False
basic_models = None
enhanced_models = None

# ================================
# PYDANTIC MODELS FOR INPUT/OUTPUT
# ================================

class PredictionInput(BaseModel):
    """Input model for pesticide safety prediction"""
    nitrogen: float = Field(..., ge=0, le=300, description="Nitrogen content (mg/kg)")
    phosphorus: float = Field(..., ge=0, le=200, description="Phosphorus content (mg/kg)")
    potassium: float = Field(..., ge=0, le=300, description="Potassium content (mg/kg)")
    ph: float = Field(..., ge=4.0, le=10.0, description="Soil pH (4.0-10.0)")
    rainfall: float = Field(..., ge=0, le=5000, description="Annual rainfall (mm)")
    temperature: float = Field(..., ge=-10, le=50, description="Average temperature (°C)")
    crop: str = Field(..., description="Crop type (e.g., Wheat, Rice, Cotton)")
    soil_color: str = Field(..., description="Soil color (e.g., Black, Red, Brown)")
    fertilizer: str = Field(..., description="Fertilizer type (e.g., NPK, Urea, DAP)")
    
    class Config:
        schema_extra = {
            "example": {
                "nitrogen": 120,
                "phosphorus": 60,
                "potassium": 80,
                "ph": 6.8,
                "rainfall": 1200,
                "temperature": 24,
                "crop": "Wheat",
                "soil_color": "Black",
                "fertilizer": "NPK"
            }
        }

class BasicPredictionOutput(BaseModel):
    """Output model for basic prediction"""
    safety_score: float = Field(..., description="Safety score (0-100)")
    risk_level: str = Field(..., description="Risk level (Low/Medium/High/Critical)")
    model_type: str = "Basic"
    timestamp: str

class EnhancedPredictionOutput(BaseModel):
    """Output model for enhanced prediction"""
    safety_score: float = Field(..., description="Safety score (0-100)")
    risk_level: str = Field(..., description="Risk level (Low/Medium/High/Critical)")
    insights: Dict[str, float] = Field(..., description="Detailed component scores")
    recommendations: list = Field(..., description="Safety recommendations")
    model_type: str = "Enhanced"
    timestamp: str

class ModelStatus(BaseModel):
    """Model status response"""
    status: str
    basic_model_loaded: bool
    enhanced_model_loaded: bool
    available_crops: list
    available_soils: list
    available_fertilizers: list

# ================================
# UTILITY FUNCTIONS
# ================================

def load_models():
    """Load trained models from pickle files"""
    global models_loaded, basic_models, enhanced_models
    
    try:
        # Load basic model
        with open('safefarm_basic_model.pkl', 'rb') as f:
            basic_models = pickle.load(f)
        
        # Load enhanced model
        with open('safefarm_enhanced_model.pkl', 'rb') as f:
            enhanced_models = pickle.load(f)
        
        models_loaded = True
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def get_recommendations(risk_level: str, insights: Dict[str, float] = None) -> list:
    """Generate recommendations based on risk level and insights"""
    recommendations = []
    
    if risk_level == 'Low':
        recommendations = [
            "Safe to proceed with standard pesticide application",
            "Continue current farming practices",
            "Monitor conditions regularly for any changes"
        ]
    elif risk_level == 'Medium':
        recommendations = [
            "Use standard precautions during pesticide application",
            "Monitor soil and crop conditions regularly",
            "Consider organic alternatives if available"
        ]
    elif risk_level == 'High':
        recommendations = [
            "Exercise extreme caution with pesticide use",
            "Consider reducing pesticide concentration by 20-30%",
            "Improve soil conditions before application",
            "Use protective equipment during application"
        ]
    else:  # Critical
        recommendations = [
            "AVOID pesticide application under current conditions",
            "Address soil and environmental issues immediately",
            "Consult agricultural experts before proceeding",
            "Consider alternative pest management strategies"
        ]
    
    # Add specific recommendations based on insights
    if insights:
        if insights.get('soil_health', 100) < 60:
            recommendations.append("Improve soil health with organic matter")
        if insights.get('environmental_score', 100) < 70:
            recommendations.append("Wait for better environmental conditions")
        if insights.get('npk_balance', 100) < 65:
            recommendations.append("Balance nutrient levels before application")
    
    return recommendations

def validate_input_values(data: PredictionInput):
    """Validate input values against available options"""
    valid_crops = ['Wheat', 'Rice', 'Cotton', 'Maize', 'Sugarcane', 'Pulses', 'Millets', 'Oil seeds', 'Tobacco', 'Paddy', 'Barley', 'Ground Nuts']
    valid_soils = ['Black', 'Red', 'Alluvial', 'Brown', 'Clayey', 'Sandy', 'Loamy']
    valid_fertilizers = ['NPK', 'Urea', 'DAP', 'MOP', 'SSP', 'Organic', 'Compost']
    
    if data.crop not in valid_crops:
        raise HTTPException(status_code=400, detail=f"Invalid crop. Available: {valid_crops}")
    if data.soil_color not in valid_soils:
        raise HTTPException(status_code=400, detail=f"Invalid soil color. Available: {valid_soils}")
    if data.fertilizer not in valid_fertilizers:
        raise HTTPException(status_code=400, detail=f"Invalid fertilizer. Available: {valid_fertilizers}")

# ================================
# API ENDPOINTS
# ================================

@app.on_event("startup")
async def startup_event():
    """Load models when API starts"""
    print("Starting Safefarm API...")
    success = load_models()
    if success:
        print("Models loaded successfully!")
    else:
        print("Failed to load models")

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Welcome to Safefarm Pesticide Safety API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=ModelStatus)
async def health_check():
    """Health check endpoint"""
    return ModelStatus(
        status="healthy" if models_loaded else "models_not_loaded",
        basic_model_loaded=basic_models is not None,
        enhanced_model_loaded=enhanced_models is not None,
        available_crops=['Wheat', 'Rice', 'Cotton', 'Maize', 'Sugarcane', 'Pulses', 'Millets', 'Oil seeds', 'Tobacco', 'Paddy', 'Barley', 'Ground Nuts'],
        available_soils=['Black', 'Red', 'Alluvial', 'Brown', 'Clayey', 'Sandy', 'Loamy'],
        available_fertilizers=['NPK', 'Urea', 'DAP', 'MOP', 'SSP', 'Organic', 'Compost']
    )

@app.post("/predict/basic", response_model=BasicPredictionOutput)
async def predict_basic(data: PredictionInput):
    """Basic model prediction endpoint"""
    if not models_loaded or basic_models is None:
        raise HTTPException(status_code=503, detail="Basic model not loaded")
    
    try:
        validate_input_values(data)
        
        input_data = pd.DataFrame({
            'Nitrogen': [data.nitrogen],
            'Phosphorus': [data.phosphorus],
            'Potassium': [data.potassium],
            'pH': [data.ph],
            'Rainfall': [data.rainfall],
            'Temperature': [data.temperature],
            'Crop': [data.crop],
            'Soil_color': [data.soil_color],
            'Fertilizer': [data.fertilizer]
        })
        
        input_data = create_basic_features(input_data)
        X, _, _, _ = prepare_features(input_data, enhanced=False)
        
        le_crop, le_soil, le_fert = basic_models['encoders']
        X['Crop_encoded'] = le_crop.transform([data.crop])[0]
        X['Soil_color_encoded'] = le_soil.transform([data.soil_color])[0]
        X['Fertilizer_encoded'] = le_fert.transform([data.fertilizer])[0]
        
        safety_score = float(basic_models['regressor'].predict(X)[0])
        risk_level = str(basic_models['classifier'].predict(X)[0])
        
        return BasicPredictionOutput(
            safety_score=round(safety_score, 2),
            risk_level=risk_level,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict/enhanced", response_model=EnhancedPredictionOutput)
async def predict_enhanced(data: PredictionInput):
    """Enhanced model prediction endpoint"""
    if not models_loaded or enhanced_models is None:
        raise HTTPException(status_code=503, detail="Enhanced model not loaded")
    
    try:
        validate_input_values(data)
        
        input_data = pd.DataFrame({
            'Nitrogen': [data.nitrogen],
            'Phosphorus': [data.phosphorus],
            'Potassium': [data.potassium],
            'pH': [data.ph],
            'Rainfall': [data.rainfall],
            'Temperature': [data.temperature],
            'Crop': [data.crop],
            'Soil_color': [data.soil_color],
            'Fertilizer': [data.fertilizer]
        })
        
        input_data = create_enhanced_features(input_data)
        input_data = create_safety_targets(input_data, enhanced=True)
        
        X_full, _, _, _ = prepare_features(input_data, enhanced=True)
        X_selected = enhanced_models['selector'].transform(X_full)
        
        safety_score = float(ensemble_predict_regression(enhanced_models['regressors'], X_selected)[0])
        risk_level = str(ensemble_predict_classification(enhanced_models['classifiers'], X_selected)[0])
        
        insights = {
            'soil_health': round(float(input_data['soil_health'].iloc[0]), 2),
            'environmental_score': round(float(input_data['environmental_score'].iloc[0]), 2),
            'crop_suitability': round(float(input_data['overall_adequacy'].iloc[0]), 2),
            'npk_balance': round(float(input_data['nutrient_balance_score'].iloc[0]), 2),
            'fertilizer_impact': round(float(100 - input_data['total_stress'].iloc[0]), 2)
        }
        
        recommendations = get_recommendations(risk_level, insights)
        
        return EnhancedPredictionOutput(
            safety_score=round(safety_score, 2),
            risk_level=risk_level,
            insights=insights,
            recommendations=recommendations,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(data_list: list[PredictionInput]):
    """Batch prediction endpoint"""
    if not models_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    if len(data_list) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 predictions per batch")
    
    results = []
    for i, data in enumerate(data_list):
        try:
            result = await predict_enhanced(data)
            results.append({"index": i, "prediction": result, "status": "success"})
        except Exception as e:
            results.append({"index": i, "error": str(e), "status": "error"})
    
    return {"batch_results": results, "processed": len(results)}

# ================================
# RUN THE APPLICATION
# ================================

if __name__ == "__main__":
    print("Starting Safefarm FastAPI Server...")
    uvicorn.run(
        "safefarm_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

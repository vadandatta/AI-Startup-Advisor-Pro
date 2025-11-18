import pandas as pd
import json
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def create_proper_metadata():
    """Create proper metadata with states and categories from the dataset"""
    
    # Load your dataset
    df = pd.read_csv("data/startup_data.csv")
    
    # Clean the data (same as in train_model.py)
    df = df[['funding_total_usd', 'relationships', 'funding_rounds', 
             'avg_participants', 'category_code', 'state_code', 
             'has_VC', 'has_angel', 'is_top500', 'status']].copy()
    
    # Get unique states and categories
    states = sorted(df['state_code'].dropna().unique().tolist())
    categories = sorted(df['category_code'].dropna().unique().tolist())
    
    # Create proper metadata
    metadata = {
        "states": states,
        "categories": categories,
        "numeric_features": ['funding_total_usd', 'relationships', 'funding_rounds', 
                            'avg_participants', 'has_VC', 'has_angel', 'is_top500'],
        "categorical_features": ['category_code', 'state_code'],
        "version": "1.0.0"
    }
    
    # Save metadata
    with open("model/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print("✅ Metadata created successfully!")
    print(f"📊 States: {len(states)} states")
    print(f"📊 Categories: {len(categories)} categories")
    print(f"📍 Sample states: {states[:5]}")
    print(f"🏢 Sample categories: {categories[:5]}")
    
    return metadata

if __name__ == "__main__":
    create_proper_metadata()
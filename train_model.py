import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib
import json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

class StartupModelTrainer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = None
        self.preprocessor = None
        self.history = None
        
    def load_and_prepare_data(self):
        """Load and prepare the dataset with robust column handling"""
        print("Loading dataset...")
        df = pd.read_csv(self.data_path)
        
        print(f"Original columns: {list(df.columns)}")
        
        # Define expected columns
        expected_columns = [
            'funding_total_usd', 'relationships', 'funding_rounds', 
            'avg_participants', 'category_code', 'state_code', 
            'has_VC', 'has_angel', 'is_top500', 'status'
        ]
        
        # Check which columns are available
        available_columns = [col for col in expected_columns if col in df.columns]
        missing_columns = [col for col in expected_columns if col not in df.columns]
        
        if missing_columns:
            print(f"Missing columns: {missing_columns}")
        
        df = df[available_columns].copy()
        
        # Map target variable
        df['status'] = df['status'].apply(lambda x: 1 if 'acquir' in str(x).lower() else 0)
        
        print(f"Dataset loaded: {df.shape}")
        print(f"Target distribution:\n{df['status'].value_counts(normalize=True)}")
        print(f"Using columns: {available_columns}")
        
        return df
    
    def create_preprocessor(self, df):
        """Create preprocessing pipeline with exact feature names"""
        # Define features exactly as they appear in the dataset
        numeric_features = ['funding_total_usd', 'relationships', 'funding_rounds', 
                           'avg_participants', 'has_VC', 'has_angel', 'is_top500']
        categorical_features = ['category_code', 'state_code']
        
        # Only use features that exist in the dataframe
        numeric_features = [feat for feat in numeric_features if feat in df.columns]
        categorical_features = [feat for feat in categorical_features if feat in df.columns]
        
        print(f"Numeric features: {numeric_features}")
        print(f"Categorical features: {categorical_features}")
        
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )
        
        return preprocessor, numeric_features, categorical_features
    
    def build_model(self, input_dim):
        """Build neural network model"""
        model = Sequential([
            Dense(128, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(32, activation='relu'),
            Dropout(0.1),
            
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def create_metadata(self, df, numeric_features, categorical_features):
        """Create comprehensive metadata with exact feature names"""
        # Get unique values for categorical features
        states = sorted(df['state_code'].dropna().unique().tolist()) if 'state_code' in df.columns else []
        categories = sorted(df['category_code'].dropna().unique().tolist()) if 'category_code' in df.columns else []
        
        metadata = {
            "states": states,
            "categories": categories,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "input_dim": None,
            "classes": ["Failure", "Success"],
            "version": "1.0.0",
            "feature_names": numeric_features + categorical_features
        }
        
        return metadata
    
    def train(self, test_size=0.2, random_state=42):
        """Train the model"""
        # Load data
        df = self.load_and_prepare_data()
        
        if df.empty:
            raise ValueError("No data available after preprocessing")
        
        # Create preprocessor
        self.preprocessor, numeric_features, categorical_features = self.create_preprocessor(df)
        
        # Prepare features and target
        X = df[numeric_features + categorical_features]
        y = df['status']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Fit preprocessor
        X_train_trans = self.preprocessor.fit_transform(X_train)
        X_test_trans = self.preprocessor.transform(X_test)
        
        print(f"Data transformed. Training features: {X_train_trans.shape}")
        
        # Build and train model
        self.model = self.build_model(X_train_trans.shape[1])
        
        # Callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train_trans, y_train,
            epochs=50,
            batch_size=32,
            validation_data=(X_test_trans, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        self.evaluate_model(X_test_trans, y_test)
        
        # Create and save metadata
        metadata = self.create_metadata(df, numeric_features, categorical_features)
        metadata["input_dim"] = X_train_trans.shape[1]
        
        # Save artifacts
        self.save_artifacts(metadata)
        
        return self.history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        # Predictions
        y_pred_proba = self.model.predict(X_test).ravel()
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Metrics
        accuracy = np.mean(y_pred == y_test)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print("\nModel Evaluation:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"Classification Report:\n{classification_report(y_test, y_pred)}")
        
        return accuracy, roc_auc
    
    def save_artifacts(self, metadata):
        """Save model and metadata"""
        os.makedirs("model", exist_ok=True)
        
        # Save model
        self.model.save("model/startup_model.h5")
        
        # Save preprocessor
        joblib.dump(self.preprocessor, "model/preprocessor.joblib")
        
        # Save metadata
        with open("model/metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        print("Model artifacts saved successfully!")
        print(f"Metadata includes {len(metadata['states'])} states and {len(metadata['categories'])} categories")

if __name__ == "__main__":
    # Initialize and train model
    trainer = StartupModelTrainer("data/startup_data.csv")
    history = trainer.train()
    
    print("Model training completed successfully!")
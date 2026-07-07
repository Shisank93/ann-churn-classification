import argparse
import sys
import os
import tensorflow as tf
from src.config_manager import ConfigManager
from src.preprocess import DataPreprocessor
from src.train import train_model
from src.evaluate import evaluate_model

def main():
    parser = argparse.ArgumentParser(description="End-to-End ANN Customer Churn Pipeline")
    parser.add_argument("--preprocess", action="store_true", help="Run only the data preprocessing step")
    parser.add_argument("--train", action="store_true", help="Run only the model training step")
    parser.add_argument("--evaluate", action="store_true", help="Run only the model evaluation step")
    
    args = parser.parse_args()
    
    # If no flags are provided, run the entire pipeline
    run_all = not (args.preprocess or args.train or args.evaluate)
    
    config_manager = ConfigManager()
    preprocessor = DataPreprocessor(config_manager)
    
    X_train, X_test, y_train, y_test = None, None, None, None
    model = None
    history = None
    
    # --- 1. PREPROCESSING ---
    if args.preprocess or run_all:
        print("\n>>> Running Preprocessing Step...")
        X_train, X_test, y_train, y_test = preprocessor.fit_transform_pipeline()
    
    # --- 2. TRAINING ---
    if args.train or run_all:
        print("\n>>> Running Model Training Step...")
        # Load preprocessed data if not already in memory
        if X_train is None:
            try:
                X_train, X_test, y_train, y_test = preprocessor.load_preprocessed_data()
            except FileNotFoundError as e:
                print(f"Error: {e}. Running preprocessing automatically first.")
                X_train, X_test, y_train, y_test = preprocessor.fit_transform_pipeline()
        
        model, history = train_model(X_train, y_train, X_test, y_test, config_manager)
        
    # --- 3. EVALUATION ---
    if args.evaluate or run_all:
        print("\n>>> Running Model Evaluation Step...")
        # Load preprocessed data if not in memory
        if X_test is None:
            try:
                _, X_test, _, y_test = preprocessor.load_preprocessed_data()
            except FileNotFoundError as e:
                print(f"Error: {e}. Running preprocessing automatically first.")
                X_train, X_test, y_train, y_test = preprocessor.fit_transform_pipeline()
                
        # Load model if not in memory
        if model is None:
            model_path = config_manager.get_absolute_path(config_manager.get_artifacts_config()["model_path"])
            if os.path.exists(model_path):
                print(f"Loading trained model from {model_path}...")
                model = tf.keras.models.load_model(model_path)
            else:
                if run_all or args.train:
                    # This shouldn't happen as training just finished
                    print("Error: Model was not saved correctly during training.")
                    sys.exit(1)
                else:
                    print(f"Error: Trained model not found at {model_path}. Running training automatically first.")
                    if X_train is None:
                        X_train, X_test, y_train, y_test = preprocessor.load_preprocessed_data()
                    model, history = train_model(X_train, y_train, X_test, y_test, config_manager)
                    
        evaluate_model(model, X_test, y_test, history, config_manager)
        
    print("\n>>> Pipeline step completed successfully!")

if __name__ == "__main__":
    main()

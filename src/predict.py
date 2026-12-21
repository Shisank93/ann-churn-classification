import os
import pickle
import pandas as pd
import tensorflow as tf
from src.config_manager import ConfigManager

class ChurnPredictor:
    """Predictor pipeline for churn classification."""
    def __init__(self, config_manager: ConfigManager = None):
        if config_manager is None:
            config_manager = ConfigManager()
            
        self.config_manager = config_manager
        self.artifacts_config = config_manager.get_artifacts_config()
        
        # Resolve artifact paths
        self.model_path = config_manager.get_absolute_path(self.artifacts_config["model_path"])
        self.gender_encoder_path = config_manager.get_absolute_path(self.artifacts_config["gender_encoder_path"])
        self.geo_encoder_path = config_manager.get_absolute_path(self.artifacts_config["geo_encoder_path"])
        self.scaler_path = config_manager.get_absolute_path(self.artifacts_config["scaler_path"])
        
        # Load pipeline components
        self.model = self._load_model()
        self.gender_encoder = self._load_pickle(self.gender_encoder_path, "Gender LabelEncoder")
        self.geo_encoder = self._load_pickle(self.geo_encoder_path, "Geography OneHotEncoder")
        self.scaler = self._load_pickle(self.scaler_path, "StandardScaler")

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at: {self.model_path}. Run training first.")
        return tf.keras.models.load_model(self.model_path)

    def _load_pickle(self, path, name):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} artifact not found at: {path}. Run preprocessing first.")
        with open(path, "rb") as f:
            return pickle.load(f)

    def get_gender_categories(self):
        """Returns classes supported by the gender encoder."""
        return list(self.gender_encoder.classes_)

    def get_geography_categories(self):
        """Returns geography categories supported by the one-hot encoder."""
        return list(self.geo_encoder.categories_[0])

    def predict(self, input_features: dict) -> tuple:
        """
        Predicts churn probability for a single customer.
        
        Parameters:
        input_features (dict): A dictionary containing:
            - CreditScore (int)
            - Geography (str)
            - Gender (str)
            - Age (int)
            - Tenure (int)
            - Balance (float)
            - NumOfProducts (int)
            - HasCrCard (int: 0/1)
            - IsActiveMember (int: 0/1)
            - EstimatedSalary (float)
            
        Returns:
        probability (float): predicted churn probability.
        is_churn (bool): True if probability > 0.5, else False.
        """
        # 1. Transform Gender
        gender_encoded = self.gender_encoder.transform([input_features["Gender"]])[0]
        
        # 2. Construct base feature DataFrame
        df_base = pd.DataFrame({
            "CreditScore": [input_features["CreditScore"]],
            "Gender": [gender_encoded],
            "Age": [input_features["Age"]],
            "Tenure": [input_features["Tenure"]],
            "Balance": [input_features["Balance"]],
            "NumOfProducts": [input_features["NumOfProducts"]],
            "HasCrCard": [input_features["HasCrCard"]],
            "IsActiveMember": [input_features["IsActiveMember"]],
            "EstimatedSalary": [input_features["EstimatedSalary"]]
        })
        
        # 3. Transform Geography
        df_geo_input = pd.DataFrame([input_features["Geography"]], columns=["Geography"])
        geo_encoded = self.geo_encoder.transform(df_geo_input)
        df_geo = pd.DataFrame(
            geo_encoded,
            columns=self.geo_encoder.get_feature_names_out(["Geography"])
        )
        
        # 4. Concatenate base features and one-hot geography
        df_final = pd.concat([df_base.reset_index(drop=True), df_geo], axis=1)
        
        # 5. Scale features
        expected = getattr(self.scaler, "feature_names_in_", None)
        if expected is not None:
            df_final = df_final.loc[:, list(expected)]
        scaled_features = self.scaler.transform(df_final)
        
        # 6. Predict probability
        prediction = self.model.predict(scaled_features, verbose=0)
        probability = float(prediction[0][0])
        
        return probability, probability > 0.5

import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from src.config_manager import ConfigManager

class DataPreprocessor:
    """Class to preprocess customer churn data."""
    def __init__(self, config_manager: ConfigManager):
        self.config_manager = config_manager
        self.data_config = config_manager.get_data_config()
        self.artifacts_config = config_manager.get_artifacts_config()
        
        # Resolve absolute paths
        self.raw_data_path = config_manager.get_absolute_path(self.data_config["raw_path"])
        self.gender_encoder_path = config_manager.get_absolute_path(self.artifacts_config["gender_encoder_path"])
        self.geo_encoder_path = config_manager.get_absolute_path(self.artifacts_config["geo_encoder_path"])
        self.scaler_path = config_manager.get_absolute_path(self.artifacts_config["scaler_path"])

    def load_raw_data(self) -> pd.DataFrame:
        """Loads raw Churn Modelling CSV file."""
        if not os.path.exists(self.raw_data_path):
            raise FileNotFoundError(f"Raw data file not found at: {self.raw_data_path}")
        return pd.read_csv(self.raw_data_path)

    def fit_transform_pipeline(self) -> tuple:
        """Runs the entire preprocessing pipeline and saves training artifacts."""
        df = self.load_raw_data()
        
        # 1. Drop unnecessary columns
        cols_to_drop = ["RowNumber", "CustomerId", "Surname"]
        df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors="ignore")
        
        # 2. Encode Gender
        label_encode_gender = LabelEncoder()
        df["Gender"] = label_encode_gender.fit_transform(df["Gender"])
        
        # 3. One-hot Encode Geography
        onehot_encode_geo = OneHotEncoder(sparse_output=False)
        geo_encoded = onehot_encode_geo.fit_transform(df[["Geography"]])
        geo_cols = onehot_encode_geo.get_feature_names_out(["Geography"])
        geo_df = pd.DataFrame(geo_encoded, columns=geo_cols, index=df.index)
        
        # Concat geography columns and drop raw Geography column
        df = pd.concat([df.drop(columns=["Geography"]), geo_df], axis=1)
        
        # 4. Save Encoders
        os.makedirs(os.path.dirname(self.gender_encoder_path), exist_ok=True)
        with open(self.gender_encoder_path, "wb") as f:
            pickle.dump(label_encode_gender, f)
            
        with open(self.geo_encoder_path, "wb") as f:
            pickle.dump(onehot_encode_geo, f)
            
        # 5. Separate features and target
        X = df.drop(columns=["Exited"])
        y = df["Exited"]
        
        # 6. Train-Test Split
        test_size = self.data_config.get("test_size", 0.2)
        random_state = self.data_config.get("random_state", 42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # 7. Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 8. Save Scaler
        with open(self.scaler_path, "wb") as f:
            pickle.dump(scaler, f)
            
        # 9. Save preprocessed arrays
        import numpy as np
        artifacts_dir = os.path.dirname(self.scaler_path)
        np.save(os.path.join(artifacts_dir, "X_train.npy"), X_train_scaled)
        np.save(os.path.join(artifacts_dir, "X_test.npy"), X_test_scaled)
        np.save(os.path.join(artifacts_dir, "y_train.npy"), y_train.values)
        np.save(os.path.join(artifacts_dir, "y_test.npy"), y_test.values)
            
        print("Data preprocessed successfully. Encoders and scaler saved to artifacts.")
        return X_train_scaled, X_test_scaled, y_train, y_test

    def load_preprocessed_data(self) -> tuple:
        """Loads preprocessed datasets from npy files if they exist."""
        import numpy as np
        artifacts_dir = os.path.dirname(self.scaler_path)
        X_train_path = os.path.join(artifacts_dir, "X_train.npy")
        X_test_path = os.path.join(artifacts_dir, "X_test.npy")
        y_train_path = os.path.join(artifacts_dir, "y_train.npy")
        y_test_path = os.path.join(artifacts_dir, "y_test.npy")
        
        if all(os.path.exists(p) for p in [X_train_path, X_test_path, y_train_path, y_test_path]):
            return (
                np.load(X_train_path),
                np.load(X_test_path),
                np.load(y_train_path),
                np.load(y_test_path)
            )
        else:
            raise FileNotFoundError("Preprocessed npy files not found. Run fit_transform_pipeline first.")


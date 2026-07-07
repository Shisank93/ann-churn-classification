import os
import yaml

class ConfigManager:
    """Manages reading and validation of config.yaml."""
    def __init__(self, config_path=None):
        if config_path is None:
            # Locate config.yaml relative to this file (../../config/config.yaml)
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(base_dir, "config", "config.yaml")
        
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self):
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found at: {self.config_path}")
        with open(self.config_path, "r") as f:
            try:
                return yaml.safe_load(f)
            except yaml.YAMLError as exc:
                raise ValueError(f"Error parsing YAML file: {exc}")

    def get_data_config(self):
        return self.config.get("data", {})

    def get_training_config(self):
        return self.config.get("training", {})

    def get_artifacts_config(self):
        return self.config.get("artifacts", {})
        
    def get_absolute_path(self, relative_path):
        """Converts configuration relative paths to absolute paths based on project root."""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base_dir, relative_path)

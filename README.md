# ANN Customer Churn Classification Pipeline

This project builds a modular Artificial Neural Network (ANN) classification pipeline to predict customer churn using bank customer demographics. It replaces the experimental notebook and refactors the serving application into clean, modular python components.

## Directory Structure

```
annclassification/
│
├── config/                 # Central configuration directory
│   └── config.yaml        # Holds data splits, training parameters & path configurations
│
├── src/                    # Pipeline source code package
│   ├── __init__.py
│   ├── config_manager.py   # Config parser and path resolver
│   ├── preprocess.py       # Data cleaning, encoding, train/test split, scaling
│   ├── model.py            # Neural network architecture definition (Keras Sequential)
│   ├── train.py            # Model compilation and training logic with callbacks
│   ├── evaluate.py         # Evaluation reports and saved plots
│   └── predict.py          # Clean prediction pipeline interface for model serving
│
├── artifacts/              # All generated pipeline outputs (Git-ignored)
│   ├── label_encode_gender.pkl
│   ├── label_encode_geography.pkl
│   ├── scaler.pkl
│   ├── X_train.npy, etc.   # Intermediate preprocessed datasets
│   ├── model.h5            # Saved trained ANN model
│   └── evaluation_metrics/ # Confusion matrix, classification report, loss curves
│
├── logs/                   # TensorBoard training log directories (Git-ignored)
├── main.py                 # Pipeline runner (runs preprocess -> train -> evaluate)
├── app.py                  # Streamlit user interface
├── Churn_Modelling.csv     # Raw input dataset
└── requirements.txt        # Project dependencies
```

---

## Getting Started

### 1. Setup Environment
Ensure your Python version is supported by TensorFlow. It is recommended to use a virtual environment:
```bash
# Create virtual environment (if not already done)
python3 -m venv venv
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Configure Pipeline Settings
All hyperparameter tuning and file paths are centralized in [config/config.yaml](config/config.yaml). You can customize features like epochs, learning rate, and split ratios there.

### 3. Run Pipeline Orchestration
You can run the end-to-end pipeline in one go, or run steps individually:

* **End-to-End Pipeline (Recommended):**
  ```bash
  python main.py
  ```
  This runs preprocessing, training, and evaluation in sequence.

* **Individual Steps:**
  ```bash
  # Preprocessing only (saves encoders, scaler, and npy arrays to artifacts/)
  python main.py --preprocess

  # Train only (loads preprocessed arrays and saves model.h5)
  python main.py --train

  # Evaluate only (generates curves and writes classification metrics)
  python main.py --evaluate
  ```

---

## Monitoring and Metrics

### 1. Visual Evaluations
After running the pipeline, check the [artifacts/evaluation_metrics/](artifacts/evaluation_metrics) folder:
* `classification_report.txt`: Precision, Recall, F1 score, and overall test accuracy.
* `confusion_matrix.png`: Heatmap showing true positive, true negative, false positive, and false negative predictions.
* `learning_curves.png`: Training vs. Validation Loss and Accuracy curves.

### 2. TensorBoard Logs
To visualize training performance dynamically:
```bash
tensorboard --logdir logs
```
Then open `http://localhost:6006` in your browser.

---

## Model Serving (Streamlit UI)

Launch the web application to run real-time user-driven prediction scenarios:
```bash
streamlit run app.py
```
Input customer parameters in the dashboard (e.g., Credit Score, Geography, Age, Tenure, Balance, etc.) and click **Predict Churn** to view predictions.


## Evaluation protocol
Training uses a stratified train/test split and reserves validation data from the training partition for early stopping. Retrain before reporting updated metrics. The existing saved artifacts may predate these changes. Model scores are not independently calibrated; this is an educational project, not a production banking decision system.

## Demo
[Streamlit application](https://ann-churn-classification-r3dvr6bqnpknjfxrjz9uzy.streamlit.app/)

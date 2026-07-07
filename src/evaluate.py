import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.config_manager import ConfigManager

def evaluate_model(model, X_test, y_test, history, config_manager: ConfigManager):
    """Evaluates the model on test data, prints metrics, and saves training/evaluation plots."""
    artifacts_config = config_manager.get_artifacts_config()
    evaluation_dir = config_manager.get_absolute_path(artifacts_config.get("evaluation_dir", "artifacts/evaluation_metrics"))
    os.makedirs(evaluation_dir, exist_ok=True)
    
    # 1. Predict and get metrics
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()
    
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Test Loss:     {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("-"*50)
    
    report = classification_report(y_test, y_pred)
    print("Classification Report:")
    print(report)
    print("="*50)
    
    # Save classification report to text file
    report_path = os.path.join(evaluation_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("ANN Classification Report\n")
        f.write("="*30 + "\n")
        f.write(f"Test Loss: {loss:.4f}\n")
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
        f.write(report)
    
    # 2. Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Not Churn (0)", "Churn (1)"], 
                yticklabels=["Not Churn (0)", "Churn (1)"])
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    
    cm_plot_path = os.path.join(evaluation_dir, "confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    
    # 3. Learning Curves (Loss & Accuracy)
    if history is not None and hasattr(history, 'history'):
        hist = history.history
        
        # Loss Curve
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(hist["loss"], label="Train Loss")
        if "val_loss" in hist:
            plt.plot(hist["val_loss"], label="Val Loss")
        plt.title("Loss Curve")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        
        # Accuracy Curve
        plt.subplot(1, 2, 2)
        plt.plot(hist["accuracy"], label="Train Accuracy")
        if "val_accuracy" in hist:
            plt.plot(hist["val_accuracy"], label="Val Accuracy")
        plt.title("Accuracy Curve")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        
        plt.tight_layout()
        learning_curve_path = os.path.join(evaluation_dir, "learning_curves.png")
        plt.savefig(learning_curve_path, dpi=300)
        plt.close()
        
    print(f"Evaluation metrics and plots saved successfully in: {evaluation_dir}")

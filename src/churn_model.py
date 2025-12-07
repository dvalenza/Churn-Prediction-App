"""
Neural network model for customer churn prediction.
Implements a feedforward neural network with proper architecture for churn prediction.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Optional
import joblib
import os

class ChurnPredictor:
    def __init__(self, 
                 input_dim: int,
                 hidden_layers: list = [64, 32],
                 dropout_rate: float = 0.3,
                 learning_rate: float = 0.001,
                 random_seed: int = 42):
        """
        Initialize the churn prediction neural network.
        
        Args:
            input_dim: Number of input features
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
            random_seed: Random seed for reproducibility
        """
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        
        # Set seeds for reproducibility
        tf.random.set_seed(random_seed)
        np.random.seed(random_seed)
        
        self.model = None
        self.history = None
        self.is_trained = False
    
    def build_model(self) -> keras.Model:
        """Build the feedforward neural network architecture"""
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Dense(
            self.hidden_layers[0],
            activation='relu',
            input_shape=(self.input_dim,),
            kernel_regularizer=keras.regularizers.l2(0.001)
        ))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Hidden layers
        for units in self.hidden_layers[1:]:
            model.add(layers.Dense(
                units,
                activation='relu',
                kernel_regularizer=keras.regularizers.l2(0.001)
            ))
            model.add(layers.Dropout(self.dropout_rate))
        
        # Output layer (sigmoid for binary classification)
        model.add(layers.Dense(1, activation='sigmoid'))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        return model
    
    def train(self, 
              X_train: np.ndarray, 
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 32,
              early_stopping_patience: int = 10,
              verbose: int = 1) -> Dict:
        """
        Train the neural network model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            epochs: Maximum number of training epochs
            batch_size: Training batch size
            early_stopping_patience: Early stopping patience
            verbose: Verbosity level
            
        Returns:
            Dictionary with training history and metrics
        """
        if self.model is None:
            self.build_model()
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        else:
            # Use 20% of training data for validation
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=self.random_seed, stratify=y_train
            )
            validation_data = (X_val, y_val)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=verbose
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=verbose
            )
        ]
        
        # Handle class imbalance with class weights
        class_weights = self._calculate_class_weights(y_train)
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=verbose
        )
        
        self.is_trained = True
        
        # Evaluate on validation set
        val_predictions = self.model.predict(X_val)
        val_pred_binary = (val_predictions > 0.5).astype(int)
        
        # Calculate metrics
        val_auc = roc_auc_score(y_val, val_predictions)
        val_accuracy = np.mean(val_pred_binary.flatten() == y_val)
        
        training_results = {
            'history': self.history.history,
            'val_auc': val_auc,
            'val_accuracy': val_accuracy,
            'best_epoch': len(self.history.history['loss']) - early_stopping_patience,
            'final_val_loss': min(self.history.history['val_loss'])
        }
        
        print(f"\nTraining completed!")
        print(f"Best epoch: {training_results['best_epoch']}")
        print(f"Validation AUC: {val_auc:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        
        return training_results
    
    def _calculate_class_weights(self, y: np.ndarray) -> Dict:
        """Calculate class weights to handle imbalanced data"""
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y)
        weights = compute_class_weight('balanced', classes=classes, y=y)
        return dict(zip(classes, weights))
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict churn probabilities"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X, verbose=0)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary churn labels"""
        probabilities = self.predict_proba(X)
        return (probabilities > threshold).astype(int).flatten()
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, verbose: int = 1) -> Dict:
        """Evaluate model performance on test data"""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Predictions
        y_pred_proba = self.predict_proba(X_test)
        y_pred = self.predict(X_test)
        
        # Metrics
        test_loss, test_accuracy, test_precision, test_recall = self.model.evaluate(
            X_test, y_test, verbose=verbose
        )
        test_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Classification report
        if verbose:
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred))
            
            print("\nConfusion Matrix:")
            cm = confusion_matrix(y_test, y_pred)
            print(cm)
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_auc': test_auc,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training history"""
        if self.history is None:
            raise ValueError("No training history available")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss
        axes[0, 0].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        
        # Accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        
        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Training Precision')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validation Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        
        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, X_test: np.ndarray, y_test: np.ndarray, save_path: Optional[str] = None):
        """Plot ROC curve"""
        y_pred_proba = self.predict_proba(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Churn Prediction')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def save_model(self, model_path: str, metadata: Optional[Dict] = None):
        """Save the trained model and metadata"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        # Save Keras model
        self.model.save(model_path)
        
        # Save metadata
        metadata_dict = {
            'input_dim': self.input_dim,
            'hidden_layers': self.hidden_layers,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'random_seed': self.random_seed,
            'is_trained': self.is_trained
        }
        
        if metadata:
            metadata_dict.update(metadata)
        
        metadata_path = model_path.replace('.keras', '_metadata.pkl').replace('.h5', '_metadata.pkl')
        joblib.dump(metadata_dict, metadata_path)
        
        print(f"Model saved to {model_path}")
        print(f"Metadata saved to {metadata_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a trained model"""
        # Load metadata
        metadata_path = model_path.replace('.keras', '_metadata.pkl').replace('.h5', '_metadata.pkl')
        
        if os.path.exists(metadata_path):
            metadata = joblib.load(metadata_path)
            
            # Create instance with saved parameters
            instance = cls(
                input_dim=metadata['input_dim'],
                hidden_layers=metadata['hidden_layers'],
                dropout_rate=metadata['dropout_rate'],
                learning_rate=metadata['learning_rate'],
                random_seed=metadata['random_seed']
            )
        else:
            # Create with default parameters if no metadata
            instance = cls(input_dim=1)  # Will be updated when loading
        
        # Load Keras model
        instance.model = keras.models.load_model(model_path)
        instance.input_dim = instance.model.input_shape[1]
        instance.is_trained = True
        
        print(f"Model loaded from {model_path}")
        return instance

def main():
    """Train and evaluate the churn prediction model"""
    # Load engineered features
    try:
        X = pd.read_csv('/home/dave/Projects/churn-prediction-app/data/features_engineered.csv')
        y = pd.read_csv('/home/dave/Projects/churn-prediction-app/data/labels.csv')
        y = y.values.ravel()  # Convert to 1D array
        print(f"Loaded engineered dataset: {X.shape[0]} samples, {X.shape[1]} features")
    except FileNotFoundError:
        print("Engineered features not found. Please run feature_engineering.py first.")
        return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Train churn rate: {y_train.mean():.2%}")
    print(f"Test churn rate: {y_test.mean():.2%}")
    
    # Initialize and train model
    model = ChurnPredictor(
        input_dim=X_train.shape[1],
        hidden_layers=[64, 32],
        dropout_rate=0.3,
        learning_rate=0.001
    )
    
    print("\nBuilding neural network...")
    model.build_model()
    print(model.model.summary())
    
    print("\nTraining model...")
    training_results = model.train(
        X_train.values, y_train,
        epochs=100,
        batch_size=32,
        early_stopping_patience=10,
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    test_results = model.evaluate(X_test.values, y_test)
    
    print(f"\nFinal Test Results:")
    print(f"Test AUC: {test_results['test_auc']:.4f}")
    print(f"Test Accuracy: {test_results['test_accuracy']:.4f}")
    print(f"Test Precision: {test_results['test_precision']:.4f}")
    print(f"Test Recall: {test_results['test_recall']:.4f}")
    
    # Save model
    model_path = '/home/dave/Projects/churn-prediction-app/models/churn_model.keras'
    model.save_model(model_path, metadata={
        'training_results': training_results,
        'test_results': test_results,
        'feature_count': X_train.shape[1]
    })
    
    # Generate and save plots
    plots_dir = '/home/dave/Projects/churn-prediction-app/models'
    model.plot_training_history(f'{plots_dir}/training_history.png')
    model.plot_roc_curve(X_test.values, y_test, f'{plots_dir}/roc_curve.png')
    
    print("Model training completed successfully!")
    
    # Test prediction on sample data
    print("\nTesting predictions on sample customers:")
    sample_indices = np.random.choice(len(X_test), 5, replace=False)
    sample_X = X_test.iloc[sample_indices].values
    sample_y = y_test[sample_indices]
    
    predictions = model.predict_proba(sample_X)
    
    for i, (pred_prob, actual) in enumerate(zip(predictions, sample_y)):
        risk_level = "HIGH" if pred_prob[0] > 0.55 else "MEDIUM" if pred_prob[0] > 0.20 else "LOW"
        print(f"Customer {i+1}: Churn Prob = {pred_prob[0]:.3f} ({risk_level}), Actual = {actual}")

if __name__ == "__main__":
    main()
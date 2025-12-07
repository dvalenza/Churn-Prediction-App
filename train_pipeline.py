"""
Training pipeline script - runs the complete model training process
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.generate_data import main as generate_data
from src.feature_engineering import main as engineer_features
from src.churn_model import main as train_model

def main():
    """Run complete training pipeline"""
    print("🚀 Running Complete Training Pipeline")
    print("=" * 50)
    
    print("\n1. Generating training data...")
    generate_data()
    
    print("\n2. Engineering features...")
    engineer_features()
    
    print("\n3. Training neural network model...")
    train_model()
    
    print("\n✅ Training pipeline completed!")
    print("Run 'python example.py' to see the app in action.")

if __name__ == "__main__":
    main()
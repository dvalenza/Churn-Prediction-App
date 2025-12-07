#!/usr/bin/env python3
"""
Example usage script for the churn prediction app.
Demonstrates complete workflow from data generation to real-time predictions.
"""

import os
import sys
import pandas as pd
import numpy as np

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.generate_data import CustomerDataGenerator
from src.feature_engineering import FeatureEngineer
from src.churn_model import ChurnPredictor
from src.offer_engine import OfferEngine
from src.main_app import ChurnPredictionApp

def train_complete_pipeline():
    """
    Complete training pipeline: generate data -> engineer features -> train model
    """
    print("🚀 Starting Complete Training Pipeline")
    print("=" * 60)
    
    # Step 1: Generate training data
    print("\n📊 Step 1: Generating training data...")
    generator = CustomerDataGenerator(n_customers=5000, random_seed=42)
    X, y, full_df = generator.generate_complete_dataset()
    
    # Save data
    data_dir = '/home/dave/Projects/churn-prediction-app/data'
    os.makedirs(data_dir, exist_ok=True)
    
    X.to_csv(f'{data_dir}/features.csv', index=False)
    y.to_csv(f'{data_dir}/labels.csv', index=False)
    full_df.to_csv(f'{data_dir}/full_dataset.csv', index=False)
    
    print(f"✓ Dataset created: {len(X)} customers, {len(X.columns)} features")
    print(f"✓ Churn rate: {y.mean():.2%}")
    
    # Step 2: Feature engineering
    print(f"\n🔧 Step 2: Engineering features...")
    feature_engineer = FeatureEngineer()
    X_engineered = feature_engineer.fit_transform(X)
    
    # Save engineered features and feature engineer
    X_engineered.to_csv(f'{data_dir}/features_engineered.csv', index=False)
    
    import joblib
    joblib.dump(feature_engineer, f'{data_dir}/feature_engineer.pkl')
    
    print(f"✓ Features engineered: {len(X.columns)} → {len(X_engineered.columns)}")
    print(f"✓ Feature engineer saved")
    
    # Step 3: Train neural network
    print(f"\n🧠 Step 3: Training neural network...")
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_engineered, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = ChurnPredictor(
        input_dim=X_train.shape[1],
        hidden_layers=[64, 32],
        dropout_rate=0.3,
        learning_rate=0.001
    )
    
    model.build_model()
    
    print("Neural network architecture:")
    print(model.model.summary())
    
    # Train with progress
    training_results = model.train(
        X_train.values, y_train,
        epochs=100,
        batch_size=32,
        early_stopping_patience=10,
        verbose=1
    )
    
    # Evaluate
    test_results = model.evaluate(X_test.values, y_test, verbose=1)
    
    print(f"\n✓ Model trained successfully!")
    print(f"✓ Test AUC: {test_results['test_auc']:.4f}")
    print(f"✓ Test Accuracy: {test_results['test_accuracy']:.4f}")
    
    # Save model
    models_dir = '/home/dave/Projects/churn-prediction-app/models'
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = f'{models_dir}/churn_model.keras'
    model.save_model(model_path, metadata={
        'training_results': training_results,
        'test_results': test_results,
        'feature_count': X_train.shape[1]
    })
    
    print(f"✓ Model saved to: {model_path}")
    
    return model_path, f'{data_dir}/feature_engineer.pkl'

def demonstrate_real_time_predictions(model_path, feature_engineer_path):
    """
    Demonstrate real-time customer predictions
    """
    print(f"\n🎯 Real-Time Prediction Demonstration")
    print("=" * 60)
    
    # Check if feature engineer exists, if not retrain
    if not os.path.exists(feature_engineer_path):
        print("Feature engineer not found. Need to retrain...")
        model_path, feature_engineer_path = train_complete_pipeline()
    
    # Initialize app
    app = ChurnPredictionApp(
        model_path=model_path,
        feature_engineer_path=feature_engineer_path
    )
    
    # Create sample customer scenarios
    sample_customers = [
        {
            'name': 'Sarah (Low Risk)',
            'data': {
                'customer_id': 'sarah_123',
                'account_age_days': 180,
                'subscription_tier': 'premium',
                'days_since_last_order': 12,
                'avg_order_value': 78,
                'orders_3mo': 4,
                'order_value_trend': 0.05,
                'failed_payments_90d': 0,
                'successful_renewals': 6,
                'attempted_renewals': 6,
                'skipped_deliveries_90d': 0,
                'pause_days_total': 0,
                'days_since_login': 2,
                'discount_usage_90d': 1,
                'refunds_90d': 0,
                'shipping_delays_90d': 0,
                'email_open_rate_30d': 0.75,
                'email_click_rate_30d': 0.25,
                'website_sessions_30d': 8,
                'avg_session_duration_min': 4.2,
                'product_page_views_30d': 15,
                'support_tickets_90d': 0,
                'avg_ticket_sentiment': 0.8,
                'ticket_resolution_days': 0,
                'box_satisfaction_score': 4.5,
                'delivery_rating': 4.8,
                'nps_score': 9,
                'referrals_made': 2,
                'social_shares_90d': 3
            }
        },
        {
            'name': 'Mike (Medium Risk)',
            'data': {
                'customer_id': 'mike_456',
                'account_age_days': 90,
                'subscription_tier': 'basic',
                'days_since_last_order': 35,
                'avg_order_value': 42,
                'orders_3mo': 2,
                'order_value_trend': -0.1,
                'failed_payments_90d': 1,
                'successful_renewals': 3,
                'attempted_renewals': 4,
                'skipped_deliveries_90d': 2,
                'pause_days_total': 14,
                'days_since_login': 18,
                'discount_usage_90d': 3,
                'refunds_90d': 1,
                'shipping_delays_90d': 1,
                'email_open_rate_30d': 0.30,
                'email_click_rate_30d': 0.08,
                'website_sessions_30d': 2,
                'avg_session_duration_min': 1.8,
                'product_page_views_30d': 4,
                'support_tickets_90d': 2,
                'avg_ticket_sentiment': 0.4,
                'ticket_resolution_days': 3,
                'box_satisfaction_score': 3.2,
                'delivery_rating': 3.5,
                'nps_score': 6,
                'referrals_made': 0,
                'social_shares_90d': 0
            }
        },
        {
            'name': 'Jennifer (High Risk)',
            'data': {
                'customer_id': 'jennifer_789',
                'account_age_days': 45,
                'subscription_tier': 'deluxe',
                'days_since_last_order': 60,
                'avg_order_value': 95,
                'orders_3mo': 1,
                'order_value_trend': -0.25,
                'failed_payments_90d': 3,
                'successful_renewals': 1,
                'attempted_renewals': 3,
                'skipped_deliveries_90d': 4,
                'pause_days_total': 45,
                'days_since_login': 40,
                'discount_usage_90d': 0,
                'refunds_90d': 2,
                'shipping_delays_90d': 3,
                'email_open_rate_30d': 0.05,
                'email_click_rate_30d': 0.01,
                'website_sessions_30d': 0,
                'avg_session_duration_min': 0.5,
                'product_page_views_30d': 1,
                'support_tickets_90d': 4,
                'avg_ticket_sentiment': 0.2,
                'ticket_resolution_days': 8,
                'box_satisfaction_score': 2.1,
                'delivery_rating': 2.3,
                'nps_score': 2,
                'referrals_made': 0,
                'social_shares_90d': 0
            }
        }
    ]
    
    print(f"\n🔍 Processing sample customers...")
    
    for customer in sample_customers:
        name = customer['name']
        customer_data = customer['data']
        customer_id = customer_data['customer_id']
        
        print(f"\n--- {name} ---")
        
        # Get prediction and recommendation
        result = app.customer_login_workflow(customer_id, customer_data)
        
        # Display results
        churn_prob = result['churn_probability']
        risk_cat = result['risk_category']
        offer = result['offer']
        
        print(f"Churn Probability: {churn_prob:.3f} ({risk_cat.upper()} risk)")
        print(f"Recommended Offer: {offer['name']}")
        
        if offer['type'] != 'none':
            print(f"  └─ {offer['description']}")
            print(f"  └─ Value: ${offer['discount_amount']:.2f} ({offer['discount_type']})")
            print(f"  └─ Expires in: {offer['expires_days']} days")
        
        print(f"Processing Time: {result['performance']['prediction_time_ms']:.1f}ms")
    
    # Performance summary
    print(f"\n📈 Performance Summary:")
    perf_stats = app.get_performance_stats()
    print(f"Average Prediction Time: {perf_stats['avg_prediction_time_ms']:.1f}ms")
    print(f"Meets Latency Target (<300ms): {'✅ YES' if perf_stats['meets_latency_target'] else '❌ NO'}")

def demonstrate_batch_processing():
    """
    Demonstrate batch processing capabilities
    """
    print(f"\n📦 Batch Processing Demonstration")
    print("=" * 60)
    
    # Load the app with proper paths
    model_path = '/home/dave/Projects/churn-prediction-app/models/churn_model.keras'
    feature_engineer_path = '/home/dave/Projects/churn-prediction-app/data/feature_engineer.pkl'
    
    app = ChurnPredictionApp(
        model_path=model_path,
        feature_engineer_path=feature_engineer_path
    )
    
    # Run batch simulation
    print("Running batch simulation with 20 customers...")
    results = app.simulate_real_time_scenario(n_customers=20)
    
    # Analyze results
    print(f"\n📊 Batch Results Analysis:")
    
    if len(results) == 0 or 'risk_category' not in results.columns:
        print("❌ No successful predictions made.")
        print("🔧 Please run the training pipeline first:")
        print("   source .venv/bin/activate")
        print("   python3 train_pipeline.py")
        return
    
    # Check for successful vs failed predictions
    successful_results = results.dropna(subset=['churn_probability'])
    failed_results = results[results['churn_probability'].isna()]
    
    print(f"Successful predictions: {len(successful_results)}/{len(results)}")
    print(f"Failed predictions: {len(failed_results)}/{len(results)}")
    
    if len(successful_results) == 0:
        print("❌ All predictions failed. Training pipeline must be run first.")
        return
    
    # Risk distribution
    risk_counts = successful_results['risk_category'].value_counts()
    print(f"\nRisk Distribution:")
    for risk, count in risk_counts.items():
        pct = (count / len(successful_results)) * 100
        print(f"  {risk.title()}: {count:2d} customers ({pct:4.1f}%)")
    
    # Offer distribution  
    offer_tiers = successful_results['offer.value_tier'].value_counts()
    print(f"\nOffer Tiers:")
    for tier, count in offer_tiers.items():
        pct = (count / len(successful_results)) * 100
        print(f"  {tier.title():>6}: {count:2d} offers ({pct:4.1f}%)")
    
    # Top offers
    top_offers = successful_results['offer.type'].value_counts().head(3)
    print(f"\nTop Offers:")
    for offer_type, count in top_offers.items():
        print(f"  {offer_type}: {count} times")
    
    # Performance metrics
    if 'performance.prediction_time_ms' in successful_results.columns:
        avg_time = successful_results['performance.prediction_time_ms'].mean()
        max_time = successful_results['performance.prediction_time_ms'].max()
        print(f"\nPerformance:")
        print(f"  Average: {avg_time:.1f}ms")
        print(f"  Maximum: {max_time:.1f}ms")
        print(f"  Target Met: {'✅' if avg_time < 300 else '❌'} (<300ms)")

def main():
    """
    Complete example workflow
    """
    print("🎮 Churn Prediction App - Complete Example")
    print("=" * 70)
    
    try:
        # Check if model and feature engineer exist
        model_path = '/home/dave/Projects/churn-prediction-app/models/churn_model.keras'
        feature_engineer_path = '/home/dave/Projects/churn-prediction-app/data/feature_engineer.pkl'
        
        if not os.path.exists(model_path) or not os.path.exists(feature_engineer_path):
            print("Model or feature engineer not found. Training complete pipeline...")
            model_path, feature_engineer_path = train_complete_pipeline()
        else:
            print("✓ Found existing trained model and feature engineer")
        
        # Demonstrate real-time predictions
        demonstrate_real_time_predictions(model_path, feature_engineer_path)
        
        # Demonstrate batch processing
        demonstrate_batch_processing()
        
        print(f"\n🎉 Example completed successfully!")
        print(f"\nNext Steps:")
        print(f"  1. Integrate with your Shopify API to get real customer data")
        print(f"  2. Set up real-time prediction endpoints")
        print(f"  3. Implement A/B testing for offer effectiveness")
        print(f"  4. Monitor model performance and retrain periodically")
        print(f"\nFiles created:")
        print(f"  - Models: /home/dave/Projects/churn-prediction-app/models/")
        print(f"  - Data: /home/dave/Projects/churn-prediction-app/data/")
        print(f"  - Results: /home/dave/Projects/churn-prediction-app/data/simulation_results.csv")
        
    except Exception as e:
        print(f"❌ Error in example: {e}")
        
        print(f"\n🔧 Troubleshooting:")
        print(f"  1. Activate your virtual environment: source .venv/bin/activate")
        print(f"  2. Run the training pipeline first: python3 train_pipeline.py")
        print(f"  3. Make sure all requirements are installed: pip install -r requirements.txt")
        print(f"  4. Check that you have sufficient disk space")
        print(f"  5. Verify Python version compatibility (3.8+)")
        
        # Check if key files exist
        model_exists = os.path.exists('/home/dave/Projects/churn-prediction-app/models/churn_model.keras')
        fe_exists = os.path.exists('/home/dave/Projects/churn-prediction-app/data/feature_engineer.pkl')
        
        print(f"\n📁 File Status:")
        print(f"  Model file exists: {'✅' if model_exists else '❌'}")
        print(f"  Feature engineer exists: {'✅' if fe_exists else '❌'}")
        
        if not model_exists or not fe_exists:
            print(f"\n💡 Solution:")
            print(f"   source .venv/bin/activate")
            print(f"   python3 train_pipeline.py")

if __name__ == "__main__":
    main()
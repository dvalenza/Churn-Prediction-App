"""
Main application for real-time churn prediction and offer recommendations.
Integrates all components for customer login prediction workflow.
"""

import pandas as pd
import numpy as np
import os
from typing import Dict, List, Optional, Tuple
import time
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from feature_engineering import FeatureEngineer
from churn_model import ChurnPredictor
from offer_engine import OfferEngine, Offer

class ChurnPredictionApp:
    """
    Main application class that orchestrates churn prediction and offer recommendations.
    Designed for real-time customer login scenarios.
    """
    
    def __init__(self, 
                 model_path: str = '/home/dave/Projects/churn-prediction-app/models/churn_model.keras',
                 feature_engineer_path: Optional[str] = None,
                 offer_config_path: Optional[str] = None):
        """
        Initialize the churn prediction application.
        
        Args:
            model_path: Path to trained neural network model
            feature_engineer_path: Path to saved feature engineer (optional)
            offer_config_path: Path to offer configuration (optional)
        """
        self.model_path = model_path
        self.feature_engineer_path = feature_engineer_path
        self.offer_config_path = offer_config_path
        
        # Initialize components
        self.model = None
        self.feature_engineer = None
        self.offer_engine = None
        
        # Performance tracking
        self.prediction_times = []
        self.daily_predictions = {}
        
        # Load components
        self._load_components()
    
    def _load_components(self):
        """Load all application components"""
        print("Loading churn prediction application components...")
        
        # Load feature engineer
        if self.feature_engineer_path and os.path.exists(self.feature_engineer_path):
            try:
                import joblib
                self.feature_engineer = joblib.load(self.feature_engineer_path)
                print("✓ Feature engineer loaded from file")
                print(f"  - Fitted: {self.feature_engineer.is_fitted}")
                print(f"  - Features: {len(self.feature_engineer.feature_names) if self.feature_engineer.is_fitted else 'N/A'}")
            except Exception as e:
                print(f"! Error loading feature engineer: {e}")
                print("! Creating new feature engineer")
                self.feature_engineer = FeatureEngineer()
        else:
            print(f"! Feature engineer path not found: {self.feature_engineer_path}")
            self.feature_engineer = FeatureEngineer()
        
        # Load trained model
        try:
            self.model = ChurnPredictor.load_model(self.model_path)
            print("✓ Neural network model loaded")
        except Exception as e:
            print(f"! Error loading model: {e}")
            print("! Model must be trained first")
            self.model = None
        
        # Initialize offer engine
        self.offer_engine = OfferEngine(self.offer_config_path)
        print("✓ Offer engine initialized")
        
        print("Application components ready!")
    
    def predict_customer_churn(self, customer_data: Dict) -> Tuple[float, Dict]:
        """
        Predict churn probability for a single customer.
        
        Args:
            customer_data: Dictionary containing customer features
            
        Returns:
            Tuple of (churn_probability, prediction_metadata)
        """
        start_time = time.time()
        
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        
        # Convert to DataFrame for processing
        customer_df = pd.DataFrame([customer_data])
        
        # Feature engineering
        try:
            if self.feature_engineer.is_fitted:
                features = self.feature_engineer.transform(customer_df)
            else:
                raise ValueError("Feature engineer must be fitted for predictions. Please train the model first.")
        except Exception as e:
            print(f"Feature engineering error: {e}")
            raise ValueError("Cannot make predictions without a fitted feature engineer. Please run the training pipeline first.")
        
        # Prediction
        churn_probability = self.model.predict_proba(features.values)[0][0]
        
        # Performance tracking
        prediction_time = time.time() - start_time
        self.prediction_times.append(prediction_time)
        
        # Metadata
        metadata = {
            'prediction_time_ms': prediction_time * 1000,
            'features_used': len(features.columns),
            'model_confidence': self._calculate_confidence(churn_probability),
            'risk_category': self._get_risk_category(churn_probability),
            'timestamp': datetime.now().isoformat()
        }
        
        return float(churn_probability), metadata
    
    def recommend_offer(self, 
                       customer_id: str,
                       churn_probability: float, 
                       customer_data: Dict) -> Offer:
        """
        Recommend an offer based on churn probability and customer context.
        
        Args:
            customer_id: Unique customer identifier
            churn_probability: Predicted churn probability
            customer_data: Customer context data
            
        Returns:
            Recommended Offer object
        """
        offer = self.offer_engine.get_offer_recommendation(
            churn_probability=churn_probability,
            customer_id=customer_id,
            customer_data=customer_data
        )
        
        return offer
    
    def customer_login_workflow(self, customer_id: str, customer_data: Dict) -> Dict:
        """
        Complete workflow for customer login: predict churn and recommend offer.
        This is the main entry point for real-time predictions.
        
        Args:
            customer_id: Unique customer identifier  
            customer_data: Dictionary with customer features
            
        Returns:
            Dictionary with prediction results and offer recommendation
        """
        
        # Step 1: Predict churn probability
        churn_prob, metadata = self.predict_customer_churn(customer_data)
        
        # Step 2: Get offer recommendation
        offer = self.recommend_offer(customer_id, churn_prob, customer_data)
        
        # Step 3: Track daily predictions
        today = datetime.now().date().isoformat()
        if today not in self.daily_predictions:
            self.daily_predictions[today] = []
        
        self.daily_predictions[today].append({
            'customer_id': customer_id,
            'churn_probability': churn_prob,
            'offer_type': offer.offer_type,
            'timestamp': datetime.now().isoformat()
        })
        
        # Step 4: Prepare response
        response = {
            'customer_id': customer_id,
            'churn_probability': churn_prob,
            'risk_category': metadata['risk_category'],
            'model_confidence': metadata['model_confidence'],
            
            # Offer details
            'offer': {
                'type': offer.offer_type,
                'name': offer.offer_name,
                'description': offer.description,
                'value_tier': offer.value_tier,
                'discount_amount': offer.discount_amount,
                'discount_type': offer.discount_type,
                'conditions': offer.conditions,
                'expires_days': offer.expires_days
            },
            
            # Performance metrics
            'performance': {
                'prediction_time_ms': metadata['prediction_time_ms'],
                'features_used': metadata['features_used'],
                'timestamp': metadata['timestamp']
            }
        }
        
        return response
    
    def batch_predictions(self, customers_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process batch of customers for churn prediction and offers.
        
        Args:
            customers_df: DataFrame with customer data
            
        Returns:
            DataFrame with predictions and recommendations
        """
        print(f"Processing batch of {len(customers_df)} customers...")
        
        results = []
        
        for idx, (_, customer_row) in enumerate(customers_df.iterrows()):
            customer_id = str(customer_row.get('customer_id', f'batch_customer_{idx}'))
            customer_data = customer_row.to_dict()
            
            try:
                result = self.customer_login_workflow(customer_id, customer_data)
                results.append(result)
            except Exception as e:
                print(f"Error processing customer {customer_id}: {e}")
                # Add error record
                results.append({
                    'customer_id': customer_id,
                    'error': str(e),
                    'churn_probability': None,
                    'offer': {'type': 'error', 'name': 'Processing Error'}
                })
        
        # Convert to DataFrame
        results_df = pd.json_normalize(results)
        
        print(f"Batch processing completed. {len(results)} results generated.")
        return results_df
    
    def _calculate_confidence(self, churn_probability: float) -> str:
        """Calculate model confidence level based on probability"""
        if 0.1 <= churn_probability <= 0.9:
            return "high"
        elif 0.05 <= churn_probability <= 0.95:
            return "medium"
        else:
            return "low"
    
    def _get_risk_category(self, churn_probability: float) -> str:
        """Categorize customer risk level"""
        if churn_probability < 0.20:
            return "low"
        elif churn_probability < 0.55:
            return "medium"
        else:
            return "high"
    
    def get_performance_stats(self) -> Dict:
        """Get application performance statistics"""
        if not self.prediction_times:
            return {"message": "No predictions made yet"}
        
        avg_time_ms = np.mean(self.prediction_times) * 1000
        max_time_ms = np.max(self.prediction_times) * 1000
        min_time_ms = np.min(self.prediction_times) * 1000
        
        # Daily prediction counts
        daily_counts = {}
        for date, predictions in self.daily_predictions.items():
            daily_counts[date] = len(predictions)
        
        return {
            'total_predictions': len(self.prediction_times),
            'avg_prediction_time_ms': avg_time_ms,
            'max_prediction_time_ms': max_time_ms,
            'min_prediction_time_ms': min_time_ms,
            'meets_latency_target': avg_time_ms < 300,  # 300ms target
            'daily_prediction_counts': daily_counts,
            'last_24h_predictions': sum(
                len(preds) for date, preds in self.daily_predictions.items()
                if date >= (datetime.now() - timedelta(days=1)).date().isoformat()
            )
        }
    
    def get_offer_analytics(self) -> Dict:
        """Get analytics on offer recommendations"""
        if not self.daily_predictions:
            return {"message": "No offer data available yet"}
        
        all_offers = []
        for predictions in self.daily_predictions.values():
            all_offers.extend([p['offer_type'] for p in predictions])
        
        # Count offer types
        from collections import Counter
        offer_counts = Counter(all_offers)
        
        # Calculate percentages
        total = len(all_offers)
        offer_percentages = {
            offer_type: (count / total) * 100 
            for offer_type, count in offer_counts.items()
        }
        
        return {
            'total_offers_given': total,
            'offer_type_counts': dict(offer_counts),
            'offer_type_percentages': offer_percentages,
            'most_common_offer': offer_counts.most_common(1)[0] if offer_counts else None
        }
    
    def simulate_real_time_scenario(self, n_customers: int = 10) -> pd.DataFrame:
        """
        Simulate real-time customer login scenarios for demonstration.
        
        Args:
            n_customers: Number of customers to simulate
            
        Returns:
            DataFrame with simulation results
        """
        print(f"Simulating {n_customers} real-time customer logins...")
        
        # Generate realistic customer data for simulation
        np.random.seed(42)
        
        customers = []
        for i in range(n_customers):
            customer_data = {
                'customer_id': f'sim_{i+1}',
                'account_age_days': np.random.gamma(2, 60),
                'subscription_tier': np.random.choice(['basic', 'premium', 'deluxe'], p=[0.5, 0.3, 0.2]),
                'days_since_last_order': np.random.exponential(25),
                'avg_order_value': np.random.normal(65, 20),
                'orders_3mo': np.random.poisson(3),
                'order_value_trend': np.random.normal(0, 0.15),
                'failed_payments_90d': np.random.poisson(0.5),
                'successful_renewals': np.random.poisson(4),
                'attempted_renewals': np.random.poisson(4.5),
                'skipped_deliveries_90d': np.random.poisson(0.8),
                'pause_days_total': np.random.gamma(1, 5) if np.random.random() < 0.3 else 0,
                'days_since_login': np.random.exponential(7),
                'discount_usage_90d': np.random.poisson(1.2),
                'refunds_90d': np.random.poisson(0.2),
                'shipping_delays_90d': np.random.poisson(0.5),
                'email_open_rate_30d': np.random.beta(2, 3),
                'email_click_rate_30d': np.random.beta(2, 5) * np.random.beta(2, 3),
                'website_sessions_30d': np.random.poisson(3),
                'avg_session_duration_min': np.random.gamma(2, 2),
                'product_page_views_30d': np.random.poisson(5),
                'support_tickets_90d': np.random.poisson(0.4),
                'avg_ticket_sentiment': np.clip(np.random.normal(0.6, 0.2), 0, 1),
                'ticket_resolution_days': np.random.gamma(2, 1.5),
                'box_satisfaction_score': np.clip(np.random.beta(5, 2) * 5, 1, 5),
                'delivery_rating': np.clip(np.random.beta(4, 1.5) * 5, 1, 5),
                'nps_score': np.random.choice(range(0, 11)),
                'referrals_made': np.random.poisson(0.3),
                'social_shares_90d': np.random.poisson(0.8)
            }
            customers.append(customer_data)
        
        # Process each customer through the login workflow
        results = []
        for customer_data in customers:
            customer_id = customer_data['customer_id']
            
            # Simulate slight delay for realism
            time.sleep(0.01)  # 10ms delay
            
            try:
                result = self.customer_login_workflow(customer_id, customer_data)
                results.append(result)
            except Exception as e:
                print(f"Error in simulation for {customer_id}: {e}")
        
        results_df = pd.json_normalize(results)
        
        print(f"Simulation completed! {len(results)} customers processed.")
        return results_df

def main():
    """Main application demonstration"""
    
    print("Churn Prediction App - Real-Time Demo")
    print("=" * 50)
    
    # Initialize application
    try:
        app = ChurnPredictionApp()
    except Exception as e:
        print(f"Error initializing app: {e}")
        print("Make sure the model is trained first by running: python src/churn_model.py")
        return
    
    # Run simulation
    print("\n1. Running real-time simulation...")
    simulation_results = app.simulate_real_time_scenario(n_customers=15)
    
    # Display results
    print("\nSimulation Results Summary:")
    print("-" * 30)
    
    # Risk distribution
    risk_counts = simulation_results['risk_category'].value_counts()
    print(f"Risk Distribution:")
    for risk, count in risk_counts.items():
        pct = (count / len(simulation_results)) * 100
        print(f"  {risk.title()}: {count} customers ({pct:.1f}%)")
    
    # Offer distribution
    offer_counts = simulation_results['offer.value_tier'].value_counts()
    print(f"\nOffer Distribution:")
    for tier, count in offer_counts.items():
        pct = (count / len(simulation_results)) * 100
        print(f"  {tier.title()}: {count} offers ({pct:.1f}%)")
    
    # Performance stats
    print("\n2. Performance Statistics:")
    perf_stats = app.get_performance_stats()
    print(f"Average Prediction Time: {perf_stats['avg_prediction_time_ms']:.1f}ms")
    print(f"Meets Latency Target (<300ms): {perf_stats['meets_latency_target']}")
    print(f"Total Predictions Made: {perf_stats['total_predictions']}")
    
    # Offer analytics
    print("\n3. Offer Analytics:")
    offer_analytics = app.get_offer_analytics()
    if 'total_offers_given' in offer_analytics:
        print(f"Total Offers Given: {offer_analytics['total_offers_given']}")
        print("Top Offers:")
        for offer_type, percentage in sorted(offer_analytics['offer_type_percentages'].items(), 
                                           key=lambda x: x[1], reverse=True)[:3]:
            print(f"  {offer_type}: {percentage:.1f}%")
    
    # Show sample detailed results
    print("\n4. Sample Customer Results:")
    print("-" * 40)
    
    sample_customers = simulation_results.head(5)
    for _, customer in sample_customers.iterrows():
        print(f"Customer {customer['customer_id']}:")
        print(f"  Churn Risk: {customer['churn_probability']:.3f} ({customer['risk_category']})")
        print(f"  Offer: {customer['offer.name']}")
        if customer['offer.value_tier'] != 'none':
            print(f"  Value: ${customer['offer.discount_amount']:.2f} ({customer['offer.discount_type']})")
        print(f"  Processing Time: {customer['performance.prediction_time_ms']:.1f}ms")
        print()
    
    # Save results
    output_path = '/home/dave/Projects/churn-prediction-app/data/simulation_results.csv'
    simulation_results.to_csv(output_path, index=False)
    print(f"Full results saved to: {output_path}")
    
    print("\nDemo completed! The app is ready for real-time customer predictions.")

if __name__ == "__main__":
    main()
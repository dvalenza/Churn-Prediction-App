"""
Feature engineering module for customer churn prediction.
Transforms raw customer data into features suitable for neural network training.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Dict, List
import warnings

class FeatureEngineer:
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.feature_names = []
        self.is_fitted = False
    
    def create_time_based_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features from raw data"""
        feature_df = df.copy()
        
        # Days since features (already present, but normalize)
        time_features = [
            'days_since_last_order',
            'days_since_login',
            'account_age_days'
        ]
        
        for feature in time_features:
            if feature in feature_df.columns:
                # Log transform to handle skewness
                feature_df[f'{feature}_log'] = np.log1p(feature_df[feature])
                
                # Binned versions for non-linear patterns
                if feature == 'days_since_last_order':
                    feature_df['order_recency_bin'] = pd.cut(
                        feature_df[feature], 
                        bins=[0, 7, 14, 30, 60, np.inf],
                        labels=['very_recent', 'recent', 'moderate', 'old', 'very_old']
                    )
                elif feature == 'days_since_login':
                    feature_df['login_recency_bin'] = pd.cut(
                        feature_df[feature],
                        bins=[0, 3, 7, 14, 30, np.inf],
                        labels=['daily', 'weekly', 'biweekly', 'monthly', 'inactive']
                    )
        
        # Account age segments
        if 'account_age_days' in feature_df.columns:
            feature_df['customer_segment'] = pd.cut(
                feature_df['account_age_days'],
                bins=[0, 30, 90, 180, 365, np.inf],
                labels=['new', 'trial', 'established', 'loyal', 'veteran']
            )
        
        return feature_df
    
    def create_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create trend and ratio features"""
        feature_df = df.copy()
        
        # Renewal success rate
        if 'successful_renewals' in feature_df.columns and 'attempted_renewals' in feature_df.columns:
            feature_df['renewal_success_rate'] = (
                feature_df['successful_renewals'] / 
                np.maximum(feature_df['attempted_renewals'], 1)
            )
        
        # Order frequency (proxy)
        if 'orders_3mo' in feature_df.columns and 'account_age_days' in feature_df.columns:
            # Orders per month
            feature_df['orders_per_month'] = (
                feature_df['orders_3mo'] * 30 / 90
            )
            
            # Lifetime order frequency
            feature_df['lifetime_order_freq'] = (
                feature_df['orders_3mo'] * feature_df['account_age_days'] / (90 * 30)
            )
        
        # Email engagement ratio
        if 'email_click_rate_30d' in feature_df.columns and 'email_open_rate_30d' in feature_df.columns:
            feature_df['click_to_open_ratio'] = (
                feature_df['email_click_rate_30d'] / 
                np.maximum(feature_df['email_open_rate_30d'], 0.001)
            )
        
        # Website engagement per session
        if 'product_page_views_30d' in feature_df.columns and 'website_sessions_30d' in feature_df.columns:
            feature_df['pages_per_session'] = (
                feature_df['product_page_views_30d'] / 
                np.maximum(feature_df['website_sessions_30d'], 1)
            )
        
        # Support efficiency
        if 'support_tickets_90d' in feature_df.columns and 'ticket_resolution_days' in feature_df.columns:
            feature_df['avg_resolution_time'] = np.where(
                feature_df['support_tickets_90d'] > 0,
                feature_df['ticket_resolution_days'] / feature_df['support_tickets_90d'],
                0
            )
        
        # Skip rate
        if 'skipped_deliveries_90d' in feature_df.columns and 'orders_3mo' in feature_df.columns:
            total_possible_deliveries = feature_df['orders_3mo'] + feature_df['skipped_deliveries_90d']
            feature_df['skip_rate'] = (
                feature_df['skipped_deliveries_90d'] / 
                np.maximum(total_possible_deliveries, 1)
            )
        
        return feature_df
    
    def create_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create behavioral and interaction features"""
        feature_df = df.copy()
        
        # Engagement score (composite)
        engagement_components = []
        weights = {}
        
        if 'email_open_rate_30d' in feature_df.columns:
            engagement_components.append('email_open_rate_30d')
            weights['email_open_rate_30d'] = 0.3
        
        if 'website_sessions_30d' in feature_df.columns:
            # Normalize website sessions (log scale)
            feature_df['website_sessions_norm'] = np.log1p(feature_df['website_sessions_30d']) / 10
            engagement_components.append('website_sessions_norm')
            weights['website_sessions_norm'] = 0.2
        
        if 'social_shares_90d' in feature_df.columns:
            feature_df['social_shares_norm'] = np.log1p(feature_df['social_shares_90d']) / 5
            engagement_components.append('social_shares_norm')
            weights['social_shares_norm'] = 0.1
        
        if len(engagement_components) > 0:
            feature_df['engagement_score'] = sum(
                feature_df[comp] * weights.get(comp, 1/len(engagement_components)) 
                for comp in engagement_components
            )
        
        # Satisfaction composite
        satisfaction_components = []
        if 'box_satisfaction_score' in feature_df.columns:
            feature_df['box_sat_norm'] = feature_df['box_satisfaction_score'] / 5
            satisfaction_components.append('box_sat_norm')
        
        if 'delivery_rating' in feature_df.columns:
            feature_df['delivery_norm'] = feature_df['delivery_rating'] / 5
            satisfaction_components.append('delivery_norm')
        
        if 'avg_ticket_sentiment' in feature_df.columns:
            satisfaction_components.append('avg_ticket_sentiment')
        
        if len(satisfaction_components) > 0:
            feature_df['satisfaction_score'] = np.mean(
                [feature_df[comp] for comp in satisfaction_components], axis=0
            )
        
        # Risk score (composite of negative indicators)
        risk_components = []
        
        if 'failed_payments_90d' in feature_df.columns:
            feature_df['payment_risk'] = np.minimum(feature_df['failed_payments_90d'] / 3, 1)
            risk_components.append('payment_risk')
        
        if 'refunds_90d' in feature_df.columns:
            feature_df['refund_risk'] = np.minimum(feature_df['refunds_90d'] / 2, 1)
            risk_components.append('refund_risk')
        
        if 'shipping_delays_90d' in feature_df.columns:
            feature_df['shipping_risk'] = np.minimum(feature_df['shipping_delays_90d'] / 3, 1)
            risk_components.append('shipping_risk')
        
        if len(risk_components) > 0:
            feature_df['risk_score'] = np.mean([feature_df[comp] for comp in risk_components], axis=0)
        
        # Interaction features
        if 'avg_order_value' in feature_df.columns and 'subscription_tier' in feature_df.columns:
            # Value relative to tier expectation
            tier_expectations = {'basic': 45, 'premium': 75, 'deluxe': 120}
            feature_df['value_vs_expectation'] = feature_df.apply(
                lambda row: row['avg_order_value'] / tier_expectations.get(row['subscription_tier'], 60),
                axis=1
            )
        
        return feature_df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Encode categorical features for neural network input"""
        feature_df = df.copy()
        
        categorical_columns = [
            'subscription_tier', 'order_recency_bin', 'login_recency_bin', 'customer_segment'
        ]
        
        for col in categorical_columns:
            if col in feature_df.columns:
                if fit:
                    if col not in self.encoders:
                        self.encoders[col] = LabelEncoder()
                    # Handle any missing values - convert to string first
                    feature_df[col] = feature_df[col].astype(str)
                    feature_df[col] = feature_df[col].replace('nan', 'unknown')
                    feature_df[f'{col}_encoded'] = self.encoders[col].fit_transform(feature_df[col])
                else:
                    if col in self.encoders:
                        # Handle unseen categories - convert to string first
                        feature_df[col] = feature_df[col].astype(str)
                        feature_df[col] = feature_df[col].replace('nan', 'unknown')
                        
                        # Handle unseen categories
                        unique_values = set(self.encoders[col].classes_)
                        feature_df[col] = feature_df[col].apply(
                            lambda x: x if x in unique_values else self.encoders[col].classes_[0]
                        )
                        feature_df[f'{col}_encoded'] = self.encoders[col].transform(feature_df[col])
                
                # Drop original categorical column
                feature_df = feature_df.drop(columns=[col])
        
        return feature_df
    
    def scale_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Scale numerical features for neural network input"""
        feature_df = df.copy()
        
        # Features to scale
        scale_features = [
            'account_age_days', 'days_since_last_order', 'avg_order_value', 
            'orders_3mo', 'order_value_trend', 'failed_payments_90d',
            'successful_renewals', 'attempted_renewals', 'skipped_deliveries_90d',
            'pause_days_total', 'days_since_login', 'discount_usage_90d',
            'refunds_90d', 'shipping_delays_90d', 'email_open_rate_30d',
            'email_click_rate_30d', 'website_sessions_30d', 'avg_session_duration_min',
            'product_page_views_30d', 'support_tickets_90d', 'avg_ticket_sentiment',
            'ticket_resolution_days', 'box_satisfaction_score', 'delivery_rating',
            'nps_score', 'referrals_made', 'social_shares_90d'
        ]
        
        # Also scale engineered features
        engineered_scale_features = [
            'days_since_last_order_log', 'days_since_login_log', 'account_age_days_log',
            'renewal_success_rate', 'orders_per_month', 'lifetime_order_freq',
            'click_to_open_ratio', 'pages_per_session', 'avg_resolution_time',
            'skip_rate', 'engagement_score', 'satisfaction_score', 'risk_score',
            'value_vs_expectation'
        ]
        
        all_scale_features = scale_features + engineered_scale_features
        
        # Only scale features that exist in the dataframe
        existing_features = [f for f in all_scale_features if f in feature_df.columns]
        
        if fit:
            self.scaler = StandardScaler()
            feature_df[existing_features] = self.scaler.fit_transform(feature_df[existing_features])
        else:
            if hasattr(self, 'scaler'):
                # Only transform features that were in the training set
                training_features = [f for f in existing_features if f in self.scaler.feature_names_in_]
                if training_features:
                    feature_df[training_features] = self.scaler.transform(feature_df[training_features])
        
        return feature_df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit feature engineering pipeline and transform data"""
        # Apply feature engineering steps
        df = self.create_time_based_features(df)
        df = self.create_trend_features(df)
        df = self.create_behavioral_features(df)
        df = self.encode_categorical_features(df, fit=True)
        df = self.scale_features(df, fit=True)
        
        # Store feature names
        self.feature_names = list(df.columns)
        self.is_fitted = True
        
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted pipeline"""
        if not self.is_fitted:
            raise ValueError("FeatureEngineer must be fitted before transforming new data")
        
        # Apply same feature engineering steps
        df = self.create_time_based_features(df)
        df = self.create_trend_features(df)
        df = self.create_behavioral_features(df)
        df = self.encode_categorical_features(df, fit=False)
        df = self.scale_features(df, fit=False)
        
        # Ensure same feature order as training
        missing_features = set(self.feature_names) - set(df.columns)
        if missing_features:
            warnings.warn(f"Missing features in transform: {missing_features}")
            # Add missing features with zero values
            for feature in missing_features:
                df[feature] = 0
        
        # Reorder columns to match training
        df = df.reindex(columns=self.feature_names, fill_value=0)
        
        return df
    
    def get_feature_importance_names(self) -> List[str]:
        """Get list of feature names for model interpretation"""
        return self.feature_names if self.is_fitted else []

def main():
    """Test feature engineering with sample data"""
    # Load the generated data
    try:
        full_df = pd.read_csv('/home/dave/Projects/churn-prediction-app/data/full_dataset.csv')
        print("Loaded dataset for feature engineering test")
    except FileNotFoundError:
        print("Dataset not found. Please run generate_data.py first.")
        return
    
    # Separate features from labels
    feature_cols = [col for col in full_df.columns if col not in ['customer_id', 'churned', 'churn_probability']]
    X_raw = full_df[feature_cols]
    
    # Initialize and fit feature engineer
    fe = FeatureEngineer()
    X_engineered = fe.fit_transform(X_raw)
    
    print(f"\nOriginal features: {len(feature_cols)}")
    print(f"Engineered features: {len(X_engineered.columns)}")
    print(f"Feature engineering increased features by {len(X_engineered.columns) - len(feature_cols)} ({((len(X_engineered.columns) / len(feature_cols)) - 1) * 100:.1f}%)")
    
    print(f"\nNew engineered features:")
    new_features = set(X_engineered.columns) - set(feature_cols)
    for feature in sorted(new_features):
        print(f"  - {feature}")
    
    # Save engineered features
    X_engineered.to_csv('/home/dave/Projects/churn-prediction-app/data/features_engineered.csv', index=False)
    
    # Test transform on a subset (simulating new data)
    test_df = X_raw.iloc[:10].copy()
    X_test_engineered = fe.transform(test_df)
    
    print(f"\nTransform test successful. Shape: {X_test_engineered.shape}")
    print("Feature engineering module is ready!")

if __name__ == "__main__":
    main()
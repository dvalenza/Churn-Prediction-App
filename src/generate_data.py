"""
Data generator for creating synthetic customer data with realistic churn patterns.
Includes both Shopify and non-Shopify data points.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from typing import Tuple, Dict

class CustomerDataGenerator:
    def __init__(self, n_customers: int = 5000, random_seed: int = 42):
        self.n_customers = n_customers
        np.random.seed(random_seed)
        random.seed(random_seed)
        
        # Define churn probability factors
        self.churn_factors = {
            'failed_payments': 0.4,
            'low_engagement': 0.3,
            'support_tickets': 0.25,
            'skipped_deliveries': 0.35,
            'long_pause': 0.45,
            'declining_orders': 0.3
        }
    
    def generate_shopify_data(self) -> pd.DataFrame:
        """Generate Shopify-native data"""
        data = []
        
        for customer_id in range(1, self.n_customers + 1):
            # Base customer profile
            account_age_days = np.random.gamma(2, 60)  # Skewed towards newer customers
            subscription_tier = np.random.choice(['basic', 'premium', 'deluxe'], p=[0.5, 0.3, 0.2])
            
            # Order patterns
            base_order_freq = {'basic': 30, 'premium': 21, 'deluxe': 14}[subscription_tier]
            days_since_last_order = np.random.exponential(base_order_freq)
            
            # Order values
            base_values = {'basic': 45, 'premium': 75, 'deluxe': 120}
            avg_order_value = np.random.normal(base_values[subscription_tier], 15)
            
            # Calculate trends (last 3 months)
            orders_3mo = max(1, int(np.random.poisson(90 / base_order_freq)))
            order_value_trend = np.random.normal(0, 0.15)  # -15% to +15% trend
            
            # Payment and renewal data
            failed_payments_90d = np.random.poisson(0.5)  # Average 0.5 failed payments per 90d
            successful_renewals = max(1, int(account_age_days / base_order_freq))
            attempted_renewals = successful_renewals + np.random.poisson(0.3)
            
            # Subscription specific
            skipped_deliveries_90d = np.random.poisson(0.8)
            pause_days_total = np.random.gamma(1, 5) if np.random.random() < 0.3 else 0
            
            # Engagement
            days_since_login = np.random.exponential(7)
            discount_usage_90d = np.random.poisson(1.2)
            
            # Support and satisfaction
            refunds_90d = np.random.poisson(0.2)
            shipping_delays_90d = np.random.poisson(0.5)
            
            customer_data = {
                'customer_id': customer_id,
                'account_age_days': account_age_days,
                'subscription_tier': subscription_tier,
                'days_since_last_order': days_since_last_order,
                'avg_order_value': avg_order_value,
                'orders_3mo': orders_3mo,
                'order_value_trend': order_value_trend,
                'failed_payments_90d': failed_payments_90d,
                'successful_renewals': successful_renewals,
                'attempted_renewals': attempted_renewals,
                'skipped_deliveries_90d': skipped_deliveries_90d,
                'pause_days_total': pause_days_total,
                'days_since_login': days_since_login,
                'discount_usage_90d': discount_usage_90d,
                'refunds_90d': refunds_90d,
                'shipping_delays_90d': shipping_delays_90d
            }
            
            data.append(customer_data)
        
        return pd.DataFrame(data)
    
    def generate_non_shopify_data(self, shopify_df: pd.DataFrame) -> pd.DataFrame:
        """Generate non-Shopify data that correlates with churn"""
        non_shopify_data = []
        
        for _, row in shopify_df.iterrows():
            customer_id = row['customer_id']
            
            # Email engagement (from Klaviyo/similar)
            email_open_rate_30d = np.random.beta(2, 3)  # Skewed towards lower rates
            email_click_rate_30d = email_open_rate_30d * np.random.beta(2, 5)  # Clicks < opens
            
            # Website behavior (from GA4/Segment)
            website_sessions_30d = np.random.poisson(3)
            avg_session_duration_min = np.random.gamma(2, 2)
            product_page_views_30d = np.random.poisson(5)
            
            # Support tickets (from Zendesk/Gorgias)
            support_tickets_90d = np.random.poisson(0.4)
            avg_ticket_sentiment = np.random.normal(0.6, 0.2)  # 0=negative, 1=positive
            ticket_resolution_days = np.random.gamma(2, 1.5) if support_tickets_90d > 0 else 0
            
            # Post-delivery surveys
            box_satisfaction_score = np.random.beta(5, 2) * 5  # 1-5 scale, skewed positive
            delivery_rating = np.random.beta(4, 1.5) * 5  # 1-5 scale
            nps_score = np.random.choice(range(0, 11), p=[0.1, 0.05, 0.05, 0.1, 0.1, 0.1, 0.15, 0.15, 0.1, 0.05, 0.05])
            
            # Social and referral
            referrals_made = np.random.poisson(0.3)
            social_shares_90d = np.random.poisson(0.8)
            
            non_shopify_row = {
                'customer_id': customer_id,
                'email_open_rate_30d': email_open_rate_30d,
                'email_click_rate_30d': email_click_rate_30d,
                'website_sessions_30d': website_sessions_30d,
                'avg_session_duration_min': avg_session_duration_min,
                'product_page_views_30d': product_page_views_30d,
                'support_tickets_90d': support_tickets_90d,
                'avg_ticket_sentiment': max(0, min(1, avg_ticket_sentiment)),
                'ticket_resolution_days': ticket_resolution_days,
                'box_satisfaction_score': max(1, min(5, box_satisfaction_score)),
                'delivery_rating': max(1, min(5, delivery_rating)),
                'nps_score': nps_score,
                'referrals_made': referrals_made,
                'social_shares_90d': social_shares_90d
            }
            
            non_shopify_data.append(non_shopify_row)
        
        return pd.DataFrame(non_shopify_data)
    
    def calculate_churn_labels(self, shopify_df: pd.DataFrame, non_shopify_df: pd.DataFrame) -> pd.DataFrame:
        """Generate realistic churn labels based on customer behavior patterns"""
        merged_df = pd.merge(shopify_df, non_shopify_df, on='customer_id')
        churn_labels = []
        
        for _, row in merged_df.iterrows():
            # Calculate churn probability based on multiple factors
            churn_prob = 0.1  # Base churn rate
            
            # Payment issues
            if row['failed_payments_90d'] >= 2:
                churn_prob += 0.4
            elif row['failed_payments_90d'] >= 1:
                churn_prob += 0.2
            
            # Engagement issues
            if row['days_since_login'] > 30:
                churn_prob += 0.3
            elif row['days_since_login'] > 14:
                churn_prob += 0.15
                
            # Email engagement
            if row['email_open_rate_30d'] < 0.1:
                churn_prob += 0.25
            elif row['email_open_rate_30d'] < 0.2:
                churn_prob += 0.1
            
            # Support and satisfaction
            if row['support_tickets_90d'] >= 3:
                churn_prob += 0.3
            elif row['support_tickets_90d'] >= 2:
                churn_prob += 0.15
                
            if row['avg_ticket_sentiment'] < 0.3:
                churn_prob += 0.2
            elif row['avg_ticket_sentiment'] < 0.5:
                churn_prob += 0.1
            
            # Subscription behavior
            if row['skipped_deliveries_90d'] >= 3:
                churn_prob += 0.35
            elif row['skipped_deliveries_90d'] >= 2:
                churn_prob += 0.2
                
            if row['pause_days_total'] > 30:
                churn_prob += 0.45
            elif row['pause_days_total'] > 14:
                churn_prob += 0.2
            
            # Box satisfaction
            if row['box_satisfaction_score'] < 2.5:
                churn_prob += 0.4
            elif row['box_satisfaction_score'] < 3.5:
                churn_prob += 0.2
            
            # NPS
            if row['nps_score'] <= 6:
                churn_prob += 0.3
            elif row['nps_score'] <= 8:
                churn_prob += 0.1
            
            # Order trends
            if row['order_value_trend'] < -0.2:
                churn_prob += 0.25
            elif row['order_value_trend'] < -0.1:
                churn_prob += 0.1
            
            # Cap probability and generate binary label
            churn_prob = min(0.85, churn_prob)  # Cap at 85%
            churned = np.random.random() < churn_prob
            
            churn_labels.append({
                'customer_id': row['customer_id'],
                'churn_probability': churn_prob,
                'churned': int(churned)
            })
        
        return pd.DataFrame(churn_labels)
    
    def generate_complete_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate complete training dataset with features and labels"""
        print("Generating Shopify data...")
        shopify_df = self.generate_shopify_data()
        
        print("Generating non-Shopify data...")
        non_shopify_df = self.generate_non_shopify_data(shopify_df)
        
        print("Calculating churn labels...")
        churn_df = self.calculate_churn_labels(shopify_df, non_shopify_df)
        
        # Merge all data
        features_df = pd.merge(shopify_df, non_shopify_df, on='customer_id')
        final_df = pd.merge(features_df, churn_df, on='customer_id')
        
        # Separate features and labels
        feature_columns = [col for col in final_df.columns if col not in ['customer_id', 'churned', 'churn_probability']]
        X = final_df[feature_columns]
        y = final_df['churned']
        
        print(f"Generated dataset with {len(X)} customers and {len(feature_columns)} features")
        print(f"Churn rate: {y.mean():.2%}")
        
        return X, y, final_df

def main():
    """Generate and save training data"""
    generator = CustomerDataGenerator(n_customers=5000)
    X, y, full_df = generator.generate_complete_dataset()
    
    # Save datasets
    X.to_csv('/home/dave/Projects/churn-prediction-app/data/features.csv', index=False)
    y.to_csv('/home/dave/Projects/churn-prediction-app/data/labels.csv', index=False)
    full_df.to_csv('/home/dave/Projects/churn-prediction-app/data/full_dataset.csv', index=False)
    
    print("\nDataset saved to /home/dave/Projects/churn-prediction-app/data/")
    print("Files created:")
    print("- features.csv: Feature matrix (X)")
    print("- labels.csv: Churn labels (y)")
    print("- full_dataset.csv: Complete dataset with customer IDs")
    
    # Print summary statistics
    print(f"\nDataset Summary:")
    print(f"Total customers: {len(X):,}")
    print(f"Features: {len(X.columns)}")
    print(f"Churn rate: {y.mean():.2%}")
    print(f"Feature columns: {list(X.columns)}")

if __name__ == "__main__":
    main()
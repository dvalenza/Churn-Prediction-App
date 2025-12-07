"""
Offer recommendation engine that maps churn probabilities to specific offers.
Implements business logic to determine appropriate offers based on customer risk.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import json

@dataclass
class Offer:
    """Data class representing a customer offer"""
    offer_type: str
    offer_name: str
    description: str
    value_tier: str  # 'none', 'low', 'high'
    discount_amount: float  # Dollar amount or percentage
    discount_type: str  # 'percentage', 'dollar', 'free_item'
    conditions: str
    expires_days: int
    target_churn_range: Tuple[float, float]  # (min_prob, max_prob)

class OfferEngine:
    """
    Offer recommendation engine for churn prevention.
    Maps churn probabilities to targeted offers.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.offers = self._initialize_offers()
        self.offer_history = {}  # Track offers given to customers
        self.performance_metrics = {}
        
        if config_path:
            self.load_config(config_path)
    
    def _initialize_offers(self) -> List[Offer]:
        """Initialize the catalog of available offers"""
        return [
            # No Offer (Low Risk)
            Offer(
                offer_type="none",
                offer_name="No Offer",
                description="Customer is low risk, no intervention needed",
                value_tier="none",
                discount_amount=0.0,
                discount_type="none",
                conditions="None",
                expires_days=0,
                target_churn_range=(0.0, 0.20)
            ),
            
            # Low Value Offers (Medium Risk)
            Offer(
                offer_type="free_shipping",
                offer_name="Free Shipping Next Box",
                description="Complimentary shipping on your next delivery",
                value_tier="low",
                discount_amount=8.99,
                discount_type="dollar",
                conditions="Valid on next box order only",
                expires_days=30,
                target_churn_range=(0.20, 0.35)
            ),
            
            Offer(
                offer_type="premium_add_on",
                offer_name="Free Premium Add-On",
                description="Premium item included in your next box at no extra charge",
                value_tier="low",
                discount_amount=12.99,
                discount_type="free_item",
                conditions="Premium add-on on next delivery",
                expires_days=21,
                target_churn_range=(0.20, 0.40)
            ),
            
            Offer(
                offer_type="small_discount",
                offer_name="10% Off Next Box",
                description="Save 10% on your upcoming delivery",
                value_tier="low",
                discount_amount=10.0,
                discount_type="percentage",
                conditions="Minimum order $30, single use",
                expires_days=14,
                target_churn_range=(0.25, 0.45)
            ),
            
            # High Value Offers (High Risk)
            Offer(
                offer_type="premium_special",
                offer_name="Free Premium Items",
                description="Premium items FREE with your next order",
                value_tier="high",
                discount_amount=45.99,
                discount_type="free_item",
                conditions="Free premium items added to next box",
                expires_days=14,
                target_churn_range=(0.55, 0.75)
            ),
            
            Offer(
                offer_type="large_discount",
                offer_name="25% Off Next 2 Boxes",
                description="Save 25% on your next two deliveries",
                value_tier="high",
                discount_amount=25.0,
                discount_type="percentage",
                conditions="Valid for next 2 boxes, no minimum",
                expires_days=45,
                target_churn_range=(0.50, 0.70)
            ),
            
            Offer(
                offer_type="premium_upgrade",
                offer_name="Premium Box Upgrade",
                description="Upgrade to premium box tier for 2 months at no extra cost",
                value_tier="high",
                discount_amount=60.0,
                discount_type="dollar",
                conditions="2-month premium upgrade",
                expires_days=21,
                target_churn_range=(0.45, 0.65)
            ),
            
            Offer(
                offer_type="pause_incentive",
                offer_name="Pause + Comeback Bonus",
                description="Pause subscription with 30% off when you return",
                value_tier="high",
                discount_amount=30.0,
                discount_type="percentage",
                conditions="Pause option + return incentive",
                expires_days=60,
                target_churn_range=(0.65, 1.0)
            )
        ]
    
    def get_offer_recommendation(self, 
                               churn_probability: float,
                               customer_id: str,
                               customer_data: Optional[Dict] = None,
                               exclude_recent: bool = True) -> Offer:
        """
        Get offer recommendation based on churn probability and customer context.
        
        Args:
            churn_probability: Predicted churn probability (0.0 to 1.0)
            customer_id: Unique customer identifier
            customer_data: Additional customer context (subscription tier, etc.)
            exclude_recent: Whether to exclude recently given offers
            
        Returns:
            Recommended Offer object
        """
        
        # Filter offers based on churn probability
        suitable_offers = [
            offer for offer in self.offers
            if offer.target_churn_range[0] <= churn_probability <= offer.target_churn_range[1]
        ]
        
        # If no exact match, find closest
        if not suitable_offers:
            suitable_offers = self._find_closest_offers(churn_probability)
        
        # Apply business rules and customer context
        suitable_offers = self._apply_business_rules(
            suitable_offers, customer_id, customer_data, exclude_recent
        )
        
        # Select best offer
        recommended_offer = self._select_best_offer(suitable_offers, churn_probability, customer_data)
        
        # Record offer history
        self._record_offer(customer_id, recommended_offer, churn_probability)
        
        return recommended_offer
    
    def _find_closest_offers(self, churn_probability: float) -> List[Offer]:
        """Find offers with churn ranges closest to the given probability"""
        distances = []
        for offer in self.offers:
            min_range, max_range = offer.target_churn_range
            if churn_probability < min_range:
                distance = min_range - churn_probability
            elif churn_probability > max_range:
                distance = churn_probability - max_range
            else:
                distance = 0  # Within range
            distances.append((offer, distance))
        
        # Sort by distance and return closest offers
        distances.sort(key=lambda x: x[1])
        min_distance = distances[0][1]
        
        return [offer for offer, dist in distances if dist == min_distance]
    
    def _apply_business_rules(self, 
                            offers: List[Offer],
                            customer_id: str,
                            customer_data: Optional[Dict],
                            exclude_recent: bool) -> List[Offer]:
        """Apply business rules to filter offers"""
        filtered_offers = offers.copy()
        
        # Exclude recently given offers
        if exclude_recent and customer_id in self.offer_history:
            recent_offers = self._get_recent_offers(customer_id, days=30)
            filtered_offers = [
                offer for offer in filtered_offers 
                if offer.offer_type not in recent_offers
            ]
        
        # Apply customer-specific rules
        if customer_data:
            filtered_offers = self._apply_customer_rules(filtered_offers, customer_data)
        
        # Ensure at least one offer remains
        if not filtered_offers:
            # Fall back to original offers if all were filtered out
            filtered_offers = offers
        
        return filtered_offers
    
    def _apply_customer_rules(self, offers: List[Offer], customer_data: Dict) -> List[Offer]:
        """Apply customer-specific business rules"""
        filtered_offers = offers.copy()
        
        # Example rules based on customer data
        subscription_tier = customer_data.get('subscription_tier', 'basic')
        account_age_days = customer_data.get('account_age_days', 0)
        failed_payments = customer_data.get('failed_payments_90d', 0)
        
        # New customers (< 30 days) - prefer retention over discount
        if account_age_days < 30:
            # Avoid heavy discounts for new customers
            filtered_offers = [
                offer for offer in filtered_offers
                if not (offer.discount_type == 'percentage' and offer.discount_amount > 15)
            ]
        
        # Payment issues - avoid payment-dependent offers
        if failed_payments >= 2:
            # Prefer pause options over immediate payment offers
            pause_offers = [offer for offer in filtered_offers if 'pause' in offer.offer_type]
            if pause_offers:
                filtered_offers = pause_offers
        
        # Premium customers - prefer premium offers
        if subscription_tier == 'deluxe':
            premium_offers = [
                offer for offer in filtered_offers 
                if offer.value_tier == 'high' or 'premium' in offer.offer_type
            ]
            if premium_offers:
                filtered_offers = premium_offers
        
        return filtered_offers if filtered_offers else offers
    
    def _select_best_offer(self, 
                          offers: List[Offer], 
                          churn_probability: float,
                          customer_data: Optional[Dict]) -> Offer:
        """Select the best offer from filtered list"""
        if len(offers) == 1:
            return offers[0]
        
        # Score offers based on multiple factors
        scored_offers = []
        for offer in offers:
            score = self._calculate_offer_score(offer, churn_probability, customer_data)
            scored_offers.append((offer, score))
        
        # Return highest scoring offer
        scored_offers.sort(key=lambda x: x[1], reverse=True)
        return scored_offers[0][0]
    
    def _calculate_offer_score(self, 
                             offer: Offer, 
                             churn_probability: float,
                             customer_data: Optional[Dict]) -> float:
        """Calculate offer suitability score"""
        score = 0.0
        
        # Base score from churn probability fit
        min_prob, max_prob = offer.target_churn_range
        if min_prob <= churn_probability <= max_prob:
            # Perfect fit gets full points
            range_center = (min_prob + max_prob) / 2
            score += 100 - abs(churn_probability - range_center) * 100
        else:
            # Penalty for being outside range
            if churn_probability < min_prob:
                score += 50 - (min_prob - churn_probability) * 100
            else:
                score += 50 - (churn_probability - max_prob) * 100
        
        # Bonus for offer characteristics
        if customer_data:
            # Premium customers prefer high-value offers
            subscription_tier = customer_data.get('subscription_tier', 'basic')
            if subscription_tier == 'deluxe' and offer.value_tier == 'high':
                score += 20
            elif subscription_tier == 'basic' and offer.value_tier == 'low':
                score += 10
        
        # Historical performance bonus (if available)
        if offer.offer_type in self.performance_metrics:
            success_rate = self.performance_metrics[offer.offer_type].get('success_rate', 0.5)
            score += (success_rate - 0.5) * 40  # ±20 points based on performance
        
        return max(0, score)  # Ensure non-negative score
    
    def _record_offer(self, customer_id: str, offer: Offer, churn_probability: float):
        """Record offer in customer history"""
        if customer_id not in self.offer_history:
            self.offer_history[customer_id] = []
        
        offer_record = {
            'offer_type': offer.offer_type,
            'offer_name': offer.offer_name,
            'churn_probability': churn_probability,
            'timestamp': datetime.now().isoformat(),
            'expires': (datetime.now() + timedelta(days=offer.expires_days)).isoformat()
        }
        
        self.offer_history[customer_id].append(offer_record)
        
        # Keep only last 10 offers per customer
        if len(self.offer_history[customer_id]) > 10:
            self.offer_history[customer_id] = self.offer_history[customer_id][-10:]
    
    def _get_recent_offers(self, customer_id: str, days: int = 30) -> List[str]:
        """Get list of offer types given to customer in last N days"""
        if customer_id not in self.offer_history:
            return []
        
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_offers = []
        
        for record in self.offer_history[customer_id]:
            offer_date = datetime.fromisoformat(record['timestamp'])
            if offer_date >= cutoff_date:
                recent_offers.append(record['offer_type'])
        
        return recent_offers
    
    def get_batch_recommendations(self, 
                                customers_df: pd.DataFrame,
                                churn_probabilities: np.ndarray) -> pd.DataFrame:
        """
        Get offer recommendations for a batch of customers.
        
        Args:
            customers_df: DataFrame with customer data
            churn_probabilities: Array of churn probabilities
            
        Returns:
            DataFrame with customer IDs and recommended offers
        """
        recommendations = []
        
        for idx, (_, customer_row) in enumerate(customers_df.iterrows()):
            customer_id = str(customer_row.get('customer_id', f'customer_{idx}'))
            churn_prob = churn_probabilities[idx]
            
            # Convert customer row to dict for business rules
            customer_data = customer_row.to_dict()
            
            # Get recommendation
            offer = self.get_offer_recommendation(
                churn_probability=churn_prob,
                customer_id=customer_id,
                customer_data=customer_data
            )
            
            recommendations.append({
                'customer_id': customer_id,
                'churn_probability': churn_prob,
                'offer_type': offer.offer_type,
                'offer_name': offer.offer_name,
                'offer_description': offer.description,
                'value_tier': offer.value_tier,
                'discount_amount': offer.discount_amount,
                'discount_type': offer.discount_type,
                'conditions': offer.conditions,
                'expires_days': offer.expires_days
            })
        
        return pd.DataFrame(recommendations)
    
    def update_performance_metrics(self, offer_results: Dict[str, Dict]):
        """Update offer performance metrics based on results"""
        self.performance_metrics.update(offer_results)
    
    def get_offer_summary(self) -> Dict:
        """Get summary of all available offers"""
        summary = {
            'total_offers': len(self.offers),
            'by_tier': {'none': 0, 'low': 0, 'high': 0},
            'offers': []
        }
        
        for offer in self.offers:
            summary['by_tier'][offer.value_tier] += 1
            summary['offers'].append({
                'type': offer.offer_type,
                'name': offer.offer_name,
                'tier': offer.value_tier,
                'value': offer.discount_amount,
                'churn_range': offer.target_churn_range
            })
        
        return summary
    
    def save_config(self, config_path: str):
        """Save offer configuration to file"""
        config = {
            'offers': [
                {
                    'offer_type': offer.offer_type,
                    'offer_name': offer.offer_name,
                    'description': offer.description,
                    'value_tier': offer.value_tier,
                    'discount_amount': offer.discount_amount,
                    'discount_type': offer.discount_type,
                    'conditions': offer.conditions,
                    'expires_days': offer.expires_days,
                    'target_churn_range': offer.target_churn_range
                }
                for offer in self.offers
            ],
            'performance_metrics': self.performance_metrics
        }
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def load_config(self, config_path: str):
        """Load offer configuration from file"""
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Rebuild offers from config
        self.offers = [
            Offer(**offer_data) for offer_data in config['offers']
        ]
        
        self.performance_metrics = config.get('performance_metrics', {})

def main():
    """Test offer engine functionality"""
    
    print("Testing Offer Recommendation Engine")
    print("=" * 40)
    
    # Initialize engine
    engine = OfferEngine()
    
    # Print offer summary
    summary = engine.get_offer_summary()
    print(f"\nTotal offers available: {summary['total_offers']}")
    print(f"By tier: {summary['by_tier']}")
    
    # Test individual recommendations
    test_cases = [
        (0.05, "Low risk customer"),
        (0.15, "Low-medium risk customer"),
        (0.30, "Medium risk customer"),
        (0.45, "Medium-high risk customer"),
        (0.60, "High risk customer"),
        (0.80, "Very high risk customer")
    ]
    
    print(f"\nTesting individual recommendations:")
    print("-" * 50)
    
    for churn_prob, description in test_cases:
        customer_data = {
            'subscription_tier': 'premium',
            'account_age_days': 120,
            'failed_payments_90d': 0
        }
        
        offer = engine.get_offer_recommendation(
            churn_probability=churn_prob,
            customer_id=f"test_customer_{int(churn_prob*100)}",
            customer_data=customer_data
        )
        
        print(f"{description} (p={churn_prob:.2f}):")
        print(f"  → {offer.offer_name}")
        print(f"    {offer.description}")
        print(f"    Value: ${offer.discount_amount:.2f} ({offer.value_tier} tier)")
        print(f"    Expires: {offer.expires_days} days")
        print()
    
    # Test batch recommendations
    print("Testing batch recommendations...")
    test_customers = pd.DataFrame({
        'customer_id': [1, 2, 3, 4, 5],
        'subscription_tier': ['basic', 'premium', 'deluxe', 'basic', 'premium'],
        'account_age_days': [15, 120, 300, 45, 200],
        'failed_payments_90d': [0, 1, 0, 2, 0]
    })
    
    test_probabilities = np.array([0.1, 0.25, 0.45, 0.65, 0.8])
    
    batch_results = engine.get_batch_recommendations(test_customers, test_probabilities)
    print("\nBatch Results:")
    for _, row in batch_results.iterrows():
        print(f"Customer {row['customer_id']}: {row['offer_name']} (p={row['churn_probability']:.2f})")
    
    print("\nOffer engine testing completed!")

if __name__ == "__main__":
    main()
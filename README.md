# Churn Prediction App

A Python application that predicts customer churn for subscription box businesses using neural networks and recommends personalized offers based on Shopify and non-Shopify data.

## Churn Definition

In this model, **customer churn** is defined as a composite risk score based on multiple behavioral indicators rather than a simple binary event. The model predicts the probability that a customer will cancel their subscription within the next billing cycle based on:

### Primary Churn Indicators:
- **Payment Issues**: Failed payments (≥2 failures = high risk)
- **Engagement Decline**: Low email open rates (<10%), infrequent logins (>30 days)
- **Subscription Behavior**: Multiple skipped deliveries (≥3), extended pauses (>30 days)
- **Satisfaction Signals**: Low box ratings (<2.5/5), negative support sentiment (<0.3)
- **Order Patterns**: Declining order values (>20% decrease), reduced frequency

### Churn Probability Calculation:
- **Base Rate**: 10% (industry baseline)
- **Payment Issues**: +40% (≥2 failures), +20% (1 failure)
- **Login Inactivity**: +30% (>30 days), +15% (>14 days)  
- **Email Disengagement**: +25% (<10% open rate), +10% (<20% open rate)
- **Support Issues**: +30% (≥3 tickets), +15% (≥2 tickets), +20% (negative sentiment <0.3)
- **Subscription Behavior**: +35% (≥3 skips), +45% (>30 day pause)
- **Satisfaction**: +40% (box rating <2.5), +30% (NPS ≤6)
- **Order Decline**: +25% (>20% value drop), +10% (>10% value drop)
- **Final Score**: Capped at 85% maximum probability
- **Binary Label**: Generated probabilistically for training (random < probability = churned)

This approach captures "soft churn" (gradual disengagement) before "hard churn" (actual cancellation), enabling proactive intervention.

## Features

- **Neural Network Model**: Feedforward neural network for churn probability prediction
- **Feature Engineering**: Extracts time-based, trend, and behavioral features
- **Offer Engine**: Maps churn probabilities to offer types (none, low value, high value)
- **Real-time Predictions**: Fast customer scoring on login

## Quick Start

```bash
# Activate your virtual environment first
source .venv/bin/activate  # or: conda activate your_env

# Install dependencies
pip install -r requirements.txt

# Train the complete pipeline (REQUIRED FIRST)
python3 train_pipeline.py

# Run the example demo
python3 example.py
```

## Manual Setup (Optional)

```bash
pip install -r requirements.txt
python src/generate_data.py  # Generate training data
python src/feature_engineering.py  # Engineer features
python src/churn_model.py    # Train the neural network
python example.py            # Run example predictions
```

## Architecture

- `src/data_generator.py`: Creates synthetic training data
- `src/feature_engineering.py`: Feature extraction and engineering
- `src/churn_model.py`: Neural network implementation
- `src/offer_engine.py`: Offer recommendation logic
- `src/main_app.py`: Main application interface

## Offer Types

- **None**: < 20% churn probability
- **Low Value**: 20%-55% churn probability (small discounts, free shipping)
- **High Value**: > 55% churn probability (large discounts, premium upgrades)
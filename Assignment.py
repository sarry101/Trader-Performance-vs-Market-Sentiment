"""
Crypto Sentiment Trading Analysis
---------------------------------
This script processes historical trade data and market sentiment to:
1. Prepare and align datasets.
2. Analyze performance (PnL, Win Rate) vs. Sentiment.
3. Segment traders based on frequency and position size.
4. Generate actionable strategy insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Set visualization style
sns.set_theme(style="whitegrid")

def analyze_crypto_performance(hist_path, fg_path):
    # --- PART A: Data Preparation ---
    # 1. Load datasets
    hist_df = pd.read_csv(C:\Users\User\Workspace\historical_data.csv)
    fg_df = pd.read_csv(C:\Users\User\Workspace\fear_greed_index.csv)
    
    # Document shapes and nulls
    print(f"Historical Data: {hist_df.shape[0]} rows, {hist_df.shape[1]} columns")
    print(f"Missing Values: {hist_df.isnull().sum().sum()}")
    
    # 2. Convert Timestamps and Align
    # Format: 02-12-2024 22:50
    hist_df['Timestamp IST'] = pd.to_datetime(hist_df['Timestamp IST'], format='%d-%m-%Y %H:%M')
    hist_df['date'] = hist_df['Timestamp IST'].dt.date
    
    # Fear Greed date format: 2018-02-01
    fg_df['date'] = pd.to_datetime(fg_df['date']).dt.date
    
    # Merge datasets on daily level
    df = pd.merge(hist_df, fg_df, on='date', how='inner')
    
    # 3. Create Key Metrics
    # Filter for closing trades to calculate PnL performance
    df_closing = df[df['Closed PnL'] != 0].copy()
    df_closing['is_win'] = (df_closing['Closed PnL'] > 0).astype(int)
    
    # --- PART B: Analysis ---
    
    # 1. Performance vs Sentiment
    perf_metrics = df_closing.groupby('classification').agg(
        avg_pnl=('Closed PnL', 'mean'),
        win_rate=('is_win', 'mean'),
        trade_count=('Trade ID', 'count')
    ).reset_index()
    
    # 2. Behavioral Metrics
    daily_stats = df.groupby(['date', 'classification']).agg(
        avg_size=('Size USD', 'mean'),
        trade_freq=('Trade ID', 'count'),
        longs=('Direction', lambda x: x.str.contains('Buy|Long').sum()),
        shorts=('Direction', lambda x: x.str.contains('Sell|Short').sum())
    ).reset_index()
    daily_stats['ls_ratio'] = daily_stats['longs'] / daily_stats['shorts'].replace(0, 1)

    # 3. Segmentation (Trader Archetypes)
    trader_metrics = df_closing.groupby('Account').agg(
        total_pnl=('Closed PnL', 'sum'),
        win_rate=('is_win', 'mean'),
        avg_size=('Size USD', 'mean'),
        frequency=('Trade ID', 'count')
    ).fillna(0)
    
    # Scaling for Clustering (Bonus)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(trader_metrics)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    trader_metrics['cluster'] = kmeans.fit_predict(scaled_features)
    
    return df_closing, perf_metrics, daily_stats, trader_metrics

# Execute Analysis
hist_path = 'historical_data (1).csv'
fg_path = 'fear_greed_index (1).csv'
df_closing, perf, daily, traders = analyze_crypto_performance(hist_path, fg_path)

# --- VISUALIZATION ---
# Insight 1: Win Rate by Sentiment
plt.figure(figsize=(10, 5))
sns.barplot(data=perf, x='classification', y='win_rate', palette='viridis')
plt.title('Win Rate by Market Sentiment')
plt.ylabel('Win Rate (%)')
plt.savefig('win_rate_sentiment.png')

# Insight 2: Frequency vs Sentiment
plt.figure(figsize=(10, 5))
sns.boxplot(data=daily, x='classification', y='trade_freq', showfliers=False)
plt.title('Daily Trading Frequency Distribution by Sentiment')
plt.savefig('freq_sentiment.png')

# Display Summary
print("\n--- Performance Summary ---")
print(perf)
print("\n--- Trader Segments (First 5) ---")
print(traders.head())
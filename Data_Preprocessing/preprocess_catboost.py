import pandas as pd
import numpy as np
import os

INPUT_FILE = r'Data_Preprocessing/processed_f1_data.csv'
OUTPUT_FILE = r'Data_Preprocessing/catboost_data.csv'

def preprocess_catboost() -> None:
    print("Loading data for CatBoost preprocessing...")
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found.")
    
    df = pd.read_csv(INPUT_FILE)
    
    # Sort by Driver and Time (Season, Round) to ensure correct shifting
    df = df.sort_values(by=['Driver', 'Season', 'Round']).reset_index(drop=True)
    
    print("Engineering Lag Features...")
    
    # Features that are "Observed Past" (we must shift these)
    # We cannot use the current race's value to predict the current race's result
    obs_features = [
        'avg_lap_time', 'best_lap_time', 'std_lap_time',
        'avg_sector1', 'avg_sector2', 'avg_sector3',
        'avg_tyre_life', 'pit_count', 
        'finish_position', 'grid_position' # We include grid/finish history as features
    ]
    
    # Features that are "Known Future" (we keep these for the current race)
    # Note: grid_position is technically known before the race, so we KEEP current grid
    # But we ALSO want past grid positions as history.
    
    # 1. Shift Observed Features (Previous Race)
    for col in obs_features:
        df[f'prev_{col}'] = df.groupby('Driver')[col].shift(1)
        
    # 2. Rolling Averages (Last 3 and 5 races)
    # Generate rolling metrics across windows of 3 and 5 historical races
    windows = [3, 5]
    for w in windows:
        for col in ['finish_position', 'grid_position', 'avg_lap_time']:
            df[f'rolling_{w}_{col}'] = df.groupby('Driver')[col].transform(lambda x: x.shift(1).rolling(w).mean())
            
    # 3. Cumulative Stats (Season so far)
    # e.g. Average finish position this season (excluding current race)
    df['season_avg_finish'] = df.groupby(['Driver', 'Season'])['finish_position'].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    
    # 4. DNF History
    df['dnf_flag'] = df['dnf_flag'].astype(int)
    df['season_dnf_count'] = df.groupby(['Driver', 'Season'])['dnf_flag'].transform(
        lambda x: x.shift(1).expanding().sum()
    )
    
    # Drop rows where we don't have enough history? 
    # Or fill NaNs. CatBoost handles NaNs well, but let's fill some logical ones.
    # For the first race of a driver, history is empty.
    
    # Fill numeric lags with -1 or mean? CatBoost is okay with NaNs, but let's be explicit for some.
    # Actually, leaving as NaN is often better for trees to learn "missing".
    
    # Select Final Columns for Training
    # Target: finish_position
    # Features: 
    #   - Current Race Knowns: GridPosition, Season, Round, Team, RaceName, Weather (AirTemp, Rain)
    #   - History: prev_*, rolling_*, season_*
    
    keep_cols = [
        'Driver', 'Season', 'Round', 'RaceName', 'Team', # Identifiers / Categorical
        'grid_position', # Current Grid (Critical)
        'avg_air_temp', 'avg_track_temp', 'avg_humidity', 'rainfall_flag', # Current Weather (Known/Forecast)
        'finish_position', # TARGET
        'dnf_flag' # Secondary Target (optional)
    ]
    
    # Add all generated lag columns
    lag_cols = [c for c in df.columns if c.startswith('prev_') or c.startswith('rolling_') or c.startswith('season_')]
    
    final_df = df[keep_cols + lag_cols]
    
    # Drop rows where target is NaN (shouldn't happen if data is clean, but good practice)
    final_df = final_df.dropna(subset=['finish_position'])

    # Split into Train (80%) and Test (20%)
    # Data is already sorted by Time (Season, Round)
    split_idx = int(len(final_df) * 0.8)
    train_df = final_df.iloc[:split_idx]
    test_df = final_df.iloc[split_idx:]

    print(f"Splitting data: Train {train_df.shape} (80%), Test {test_df.shape} (20%)")
    
    TRAIN_OUTPUT = r'Data_Preprocessing/catboost_train.csv'
    TEST_OUTPUT = r'Data_Preprocessing/catboost_test.csv'

    print(f"Saving train data to {TRAIN_OUTPUT}...")
    train_df.to_csv(TRAIN_OUTPUT, index=False)
    
    print(f"Saving test data to {TEST_OUTPUT}...")
    test_df.to_csv(TEST_OUTPUT, index=False)
    
    print("Done.")

if __name__ == "__main__":
    preprocess_catboost()

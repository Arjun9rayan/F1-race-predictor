from typing import List, Dict, Union, Tuple, Any, Optional
import fastf1
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# --- CONFIGURATION ---
# 1. Enable Caching
cache_dir = 'f1_cache'
try:
    fastf1.Cache.enable_cache(cache_dir)
except Exception as e:
    print(f"Warning: Could not enable cache at {cache_dir}. Data download will be slower.\nError: {e}")

# 2. Define Seasons
YEARS = [2022,2023,2024,2025]

def get_track_status_description(status_code: Union[str, int, float]) -> str:
    """Maps FastF1 track status codes to human readable strings."""
    status_map = {
        '1': 'Green',
        '2': 'Yellow',
        '4': 'SC',
        '5': 'Red',
        '6': 'VSC',
        '7': 'VSC Ending'
    }
    # Handle NaN or empty status
    if pd.isna(status_code) or status_code == '':
        return 'Green'
        
    main_code = str(status_code)[-1]
    return status_map.get(main_code, 'Green')

def process_season(years: List[int]) -> pd.DataFrame:
    all_laps_data = []

    for year in years:
        try:
            schedule = fastf1.get_event_schedule(year)
            current_time = pd.Timestamp.now(tz='UTC')
            
            completed_races = schedule[
                (schedule['EventFormat'] != 'testing') & 
                (schedule['Session5Date'] < current_time + timedelta(days=1))
            ]
        except Exception as e:
            print(f"Error fetching schedule for {year}: {e}")
            continue

        print(f"\nProcessing {len(completed_races)} races for season {year}...")

        for _, event in completed_races.iterrows():
            round_num = event['RoundNumber']
            event_name = event['EventName']
            
            print(f"  > Loading {year} Round {round_num}: {event_name}...")

            try:
                session = fastf1.get_session(year, round_num, 'R')
                session.load(telemetry=False, weather=True, messages=True)
            except Exception as e:
                print(f"    Skipping: Could not load session data ({e})")
                continue

            # --- 1. PREPARE LAPS DATA ---
            if session.laps.empty:
                print("    Skipping: No lap data found.")
                continue

            laps = session.laps
            laps['LapStartTime'] = laps['Time'] - laps['LapTime']
            laps.dropna(subset=['LapStartTime'], inplace=True)

            # --- 2. PREPARE WEATHER DATA ---
            # Load weather and perform a backward merge_asof based on lap start times
            weather = session.weather_data
            if not weather.empty:
                weather['Time'] = pd.to_timedelta(weather['Time'])
                weather = weather.sort_values('Time')
                weather_cols = ['Time', 'AirTemp', 'TrackTemp', 'Humidity', 'Rainfall']
                
                laps_with_weather = pd.merge_asof(
                    laps.sort_values('LapStartTime'),
                    weather[weather_cols],
                    left_on='LapStartTime',
                    right_on='Time',
                    direction='backward',
                    suffixes=('', '_weather')
                )
            else:
                laps_with_weather = laps.copy()
                laps_with_weather['AirTemp'] = np.nan
                laps_with_weather['TrackTemp'] = np.nan
                laps_with_weather['Humidity'] = np.nan
                laps_with_weather['Rainfall'] = False

            # --- 3. PREPARE TRACK STATUS (FLAGS) ---
            # Strategy: Merge 'Status', Create 'FlagCondition', Drop 'Status' to avoid collision later
            track_status = session.track_status
            if not track_status.empty:
                track_status['Time'] = pd.to_timedelta(track_status['Time'])
                
                # We use specific suffixes to ensure we can identify the column
                laps_with_status = pd.merge_asof(
                    laps_with_weather.sort_values('LapStartTime'),
                    track_status[['Time', 'Status']].sort_values('Time'),
                    left_on='LapStartTime',
                    right_on='Time',
                    direction='backward',
                    suffixes=('', '_track')
                )
                
                # Identify the column name (it will be 'Status' or 'Status_track')
                ts_col = 'Status_track' if 'Status_track' in laps_with_status.columns else 'Status'
                
                # Create the readable Flag Condition
                laps_with_status['FlagCondition'] = laps_with_status[ts_col].apply(get_track_status_description)
                
                # CRITICAL: Drop the raw track status column so it doesn't conflict with Driver Status later
                laps_with_status = laps_with_status.drop(columns=[ts_col])
                
                # Clean up any extra time columns if they appeared
                if 'Time_track' in laps_with_status.columns:
                    laps_with_status = laps_with_status.drop(columns=['Time_track'])

            else:
                laps_with_status = laps_with_weather
                laps_with_status['FlagCondition'] = 'Green'

            # --- 4. MERGE STATIC DRIVER DATA ---
            results = session.results
            result_cols = [
                'DriverNumber', 'BroadcastName', 'TeamName', 'GridPosition', 
                'Position', 'Status', 'Points'
            ]
            results_renamed = results[result_cols].rename(columns={'Position': 'FinishPosition'})
            
            # Now 'Status' in results won't collide because we deleted the track status column earlier
            final_df = pd.merge(laps_with_status, results_renamed, on='DriverNumber', how='left')

            # --- 5. CALCULATE PIT STOP COLUMNS ---
            # Cumulate pit stops using standard forward summation of IsPitInLap flags
            final_df['IsPitInLap'] = final_df['PitInTime'].notna()
            final_df['IsPitOutLap'] = final_df['PitOutTime'].notna()
            
            final_df = final_df.sort_values(['DriverNumber', 'LapNumber'])
            final_df['PitStopCount'] = final_df.groupby('DriverNumber')['IsPitInLap'].cumsum()

            # --- 6. CALCULATE isFinalLap ---
            max_laps_per_driver = final_df.groupby('DriverNumber')['LapNumber'].transform('max')
            final_df['isFinalLap'] = final_df['LapNumber'] == max_laps_per_driver

            # --- 7. DNF LOGIC ---
            # 'Status' here now correctly refers to the Driver Status (e.g., "Collision", "Finished")
            final_df['IsDNF'] = ~final_df['Status'].isin(['Finished', '+1 Lap', '+2 Laps', '+3 Laps', '+4 Laps', '+5 Laps']) & (final_df['Status'] != 'Disqualified')
            final_df['DidDNFOnLap'] = final_df['IsDNF'] & final_df['isFinalLap']

            # --- 8. FORMAT OUTPUT ---
            output_df = pd.DataFrame({
                'Season': year,
                'Round': round_num,
                'RaceName': event_name,
                'Driver': final_df['BroadcastName'],
                'DriverNumber': final_df['DriverNumber'],
                'Team': final_df['TeamName'],
                'GridPosition': final_df['GridPosition'],
                'FinishPosition': final_df['FinishPosition'],
                'Status': final_df['Status'],  # Driver Status
                'IsDNF': final_df['IsDNF'],
                'DidDNFOnLap': final_df['DidDNFOnLap'],
                'LapNumber': final_df['LapNumber'],
                'isFinalLap': final_df['isFinalLap'],
                'LapTime': final_df['LapTime'].dt.total_seconds(),
                'Sector1Time': final_df['Sector1Time'].dt.total_seconds(),
                'Sector2Time': final_df['Sector2Time'].dt.total_seconds(),
                'Sector3Time': final_df['Sector3Time'].dt.total_seconds(),
                'Position': final_df['Position'],
                'TyreCompound': final_df['Compound'],
                'TyreLife': final_df['TyreLife'],
                'PitStopCount': final_df['PitStopCount'],
                'IsPitInLap': final_df['IsPitInLap'],
                'IsPitOutLap': final_df['IsPitOutLap'],
                'AirTemp': final_df['AirTemp'],
                'TrackTemp': final_df['TrackTemp'],
                'Humidity': final_df['Humidity'],
                'Rainfall': final_df['Rainfall'],
                'FlagCondition': final_df['FlagCondition']
            })

            all_laps_data.append(output_df)

    if all_laps_data:
        total_df = pd.concat(all_laps_data, ignore_index=True)
        return total_df
    else:
        return pd.DataFrame()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print("Starting F1 Granular Data Extraction (2022-2025)...")
    
    df_final = process_season(YEARS)
    
    if not df_final.empty:
        filename = 'f1_granular_laps_2022_2025.csv'
        df_final.to_csv(filename, index=False)
        print(f"\nSUCCESS! Data saved to {filename}")
        print(f"Total Rows: {len(df_final)}")
        
        print("\n--- Verification: Checking DNF Logic ---")
        dnf_drivers = df_final[df_final['IsDNF'] == True]
        if not dnf_drivers.empty:
            sample = dnf_drivers.iloc[0]
            driver = sample['Driver']
            race = sample['RaceName']
            season = sample['Season']
            print(f"Checking {driver} in {season} {race} (Status: {sample['Status']}):")
            
            cols = ['LapNumber', 'IsDNF', 'isFinalLap', 'DidDNFOnLap']
            subset = df_final[
                (df_final['Driver'] == driver) & 
                (df_final['RaceName'] == race) & 
                (df_final['Season'] == season)
            ].tail(3)
            print(subset[cols])
    else:
        print("\nNo data was extracted.")
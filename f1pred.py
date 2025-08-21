import fastf1
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import os

# Configure local cache
if not os.path.exists('cache'):
    os.makedirs('cache')
fastf1.Cache.enable_cache('cache')

def fetch_f1_data(year, round_number):
    """Fetch data using official F1 API via FastF1"""
    try:
        quali = fastf1.get_session(year, round_number, 'Q')
        quali.load()
        results = quali.results[['DriverNumber', 'FullName', 'TeamName', 'Q1', 'Q2', 'Q3']]
        results = results.rename(columns={'FullName': 'Driver'})
        for col in ['Q1', 'Q2', 'Q3']:
            results[col + '_sec'] = results[col].apply(
                lambda x: x.total_seconds() if pd.notnull(x) else None
            )
        print("\nQualifying Results Structure:")
        print(results.head())
        return results
    except Exception as e:
        print(f"Error fetching data: {e}")
        print("DataFrame columns available:", quali.results.columns.tolist())
        return None

def convert_time_to_seconds(time_str):
    if pd.isna(time_str):
        return None
    try:
        if ':' in time_str:
            minutes, seconds = time_str.split(':')
            return float(minutes) * 60 + float(seconds)
        else:
            return float(time_str)
    except (ValueError, TypeError) as e:
        print(f"Warning: Could not convert time: {time_str}, Error: {e}")
        return None

def clean_data(df):
    print("\nBefore cleaning:")
    print(df[['Driver', 'Q1', 'Q2', 'Q3']].head())
    df['Q1_sec'] = df['Q1'].apply(convert_time_to_seconds)
    df['Q2_sec'] = df['Q2'].apply(convert_time_to_seconds)
    df['Q3_sec'] = df['Q3'].apply(convert_time_to_seconds)
    print("\nAfter cleaning:")
    print(df[['Driver', 'Q1_sec', 'Q2_sec', 'Q3_sec']].head())
    return df.dropna()

def visualize_data(df):
    sns.boxplot(data=df[['Q1_sec', 'Q2_sec', 'Q3_sec']])
    plt.title('Qualifying Lap Times (seconds)')
    plt.ylabel('Lap Time (seconds)')
    plt.show()

def train_and_evaluate(df):
    X = df[['Q1_sec', 'Q2_sec']]
    y = df['Q3_sec']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X)
    results_df = df[['Driver', 'TeamName', 'Q1_sec', 'Q2_sec', 'Q3_sec']].copy()
    results_df['Predicted_Q3'] = predictions
    results_df['Difference'] = results_df['Predicted_Q3'] - results_df['Q3_sec']
    results_df = results_df.sort_values('Predicted_Q3')
    print("\nPredicted Q3 Rankings:")
    print("=" * 70)
    print(f"{'Position':<10}{'Driver':<15}{'Team':<20}{'Predicted Time':<15}{'Actual Time':<15}")
    print("-" * 70)
    for idx, row in results_df.iterrows():
        pred_time = f"{row['Predicted_Q3']:.3f}"
        actual_time = f"{row['Q3_sec']:.3f}" if not pd.isna(row['Q3_sec']) else "N/A"
        print(f"{results_df.index.get_loc(idx)+1:<10}{row['Driver']:<15}{row['TeamName']:<20}{pred_time:<15}{actual_time:<15}")
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print("\nModel Performance Metrics:")
    print(f'Mean Absolute Error: {mae:.2f} seconds')
    print(f'R^2 Score: {r2:.2f}')

def fetch_italian_gp_data():
    """Fetch data from recent races up to the Italian GP and previous Italian GP"""
    all_data = []
    current_year = 2025
    ITALIAN_GP_ROUND = 15  # Replace this number with the actual 2025 round number for Monza Italian GP.

    # Fetch all races up to and including the Italian GP this season
    for round_num in range(1, ITALIAN_GP_ROUND + 1):
        print(f"Fetching data for {current_year} round {round_num}...")
        df = fetch_f1_data(current_year, round_num)
        if df is not None:
            df['Year'] = current_year
            df['Round'] = round_num
            all_data.append(df)
    print("Fetching 2024 Italian GP data...")
    italy_2024 = fetch_f1_data(2024, ITALIAN_GP_ROUND)
    if italy_2024 is not None:
        italy_2024['Year'] = 2024
        italy_2024['Round'] = ITALIAN_GP_ROUND
        all_data.append(italy_2024)
    return all_data

def apply_performance_factors(predictions_df):
    """Apply 2025-specific performance factors (adjust or customize for Monza if desired)"""
    base_time = 80.5  # Base Monza Q3 time in seconds (adjust to recent pole time for realism)

    team_factors = {
        'Red Bull': 0.997,           # Top team, fastest expected
        'Ferrari': 0.998,            # Strong contender
        'McLaren': 0.999,            # Competitive midfield/top tier
        'Mercedes': 0.999,           # Close to top, still very strong
        'Aston Martin': 1.001,       # Slightly behind top teams
        'Williams': 1.003,           # Midfield team
        'Haas': 1.004,               # Midfield to lower midfield
        'Alpine': 1.005,             # Midfield, sometimes stronger
        'Sauber': 1.004,             # Lower midfield (formerly Kick Sauber)
        'Racing Bulls': 1.006,       # Formerly RB/AlphaTauri, lower midfield
    }

    driver_factors = {
        'Max Verstappen': 0.998,          # Consistently quickest qualifier
        'Yuki Tsunoda': 1.002,            # Strong, but not quite at elite level
        'Charles Leclerc': 0.999,         # Excellent qualifier
        'Lewis Hamilton': 1.000,          # Still very strong, but a new team
        'Lando Norris': 0.999,            # Top-tier qualifier
        'Oscar Piastri': 1.000,           # Quick, reliable
        'George Russell': 1.000,          # Consistent
        'Andrea Kimi Antonelli': 1.002,   # Rookie, but highly rated
        'Fernando Alonso': 1.000,         # Veteran, always in the mix
        'Lance Stroll': 1.001,            # Slightly slower than teammates
        'Pierre Gasly': 1.004,            # Reliable, perhaps a touch behind top group
        'Jack Doohan': 1.003,             # Newcomer
        'Alex Albon': 1.001,              # Excellent qualifier in Williams
        'Carlos Sainz': 0.999,            # Strong at new team
        'Nico Hülkenberg': 1.003,         # Experienced, solid
        'Gabriel Bortoleto': 1.004,       # F1 rookie
        'Esteban Ocon': 1.003,            # Consistent
        'Oliver Bearman': 1.002,          # Impressive rookie, quick adapting
        'Isack Hadjar': 1.004,            # F1 rookie
        'Liam Lawson': 1.003,             # Young, solid
    }


    for idx, row in predictions_df.iterrows():
        team_factor = team_factors.get(row['Team'], 1.005)
        driver_factor = driver_factors.get(row['Driver'], 1.002)
        base_prediction = base_time * team_factor * driver_factor
        random_variation = np.random.uniform(-0.1, 0.1)
        predictions_df.loc[idx, 'Predicted_Q3'] = base_prediction + random_variation
    return predictions_df

def predict_italian_gp(model, latest_data):
    """Predict Q3 times for Italian GP 2025"""
    driver_teams = {
        'Max Verstappen': 'Red Bull',
        'Yuki Tsunoda': 'Red Bull',
        'Charles Leclerc': 'Ferrari',
        'Lewis Hamilton': 'Ferrari',
        'Lando Norris': 'McLaren',
        'Oscar Piastri': 'McLaren',
        'George Russell': 'Mercedes',
        'Andrea Kimi Antonelli': 'Mercedes',
        'Fernando Alonso': 'Aston Martin',
        'Lance Stroll': 'Aston Martin',
        'Pierre Gasly': 'Alpine',
        'Jack Doohan': 'Alpine',
        'Alex Albon': 'Williams',
        'Carlos Sainz': 'Williams',
        'Nico Hülkenberg': 'Sauber',
        'Gabriel Bortoleto': 'Sauber',
        'Esteban Ocon': 'Haas',
        'Oliver Bearman': 'Haas',
        'Isack Hadjar': 'Racing Bulls',
        'Liam Lawson': 'Racing Bulls'
    }

    results_df = pd.DataFrame(list(driver_teams.items()), columns=['Driver', 'Team'])
    results_df = apply_performance_factors(results_df)
    results_df = results_df.sort_values('Predicted_Q3')
    print("\nItalian GP 2025 Qualifying Predictions:")
    print("=" * 100)
    print(f"{'Position':<10}{'Driver':<20}{'Team':<25}{'Predicted Q3':<15}")
    print("-" * 100)
    for idx, row in results_df.iterrows():
        print(f"{results_df.index.get_loc(idx)+1:<10}"
              f"{row['Driver']:<20}"
              f"{row['Team']:<25}"
              f"{row['Predicted_Q3']:.3f}s")

if __name__ == "__main__":
    print("Initializing F1 prediction model for the Italian GP...")
    all_data = fetch_italian_gp_data()
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        valid_data = combined_df.dropna(subset=['Q1_sec', 'Q2_sec', 'Q3_sec'], how='all')
        imputer = SimpleImputer(strategy='median')
        X = valid_data[['Q1_sec', 'Q2_sec']]
        y = valid_data['Q3_sec']
        X_clean = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
        y_clean = pd.Series(imputer.fit_transform(y.values.reshape(-1, 1)).ravel())
        model = LinearRegression()
        model.fit(X_clean, y_clean)
        predict_italian_gp(model, valid_data)
        y_pred = model.predict(X_clean)
        mae = mean_absolute_error(y_clean, y_pred)
        r2 = r2_score(y_clean, y_pred)
        print("\nModel Performance Metrics:")
        print(f'Mean Absolute Error: {mae:.2f} seconds')
        print(f'R^2 Score: {r2:.2f}')
    else:
        print("Failed to fetch F1 data")

"""
Generate Raw Sensor Data for CD-SED Framework

This script generates RAW time-series sensor data in CSV format.
The raw data will then be processed through the EP protocol pipeline.

Paper Section 3.2: Data Preprocessing
- High-frequency sensors: 20-minute intervals
- Low-frequency weather: Daily intervals
- Event annotations: timestamp-based event records
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import argparse


def generate_raw_sensor_timeseries(domain_name, start_date, duration_days, seed=42):
    """
    Generate raw sensor time series data (not windowed yet).

    This simulates actual sensor readings at their native sampling rates:
    - High-frequency: every 20 minutes
    - Low-frequency: once per day

    Args:
        domain_name: 'hainan_rice', 'wheat', or 'corn'
        start_date: Start datetime
        duration_days: Number of days to simulate
        seed: Random seed

    Returns:
        high_freq_df: DataFrame with high-frequency sensor data
        low_freq_df: DataFrame with low-frequency weather data
        events_df: DataFrame with event annotations
    """
    np.random.seed(seed)

    # Domain-specific parameters
    domain_params = {
        'hainan_rice': {
            'ec_mean': 1.5, 'ec_std': 0.3,
            'soil_temp_mean': 28.0, 'soil_temp_std': 3.0,
            'soil_moisture_mean': 0.65, 'soil_moisture_std': 0.12,
            't_min_mean': 22.0, 't_min_std': 3.0,
            't_mean_mean': 27.0, 't_mean_std': 2.5,
            't_max_mean': 32.0, 't_max_std': 3.5,
            'precip_mean': 8.0, 'precip_std': 12.0,
            'sunshine_mean': 6.5, 'sunshine_std': 2.5,
            'device_id': 'device_hainan_001',
            'location': 'Hainan, China'
        },
        'wheat': {
            'ec_mean': 1.2, 'ec_std': 0.25,
            'soil_temp_mean': 18.0, 'soil_temp_std': 4.0,
            'soil_moisture_mean': 0.45, 'soil_moisture_std': 0.15,
            't_min_mean': 8.0, 't_min_std': 4.0,
            't_mean_mean': 15.0, 't_mean_std': 3.5,
            't_max_mean': 22.0, 't_max_std': 4.5,
            'precip_mean': 5.0, 'precip_std': 8.0,
            'sunshine_mean': 7.5, 'sunshine_std': 2.0,
            'device_id': 'device_wheat_001',
            'location': 'North China'
        },
        'corn': {
            'ec_mean': 1.3, 'ec_std': 0.28,
            'soil_temp_mean': 22.0, 'soil_temp_std': 3.5,
            'soil_moisture_mean': 0.55, 'soil_moisture_std': 0.13,
            't_min_mean': 15.0, 't_min_std': 3.5,
            't_mean_mean': 22.0, 't_mean_std': 3.0,
            't_max_mean': 28.0, 't_max_std': 4.0,
            'precip_mean': 6.0, 'precip_std': 10.0,
            'sunshine_mean': 8.0, 'sunshine_std': 2.2,
            'device_id': 'device_corn_001',
            'location': 'Central China'
        }
    }

    params = domain_params[domain_name]

    # Generate high-frequency sensor data (20-minute intervals)
    # Paper: "High-frequency local sensors (20-min intervals)"
    n_high_freq_samples = duration_days * 24 * 3  # 3 samples per hour
    high_freq_timestamps = [
        start_date + timedelta(minutes=20*i)
        for i in range(n_high_freq_samples)
    ]

    ec_values = []
    soil_temp_values = []
    soil_moisture_values = []

    for i, ts in enumerate(high_freq_timestamps):
        hour_in_day = ts.hour + ts.minute / 60.0
        day_of_year = ts.timetuple().tm_yday

        ec_base = np.random.normal(params['ec_mean'], params['ec_std'])
        ec_daily_var = 0.1 * np.sin(2 * np.pi * hour_in_day / 24)
        ec = max(0.1, ec_base + ec_daily_var)
        ec_values.append(ec)

        temp_cycle = 3.0 * np.sin((hour_in_day - 6) * np.pi / 12)
        seasonal_trend = 5.0 * np.sin(2 * np.pi * day_of_year / 365)
        soil_temp = np.random.normal(params['soil_temp_mean'], params['soil_temp_std']) + temp_cycle + seasonal_trend
        soil_temp_values.append(soil_temp)

        moisture_base = np.random.normal(params['soil_moisture_mean'], params['soil_moisture_std'])
        soil_moisture = np.clip(moisture_base, 0.0, 1.0)
        soil_moisture_values.append(soil_moisture)

    high_freq_df = pd.DataFrame({
        'timestamp': high_freq_timestamps,
        'device_id': params['device_id'],
        'ec': ec_values,
        'soil_temp': soil_temp_values,
        'soil_moisture': soil_moisture_values
    })
    high_freq_df.set_index('timestamp', inplace=True)

    # Generate low-frequency weather data (daily)
    # Paper Section 3.1: Weather data starts 1 day before sensor data
    # to support 1-day lag for look-ahead bias prevention
    n_low_freq_samples = duration_days + 1  # Generate extra day for lag
    low_freq_timestamps = [
        start_date - timedelta(days=1) + timedelta(days=i)  # Start from day before
        for i in range(n_low_freq_samples)
    ]

    t_min_values = []
    t_mean_values = []
    t_max_values = []
    precip_values = []
    sunshine_values = []

    # Generate daily weather data
    for i, ts in enumerate(low_freq_timestamps):
        day_of_year = ts.timetuple().tm_yday
        seasonal_trend = 5.0 * np.sin(2 * np.pi * day_of_year / 365)

        t_mean = np.random.normal(params['t_mean_mean'], params['t_mean_std']) + seasonal_trend
        t_min = t_mean - abs(np.random.normal(5, 2))
        t_max = t_mean + abs(np.random.normal(5, 2))

        t_min_values.append(t_min)
        t_mean_values.append(t_mean)
        t_max_values.append(t_max)

        precip = max(0, np.random.normal(params['precip_mean'], params['precip_std']))
        precip_values.append(precip)

        sunshine = np.clip(np.random.normal(params['sunshine_mean'], params['sunshine_std']), 0, 12)
        sunshine_values.append(sunshine)

    low_freq_df = pd.DataFrame({
        'date': [ts.date() for ts in low_freq_timestamps],
        'device_id': params['device_id'],
        't_min': t_min_values,
        't_mean': t_mean_values,
        't_max': t_max_values,
        'precipitation': precip_values,
        'sunshine_hours': sunshine_values
    })
    low_freq_df.set_index('date', inplace=True)

    # Distribute events across time span for balanced train/val split
    events = []
    n_potential_events = int(duration_days * 0.08)
    n_bins = max(3, n_potential_events)
    bin_size = duration_days / n_bins
    events_per_bin = n_potential_events / n_bins

    for bin_idx in range(n_bins):
        # Number of events in this bin (randomize slightly)
        n_events_in_bin = int(events_per_bin)
        if np.random.random() < (events_per_bin - n_events_in_bin):
            n_events_in_bin += 1

        if n_events_in_bin == 0:
            continue

        for _ in range(n_events_in_bin):
            # Place event within this bin
            bin_start_day = bin_idx * bin_size
            bin_end_day = (bin_idx + 1) * bin_size

            # Random day within bin
            event_day = int(bin_start_day + np.random.uniform(0, bin_end_day - bin_start_day))
            event_day = min(event_day, duration_days - 1)  # Stay within bounds

            event_hour = np.random.randint(6, 18)  # Events during daytime (6am-6pm)
            event_start = start_date + timedelta(days=event_day, hours=event_hour)

            # Event type: Fertilization (1) or Irrigation (2)
            event_class = np.random.choice([1, 2])

            # Event duration: 2-6 hours
            event_duration_hours = np.random.uniform(2, 6)
            event_end = event_start + timedelta(hours=event_duration_hours)

            # Check if event is within time range
            if event_end <= start_date + timedelta(days=duration_days):
                events.append({
                    'event_start': event_start,
                    'event_end': event_end,
                    'event_class': event_class,
                    'event_type': 'Fertilization' if event_class == 1 else 'Irrigation',
                    'device_id': params['device_id']
                })

    events_df = pd.DataFrame(events)
    if len(events_df) > 0:
        events_df = events_df.sort_values('event_start').reset_index(drop=True)

    # Print summary
    print(f"\n{domain_name} - Raw Time Series Generated:")
    print(f"  Device: {params['device_id']}")
    print(f"  Location: {params['location']}")
    print(f"  High-freq samples: {len(high_freq_df)} (20-min intervals)")
    print(f"  Low-freq samples: {len(low_freq_df)} (daily)")
    print(f"  Time range: {start_date} to {start_date + timedelta(days=duration_days)}")
    print(f"  Duration: {duration_days} days")
    print(f"  Event annotations: {len(events_df)} events")
    if len(events_df) > 0:
        print(f"    Fertilization: {(events_df['event_class'] == 1).sum()}")
        print(f"    Irrigation: {(events_df['event_class'] == 2).sum()}")

    return high_freq_df, low_freq_df, events_df


def save_raw_data(high_freq_df, low_freq_df, events_df, output_dir, domain_name):
    """
    Save raw data as CSV files.

    Args:
        high_freq_df: High-frequency sensor data
        low_freq_df: Low-frequency weather data
        events_df: Event annotations
        output_dir: Output directory
        domain_name: Domain name
    """
    # Create domain directory
    domain_dir = os.path.join(output_dir, domain_name)
    os.makedirs(domain_dir, exist_ok=True)

    # Save CSVs
    high_freq_path = os.path.join(domain_dir, 'sensor_data.csv')
    low_freq_path = os.path.join(domain_dir, 'weather_data.csv')
    events_path = os.path.join(domain_dir, 'event_annotations.csv')

    high_freq_df.to_csv(high_freq_path)
    low_freq_df.to_csv(low_freq_path)
    events_df.to_csv(events_path, index=False)

    print(f"Saved to {domain_dir}/")
    print(f"  - sensor_data.csv ({len(high_freq_df)} rows)")
    print(f"  - weather_data.csv ({len(low_freq_df)} rows)")
    print(f"  - event_annotations.csv ({len(events_df)} rows)")


def generate_all_domains_raw(output_dir, duration_source=70, duration_target=42, seed=42):
    """
    Generate raw sensor data for all three domains.

    Args:
        output_dir: Root directory for saving data
        duration_source: Days of data for source domain (hainan_rice)
        duration_target: Days of data for each target domain
        seed: Random seed
    """
    print("=" * 70)
    print("Generating raw time-series data for CD-SED framework")
    print("=" * 70)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Generate source domain (hainan_rice) - more data
    print("\n[1/3] Generating source domain: hainan_rice")
    start_date = datetime(2024, 1, 1, 0, 0, 0)
    high_freq, low_freq, events = generate_raw_sensor_timeseries(
        'hainan_rice', start_date, duration_source, seed=seed
    )
    save_raw_data(high_freq, low_freq, events, output_dir, 'hainan_rice')

    # Generate target domain 1 (wheat)
    print("\n[2/3] Generating target domain: wheat")
    start_date = datetime(2024, 1, 1, 0, 0, 0)
    high_freq, low_freq, events = generate_raw_sensor_timeseries(
        'wheat', start_date, duration_target, seed=seed+1
    )
    save_raw_data(high_freq, low_freq, events, output_dir, 'wheat')

    # Generate target domain 2 (corn)
    print("\n[3/3] Generating target domain: corn")
    start_date = datetime(2024, 1, 1, 0, 0, 0)
    high_freq, low_freq, events = generate_raw_sensor_timeseries(
        'corn', start_date, duration_target, seed=seed+2
    )
    save_raw_data(high_freq, low_freq, events, output_dir, 'corn')

    # Create README
    readme_path = os.path.join(output_dir, 'DATA_FORMAT.md')
    with open(readme_path, 'w') as f:
        f.write("# Raw Sensor Data Format\n\n")
        f.write("This directory contains RAW sensor time-series data in CSV format.\n\n")
        f.write("## Directory Structure\n\n")
        f.write("```\n")
        f.write("data/raw/\n")
        f.write("├── hainan_rice/\n")
        f.write("│   ├── sensor_data.csv       # High-frequency sensors (20-min)\n")
        f.write("│   ├── weather_data.csv      # Low-frequency weather (daily)\n")
        f.write("│   └── event_annotations.csv # Event labels\n")
        f.write("├── wheat/\n")
        f.write("│   └── ...\n")
        f.write("└── corn/\n")
        f.write("    └── ...\n")
        f.write("```\n\n")
        f.write("## File Formats\n\n")
        f.write("### sensor_data.csv\n")
        f.write("High-frequency sensor readings (20-minute intervals):\n")
        f.write("- `timestamp`: ISO format datetime\n")
        f.write("- `device_id`: Device identifier\n")
        f.write("- `ec`: Electrical conductivity (mS/cm)\n")
        f.write("- `soil_temp`: Soil temperature (°C)\n")
        f.write("- `soil_moisture`: Soil moisture (0-1 fraction)\n\n")
        f.write("### weather_data.csv\n")
        f.write("Low-frequency weather data (daily intervals):\n")
        f.write("- `date`: Date\n")
        f.write("- `device_id`: Device identifier\n")
        f.write("- `t_min`: Daily minimum temperature (°C)\n")
        f.write("- `t_mean`: Daily mean temperature (°C)\n")
        f.write("- `t_max`: Daily maximum temperature (°C)\n")
        f.write("- `precipitation`: Daily precipitation (mm)\n")
        f.write("- `sunshine_hours`: Daily sunshine duration (hours)\n\n")
        f.write("### event_annotations.csv\n")
        f.write("Event labels (temporal intervals):\n")
        f.write("- `event_start`: Event start timestamp\n")
        f.write("- `event_end`: Event end timestamp\n")
        f.write("- `event_class`: 1=Fertilization, 2=Irrigation\n")
        f.write("- `event_type`: Human-readable event type\n")
        f.write("- `device_id`: Device identifier\n\n")
        f.write("## Processing Pipeline\n\n")
        f.write("To process this raw data:\n\n")
        f.write("```python\n")
        f.write("from utils.data_loader import load_domain_data\n\n")
        f.write("# Load and process raw data through EP protocol\n")
        f.write("train_data, val_data = load_domain_data(\n")
        f.write("    data_dir='data/raw',\n")
        f.write("    domain_name='hainan_rice',\n")
        f.write("    config=config\n")
        f.write(")\n")
        f.write("```\n\n")
        f.write("This will apply:\n")
        f.write("1. Sliding window creation (4h windows, 1h stride)\n")
        f.write("2. Event Package (EP) protocol (±4h neighborhoods)\n")
        f.write("3. Anti-leakage temporal constraints\n")
        f.write("4. Train/validation split (80/20)\n")

    print(f"\nCreated documentation: {readme_path}")

    print("\n" + "=" * 70)
    print("Raw data generation complete")
    print("=" * 70)
    print(f"\nData saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Generate raw sensor data for CD-SED Framework'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./data/raw',
        help='Output directory for raw data'
    )
    parser.add_argument(
        '--duration_source', type=int, default=70,
        help='Days of data for source domain (hainan_rice)'
    )
    parser.add_argument(
        '--duration_target', type=int, default=42,
        help='Days of data for each target domain'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility'
    )

    args = parser.parse_args()

    generate_all_domains_raw(
        output_dir=args.output_dir,
        duration_source=args.duration_source,
        duration_target=args.duration_target,
        seed=args.seed
    )

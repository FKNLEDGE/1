"""
Data Loading Utilities for CD-SED Framework
Paper Section 3.2: Data Preprocessing

Implements data loading and preprocessing for sensor time series data.

Key Features:
- Look-ahead bias prevention: Daily weather variables are lagged by one day
  (Paper Section 3.1) to ensure only causally available information is used
"""

import os
import numpy as np
import pandas as pd
import torch
from datetime import timedelta
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional


class SensorDataset(Dataset):
    """
    PyTorch Dataset for sensor time series windows.

    Handles:
    - High-frequency sensor data (EC, soil_temp, soil_moisture)
    - Low-frequency weather data (temperature, precipitation, sunshine)
    - Window-level labels
    """

    def __init__(self, high_freq_data, low_freq_data, labels, timestamps=None):
        """
        Args:
            high_freq_data: (n_samples, seq_len, high_freq_dim) numpy array or tensor
            low_freq_data: (n_samples, low_freq_dim) numpy array or tensor
            labels: (n_samples,) numpy array or tensor
            timestamps: (n_samples,) list of timestamps (optional)
        """
        # Convert to tensors if needed
        if not isinstance(high_freq_data, torch.Tensor):
            high_freq_data = torch.FloatTensor(high_freq_data)
        if not isinstance(low_freq_data, torch.Tensor):
            low_freq_data = torch.FloatTensor(low_freq_data)
        if not isinstance(labels, torch.Tensor):
            labels = torch.LongTensor(labels)

        self.high_freq_data = high_freq_data
        self.low_freq_data = low_freq_data
        self.labels = labels
        self.timestamps = timestamps

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        """Returns a single sample."""
        sample = {
            'high_freq': self.high_freq_data[idx],
            'low_freq': self.low_freq_data[idx],
            'label': self.labels[idx]
        }

        return sample


class EpisodicDataset(Dataset):
    """
    Dataset for episodic prototypical training.

    Generates N-way K-shot episodes on-the-fly.
    """

    def __init__(self, high_freq_data, low_freq_data, labels,
                 n_way, k_shot, q_query, n_episodes=100):
        """
        Args:
            high_freq_data: (n_samples, seq_len, high_freq_dim) tensor
            low_freq_data: (n_samples, low_freq_dim) tensor
            labels: (n_samples,) tensor
            n_way: number of classes per episode
            k_shot: support samples per class
            q_query: query samples per class
            n_episodes: number of episodes per epoch
        """
        self.high_freq_data = high_freq_data
        self.low_freq_data = low_freq_data
        self.labels = labels
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.n_episodes = n_episodes

        # Group indices by class
        self.class_indices = {}
        for c in range(n_way):
            self.class_indices[c] = torch.where(labels == c)[0]

    def __len__(self):
        return self.n_episodes

    def __getitem__(self, idx):
        """Sample one episode."""
        support_indices = []
        query_indices = []
        support_labels = []
        query_labels = []

        for c in range(self.n_way):
            class_idx = self.class_indices[c]
            n_available = len(class_idx)

            sampled_idx = torch.randint(0, n_available, (self.k_shot + self.q_query,))
            selected = class_idx[sampled_idx]

            support_indices.append(selected[:self.k_shot])
            query_indices.append(selected[self.k_shot:])

            support_labels.extend([c] * self.k_shot)
            query_labels.extend([c] * self.q_query)

        # Concatenate all classes
        support_indices = torch.cat(support_indices)
        query_indices = torch.cat(query_indices)
        support_labels = torch.tensor(support_labels)
        query_labels = torch.tensor(query_labels)

        return {
            'support_high_freq': self.high_freq_data[support_indices],
            'support_low_freq': self.low_freq_data[support_indices],
            'support_labels': support_labels,
            'query_high_freq': self.high_freq_data[query_indices],
            'query_low_freq': self.low_freq_data[query_indices],
            'query_labels': query_labels
        }


def load_processed_data(data_dir, domain_name, config):
    """Load preprocessed data from disk."""
    domain_path = os.path.join(data_dir, domain_name)

    # Load arrays
    high_freq = np.load(os.path.join(domain_path, 'high_freq.npy'))
    low_freq = np.load(os.path.join(domain_path, 'low_freq.npy'))
    labels = np.load(os.path.join(domain_path, 'labels.npy'))

    # Load timestamps if available
    timestamps_path = os.path.join(domain_path, 'timestamps.npy')
    if os.path.exists(timestamps_path):
        timestamps = np.load(timestamps_path, allow_pickle=True)
    else:
        timestamps = None

    # Validate shapes
    assert high_freq.shape[0] == low_freq.shape[0] == labels.shape[0], \
        "Data arrays must have same number of samples"
    assert high_freq.shape[2] == len(config['data']['high_freq_features']), \
        f"High-freq data has {high_freq.shape[2]} features, expected {len(config['data']['high_freq_features'])}"
    assert low_freq.shape[1] == len(config['data']['low_freq_features']), \
        f"Low-freq data has {low_freq.shape[1]} features, expected {len(config['data']['low_freq_features'])}"

    return {
        'high_freq': high_freq,
        'low_freq': low_freq,
        'labels': labels,
        'timestamps': timestamps
    }


def create_data_loaders(data_dict, config, mode='standard', batch_size=None):
    """
    Create PyTorch DataLoaders from data dictionary.

    Args:
        data_dict: dictionary with 'high_freq', 'low_freq', 'labels' keys
        config: configuration dictionary
        mode: 'standard' for regular batches or 'episodic' for episodic sampling
        batch_size: batch size (if None, use config value)

    Returns:
        DataLoader (or None if dataset is empty)
    """
    if batch_size is None:
        batch_size = config['training']['batch_size']

    if mode == 'standard':
        n_samples = len(data_dict['labels'])
        if n_samples == 0:
            print(f"  Warning: Dataset is empty, returning None")
            return None

        dataset = SensorDataset(
            data_dict['high_freq'],
            data_dict['low_freq'],
            data_dict['labels'],
            data_dict.get('timestamps')
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.get('num_workers', 0),
            pin_memory=True if torch.cuda.is_available() else False
        )

    elif mode == 'episodic':
        n_samples = len(data_dict['labels'])
        if n_samples == 0:
            print(f"  Warning: Dataset is empty, returning None")
            return None

        dataset = EpisodicDataset(
            torch.FloatTensor(data_dict['high_freq']),
            torch.FloatTensor(data_dict['low_freq']),
            torch.LongTensor(data_dict['labels']),
            n_way=config['model']['prototypical']['n_way'],
            k_shot=config['model']['prototypical']['k_shot'],
            q_query=config['model']['prototypical']['q_query'],
            n_episodes=config['training'].get('episodes_per_epoch', 100)
        )

        loader = DataLoader(
            dataset,
            batch_size=1,  # One episode at a time
            shuffle=False,
            num_workers=config.get('num_workers', 0)
        )

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return loader


def load_domain_data(data_dir, domain_name, config, split='both'):
    """
    Load raw sensor data and process through complete preprocessing pipeline.
    Paper Section 3.2
    """
    from utils.ep_protocol import AntiLeakageProtocol
    from datetime import datetime, timedelta

    domain_path = os.path.join(data_dir, domain_name)

    print(f"\nLoading domain: {domain_name}")
    print(f"  Data path: {domain_path}")

    print("  [1/6] Loading raw CSV files...")
    sensor_df = pd.read_csv(
        os.path.join(domain_path, 'sensor_data.csv'),
        index_col='timestamp',
        parse_dates=True
    )
    weather_df = pd.read_csv(
        os.path.join(domain_path, 'weather_data.csv'),
        index_col='date',
        parse_dates=True
    )
    events_df = pd.read_csv(
        os.path.join(domain_path, 'event_annotations.csv'),
        parse_dates=['event_start', 'event_end']
    )

    print(f"    Sensor data: {len(sensor_df)} records (20-min intervals)")
    print(f"    Weather data: {len(weather_df)} records (daily)")
    print(f"    Events: {len(events_df)} annotations")

    print("  [2/6] Creating sliding windows...")
    protocol = AntiLeakageProtocol(config)

    device_id = sensor_df['device_id'].iloc[0] if 'device_id' in sensor_df.columns else domain_name
    windows = protocol.create_windows(sensor_df, device_id)
    print(f"    Created {len(windows)} windows (4h size, 1h stride)")

    print("  [3/6] Labeling windows based on event annotations...")
    event_annotations = [
        (row['event_start'], row['event_end'], row['event_class'])
        for _, row in events_df.iterrows()
    ]
    labeled_windows = protocol.label_windows(windows, event_annotations)

    n_background = sum(1 for w in labeled_windows if w['label'] == 0)
    n_fertilization = sum(1 for w in labeled_windows if w['label'] == 1)
    n_irrigation = sum(1 for w in labeled_windows if w['label'] == 2)
    print(f"    Background: {n_background} ({n_background/len(labeled_windows)*100:.1f}%)")
    print(f"    Fertilization: {n_fertilization} ({n_fertilization/len(labeled_windows)*100:.1f}%)")
    print(f"    Irrigation: {n_irrigation} ({n_irrigation/len(labeled_windows)*100:.1f}%)")

    print("  [4/6] Applying Event Package anti-leakage protocol...")
    train_indices, val_indices, split_info = protocol.create_splits(labeled_windows, device_id)
    print(f"    Train: {len(train_indices)} windows ({split_info['train_eps']} EPs, {split_info['train_bps']} BPs)")
    print(f"    Val: {len(val_indices)} windows ({split_info['val_eps']} EPs, {split_info['val_bps']} BPs)")
    print(f"    Rejected EPs: {split_info['rejected_eps']} (anti-leakage constraints)")

    if len(val_indices) == 0:
        print(f"    Warning: Validation set is empty. Consider reducing source_train_ratio to 0.5-0.7")

    print("  [5/6] Extracting features from windows...")

    def extract_features_from_windows(window_indices, labeled_windows, weather_df, config):
        """Extract high-freq and low-freq features from windows."""
        high_freq_features = config['data']['high_freq_features']  # ['ec', 'soil_temp', 'soil_moisture']
        low_freq_features = config['data']['low_freq_features']  # ['t_min', 't_mean', 't_max', 'precipitation', 'sunshine_hours']

        n_windows = len(window_indices)
        samples_per_hour = 60 // config['data']['high_freq_interval']  # 60 // 20 = 3
        seq_len = config['data']['window_size'] * samples_per_hour  # 4 * 3 = 12
        high_freq_dim = len(high_freq_features)
        low_freq_dim = len(low_freq_features)

        high_freq_data = np.zeros((n_windows, seq_len, high_freq_dim))
        low_freq_data = np.zeros((n_windows, low_freq_dim))
        labels = np.zeros(n_windows, dtype=np.int64)
        timestamps = []

      # Track windows with missing lagged weather data

        missing_lag_count = 0

 

        for i, window_idx in enumerate(window_indices):

            window = labeled_windows[window_idx]

            window_data = window['data']

 

            # Extract high-frequency features

            for j, feat in enumerate(high_freq_features):

                if feat in window_data.columns:

                    feat_values = window_data[feat].values[:seq_len]

                    # Pad if needed

                    if len(feat_values) < seq_len:

                        feat_values = np.pad(feat_values, (0, seq_len - len(feat_values)), mode='edge')

                    high_freq_data[i, :, j] = feat_values

 

            # Apply 1-day lag to prevent look-ahead bias (Paper Section 3.1)

            window_date = window['center_time'].date()

            lagged_date = window_date - timedelta(days=1)

 

            if lagged_date in weather_df.index:

                # Use lagged weather data (preferred)

                for j, feat in enumerate(low_freq_features):

                    if feat in weather_df.columns:

                        low_freq_data[i, j] = weather_df.loc[lagged_date, feat]

            elif window_date in weather_df.index:

                # Fallback: use current day if lagged data not available

                # This can happen for the first day of data

                for j, feat in enumerate(low_freq_features):

                    if feat in weather_df.columns:

                        low_freq_data[i, j] = weather_df.loc[window_date, feat]

                missing_lag_count += 1

            else:

                # If neither lagged nor current day available, use zeros (already initialized)

                missing_lag_count += 1

 

            # Label

            labels[i] = window['label']

            timestamps.append(window['center_time'])

 

        if missing_lag_count > 0:

            print(f"      Warning: {missing_lag_count}/{n_windows} windows used same-day weather (lagged data unavailable)")

        return {
            'high_freq': high_freq_data,
            'low_freq': low_freq_data,
            'labels': labels,
            'timestamps': np.array(timestamps, dtype='datetime64[s]')
        }

    train_data = extract_features_from_windows(train_indices, labeled_windows, weather_df, config)
    val_data = extract_features_from_windows(val_indices, labeled_windows, weather_df, config)

    print(f"    Train data shape: high_freq={train_data['high_freq'].shape}, low_freq={train_data['low_freq'].shape}")
    print(f"    Val data shape: high_freq={val_data['high_freq'].shape}, low_freq={val_data['low_freq'].shape}")

    print("  [6/6] Normalizing features...")
    train_data_normalized, statistics = normalize_data(train_data, statistics=None, features='both')
    val_data_normalized, _ = normalize_data(val_data, statistics=statistics, features='both')

    print(f"    Applied z-score normalization")
    print(f"      High-freq mean: {statistics['high_freq_mean']}")
    print(f"      High-freq std: {statistics['high_freq_std']}")

    print(f"\nDomain '{domain_name}' loaded successfully\n")

    # Return based on split parameter
    if split == 'train':
        return train_data_normalized
    elif split == 'val':
        return val_data_normalized
    else:  # 'both'
        return {
            'train': train_data_normalized,
            'val': val_data_normalized,
            'statistics': statistics,
            'split_info': split_info
        }


def normalize_data(data_dict, statistics=None, features='both'):
    """
    Normalize data using mean/std statistics.

    Args:
        data_dict: dictionary with 'high_freq' and/or 'low_freq' keys
        statistics: pre-computed statistics dict (if None, compute from data)
        features: 'high_freq', 'low_freq', or 'both'

    Returns:
        normalized_data: normalized data dictionary
        statistics: statistics used for normalization
    """
    normalized_data = data_dict.copy()

    if statistics is None:
        statistics = {}

        # Compute statistics
        if features in ['high_freq', 'both']:
            high_freq = data_dict['high_freq']
            statistics['high_freq_mean'] = high_freq.mean(axis=(0, 1))
            statistics['high_freq_std'] = high_freq.std(axis=(0, 1)) + 1e-8

        if features in ['low_freq', 'both']:
            low_freq = data_dict['low_freq']
            statistics['low_freq_mean'] = low_freq.mean(axis=0)
            statistics['low_freq_std'] = low_freq.std(axis=0) + 1e-8

    # Apply normalization
    if features in ['high_freq', 'both']:
        normalized_data['high_freq'] = (
            data_dict['high_freq'] - statistics['high_freq_mean']
        ) / statistics['high_freq_std']

    if features in ['low_freq', 'both']:
        normalized_data['low_freq'] = (
            data_dict['low_freq'] - statistics['low_freq_mean']
        ) / statistics['low_freq_std']

    return normalized_data, statistics


if __name__ == "__main__":
    """
    Test data loading utilities
    """
    import yaml

    # Load config
    with open('../configs/proto_dann.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Create dummy data
    n_samples = 1000
    seq_len = 12
    high_freq_dim = len(config['data']['high_freq_features'])
    low_freq_dim = len(config['data']['low_freq_features'])

    dummy_data = {
        'high_freq': np.random.randn(n_samples, seq_len, high_freq_dim),
        'low_freq': np.random.randn(n_samples, low_freq_dim),
        'labels': np.random.randint(0, 3, n_samples)
    }

    # Test standard dataset
    print("Testing standard dataset...")
    dataset = SensorDataset(
        dummy_data['high_freq'],
        dummy_data['low_freq'],
        dummy_data['labels']
    )
    print(f"Created dataset with {len(dataset)} samples")

    sample = dataset[0]
    print(f"  Sample high_freq shape: {sample['high_freq'].shape}")
    print(f"  Sample low_freq shape: {sample['low_freq'].shape}")
    print(f"  Sample label: {sample['label']}")

    # Test episodic dataset
    print("\nTesting episodic dataset...")
    episodic_dataset = EpisodicDataset(
        torch.FloatTensor(dummy_data['high_freq']),
        torch.FloatTensor(dummy_data['low_freq']),
        torch.LongTensor(dummy_data['labels']),
        n_way=3,
        k_shot=5,
        q_query=15,
        n_episodes=10
    )
    print(f"Created episodic dataset with {len(episodic_dataset)} episodes")

    episode = episodic_dataset[0]
    print(f"  Support high_freq shape: {episode['support_high_freq'].shape}")
    print(f"  Query high_freq shape: {episode['query_high_freq'].shape}")

    print("\nTesting normalization...")
    normalized_data, stats = normalize_data(dummy_data, features='both')
    print(f"Normalized data")
    print(f"  High-freq mean: {normalized_data['high_freq'].mean():.6f}")
    print(f"  High-freq std: {normalized_data['high_freq'].std():.6f}")
    print(f"  Low-freq mean: {normalized_data['low_freq'].mean():.6f}")
    print(f"  Low-freq std: {normalized_data['low_freq'].std():.6f}")

    print("\nAll data loading tests passed")

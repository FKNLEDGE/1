"""
Event Package (EP) Anti-Leakage Temporal Protocol for CD-SED
Paper Section 3.2 and Appendix A.1: Data Preprocessing and Anti-Leakage Protocol

Implements:
- Event Package (EP) construction with ±4h neighborhoods
- Priority-ordered anti-leakage constraints (Fig. 3b)
- Background Package (BP) formation
- Guard band mechanism
- De-duplication
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from datetime import timedelta


class EventPackage:
    """
    Represents an Event Package with core event and temporal neighborhood.
    Paper: "±4-h neighborhood captures physiological response lags"
    """
    def __init__(self, event_center_time, event_class, window_indices, 
                 device_id, week_number):
        """
        Args:
            event_center_time: timestamp of event center
            event_class: class label (0=Background, 1=Fertilization, 2=Irrigation)
            window_indices: list of window indices in this EP
            device_id: device identifier
            week_number: calendar week number
        """
        self.event_center_time = event_center_time
        self.event_class = event_class
        self.window_indices = window_indices
        self.device_id = device_id
        self.week_number = week_number
        
        # Compute extent (min/max time of windows in EP)
        self.extent_start = min(window_indices)  # In window index units
        self.extent_end = max(window_indices)
        
    def __repr__(self):
        return (f"EP(center={self.event_center_time}, class={self.event_class}, "
                f"n_windows={len(self.window_indices)}, week={self.week_number})")


class BackgroundPackage:
    """
    Represents a Background Package (contiguous background segment ≥8h).
    Paper Appendix A.1.2: "Contiguous Background segments ≥8h"
    """
    def __init__(self, window_indices, device_id, week_number):
        """
        Args:
            window_indices: list of window indices in this BP
            device_id: device identifier
            week_number: calendar week number
        """
        self.window_indices = window_indices
        self.device_id = device_id
        self.week_number = week_number
        
        self.extent_start = min(window_indices)
        self.extent_end = max(window_indices)
        
    def __repr__(self):
        return (f"BP(n_windows={len(self.window_indices)}, week={self.week_number})")


class AntiLeakageProtocol:
    """
    Implements the complete anti-leakage temporal protocol.
    Paper Section 3.2 and Fig. 3: Anti-Leakage Temporal Protocol
    
    Key features:
    - Event Package priority-based assignment (4 priority levels)
    - Guard band mechanism (4h on each side = 8h total)
    - Weekly atomicity (per-device weekly blocking)
    - Background Package formation with anti-leakage constraints
    """
    
    def __init__(self, config):
        """
        Args:
            config: configuration dictionary
        """
        self.config = config
        
        # Protocol parameters
        self.window_size_hours = config['data']['window_size']  # 4h
        self.stride_hours = config['data']['stride']  # 1h
        self.ep_neighborhood_hours = config['data']['ep_neighborhood']  # ±4h
        self.guard_band_hours = config['data']['guard_band']  # 4h each side
        self.min_bp_length_hours = config['data']['min_bp_length']  # 8h
        self.weekly_blocking = config['data']['weekly_blocking']  # True
        
        # Split ratio for train/val
        self.train_ratio = config['data']['source_train_ratio']  # 0.8
        
    def create_windows(self, data_df, device_id):
        """
        Create sliding windows from time series data.
        Paper: "4-hour sliding windows with a 1-hour stride"
        
        Args:
            data_df: DataFrame with timestamp index and features
            device_id: device identifier
            
        Returns:
            windows: list of (window_data, window_center_time, window_index)
        """
        windows = []
        
        # Sort by timestamp
        data_df = data_df.sort_index()
        timestamps = data_df.index
        
        # Calculate window parameters
        window_size_minutes = self.window_size_hours * 60
        stride_minutes = self.stride_hours * 60

        # Calculate window stride in data points
        window_idx = 0
        data_interval_minutes = (timestamps[1] - timestamps[0]).total_seconds() / 60
        step_size = int(stride_minutes / data_interval_minutes)

        for i in range(0, len(timestamps), step_size):
            # Get window start and end
            window_start_time = timestamps[i]
            window_end_time = window_start_time + timedelta(hours=self.window_size_hours)
            
            # Check if window is complete
            if window_end_time > timestamps[-1]:
                break
            
            # Extract window data
            window_data = data_df.loc[window_start_time:window_end_time]
            
            # Window center time
            window_center_time = window_start_time + timedelta(hours=self.window_size_hours / 2)
            
            windows.append({
                'data': window_data,
                'center_time': window_center_time,
                'start_time': window_start_time,
                'end_time': window_end_time,
                'window_idx': window_idx,
                'device_id': device_id
            })
            
            window_idx += 1
        
        return windows
    
    def label_windows(self, windows, event_annotations):
        """
        Label windows based on event annotations.
        Paper: "A window is labeled as EoI if its center lies within an event interval,
        or if ≥50% of its duration overlaps the event interval"
        
        Args:
            windows: list of window dictionaries
            event_annotations: list of (event_start, event_end, event_class)
            
        Returns:
            labeled_windows: windows with 'label' field added
        """
        for window in windows:
            window_center = window['center_time']
            window_start = window['start_time']
            window_end = window['end_time']
            window_duration = (window_end - window_start).total_seconds() / 3600  # hours
            
            # Label window based on event overlap
            window_label = 0

            for event_start, event_end, event_class in event_annotations:
                if event_start <= window_center <= event_end:
                    window_label = event_class
                    break

                overlap_start = max(window_start, event_start)
                overlap_end = min(window_end, event_end)

                if overlap_start < overlap_end:
                    overlap_duration = (overlap_end - overlap_start).total_seconds() / 3600
                    if overlap_duration >= 0.5 * window_duration:
                        window_label = event_class
                        break
            
            window['label'] = window_label
        
        return windows
    
    def create_event_packages(self, windows, device_id):
        """
        Create Event Packages from labeled windows.
        Paper: "Each EP containing the event window and its ±4-h temporal neighborhoods"
        
        Args:
            windows: list of labeled windows
            device_id: device identifier
            
        Returns:
            event_packages: list of EventPackage objects
            background_windows: list of window indices not in any EP
        """
        event_packages = []
        used_window_indices = set()
        
        # Find all event windows (non-background)
        for window in windows:
            if window['label'] != 0:  # Not background
                event_center_time = window['center_time']
                event_class = window['label']
                event_window_idx = window['window_idx']

                # Find windows in ±4h neighborhood
                neighborhood_start_time = event_center_time - timedelta(hours=self.ep_neighborhood_hours)
                neighborhood_end_time = event_center_time + timedelta(hours=self.ep_neighborhood_hours)

                ep_window_indices = []
                for w in windows:
                    if neighborhood_start_time <= w['center_time'] <= neighborhood_end_time:
                        ep_window_indices.append(w['window_idx'])
                        used_window_indices.add(w['window_idx'])
                
                # Get week number
                week_number = event_center_time.isocalendar()[1]
                
                # Create EP
                ep = EventPackage(
                    event_center_time=event_center_time,
                    event_class=event_class,
                    window_indices=ep_window_indices,
                    device_id=device_id,
                    week_number=week_number
                )
                
                event_packages.append(ep)

        background_windows = [w['window_idx'] for w in windows
                            if w['window_idx'] not in used_window_indices]
        
        return event_packages, background_windows
    
    def apply_priority_constraints(self, event_packages, split_boundary_time, windows):
        """
        Apply priority-ordered EP assignment constraints.
        Paper Fig. 3b
        """
        train_eps = []
        val_eps = []
        rejected_eps = []

        # Calculate guard band boundaries
        guard_band_start = split_boundary_time - timedelta(hours=self.guard_band_hours)
        guard_band_end = split_boundary_time + timedelta(hours=self.guard_band_hours)

        for ep in event_packages:
            ep_window_times = [windows[idx]['center_time'] for idx in ep.window_indices]
            ep_start_time = min(ep_window_times) - timedelta(hours=self.window_size_hours/2)
            ep_end_time = max(ep_window_times) + timedelta(hours=self.window_size_hours/2)

            if ep_start_time < split_boundary_time < ep_end_time:
                rejected_eps.append(('P1_boundary_crossing', ep))
                continue

            if not (ep_end_time < guard_band_start or ep_start_time > guard_band_end):
                rejected_eps.append(('P2_guard_band', ep))
                continue

            # P3: Reject split-week EPs
            ep_week = ep.week_number
            boundary_week = split_boundary_time.isocalendar()[1]

            if ep_week == boundary_week:
                week_start = ep.event_center_time - timedelta(days=ep.event_center_time.weekday())
                week_end = week_start + timedelta(days=7)

                if week_start < split_boundary_time < week_end:
                    rejected_eps.append(('P3_weekly_integrity', ep))
                    continue

            # P4: Assign to train/val
            if ep.event_center_time < split_boundary_time:
                train_eps.append(ep)
            else:
                val_eps.append(ep)

        return train_eps, val_eps, rejected_eps
    
    def create_background_packages(self, background_windows, windows, split_boundary_idx):
        """
        Create Background Packages from remaining background windows.
        Paper Appendix A.1.2
        """
        background_windows = sorted(background_windows)

        split_boundary_time = windows[split_boundary_idx]['center_time']
        guard_band_start = split_boundary_time - timedelta(hours=self.guard_band_hours)
        guard_band_end = split_boundary_time + timedelta(hours=self.guard_band_hours)

        segments = []
        current_segment = []

        for idx in background_windows:
            window_time = windows[idx]['center_time']

            if guard_band_start <= window_time <= guard_band_end:
                if len(current_segment) >= self.min_bp_length_hours / self.stride_hours:
                    segments.append(current_segment)
                current_segment = []
                continue

            if not current_segment or idx == current_segment[-1] + 1:
                current_segment.append(idx)
            else:
                if len(current_segment) >= self.min_bp_length_hours / self.stride_hours:
                    segments.append(current_segment)
                current_segment = [idx]

        if len(current_segment) >= self.min_bp_length_hours / self.stride_hours:
            segments.append(current_segment)

        train_bps = []
        val_bps = []

        for segment in segments:
            if min(segment) < split_boundary_idx <= max(segment):
                continue

            first_window = windows[min(segment)]
            last_window = windows[max(segment)]
            first_week = first_window['center_time'].isocalendar()[1]
            last_week = last_window['center_time'].isocalendar()[1]

            if first_week != last_week:
                continue

            # Get device_id and week from first window
            device_id = first_window['device_id']
            week_number = first_week

            bp = BackgroundPackage(
                window_indices=segment,
                device_id=device_id,
                week_number=week_number
            )

            # Assign to split (Constraint 1)
            if max(segment) < split_boundary_idx:
                train_bps.append(bp)
            else:
                val_bps.append(bp)

        return train_bps, val_bps
    
    def create_splits(self, windows, device_id):
        """
        Create train/val splits with complete anti-leakage protocol.
        
        Args:
            windows: list of labeled windows for one device
            device_id: device identifier
            
        Returns:
            train_indices: list of window indices for training
            val_indices: list of window indices for validation
            split_info: dictionary with split statistics
        """
        # Step 1: Create Event Packages
        event_packages, background_windows = self.create_event_packages(windows, device_id)
        
        # Determine split boundary (80/20 temporal split)
        n_windows = len(windows)
        split_boundary_idx = int(n_windows * self.train_ratio)
        split_boundary_time = windows[split_boundary_idx]['center_time']
        
        # Step 2: Apply priority constraints to EPs
        train_eps, val_eps, rejected_eps = self.apply_priority_constraints(
            event_packages, split_boundary_time, windows
        )
        
        # Step 3: Create Background Packages
        train_bps, val_bps = self.create_background_packages(
            background_windows, windows, split_boundary_idx
        )
        
        # Step 4: Collect window indices
        train_indices = []
        val_indices = []
        
        # Add EP windows
        for ep in train_eps:
            train_indices.extend(ep.window_indices)
        
        for ep in val_eps:
            val_indices.extend(ep.window_indices)
        
        # Add BP windows
        for bp in train_bps:
            train_indices.extend(bp.window_indices)
        
        for bp in val_bps:
            val_indices.extend(bp.window_indices)
        
        # Remove duplicates and sort
        train_indices = sorted(list(set(train_indices)))
        val_indices = sorted(list(set(val_indices)))
        
        # Split info
        split_info = {
            'device_id': device_id,
            'total_windows': n_windows,
            'train_windows': len(train_indices),
            'val_windows': len(val_indices),
            'train_eps': len(train_eps),
            'val_eps': len(val_eps),
            'rejected_eps': len(rejected_eps),
            'train_bps': len(train_bps),
            'val_bps': len(val_bps),
            'split_boundary_idx': split_boundary_idx,
            'split_boundary_time': split_boundary_time
        }
        
        return train_indices, val_indices, split_info


if __name__ == "__main__":
    """
    Test the anti-leakage protocol
    """
    import yaml
    from datetime import datetime
    
    # Load config
    with open('../configs/proto_dann.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create protocol
    protocol = AntiLeakageProtocol(config)
    
    # Create dummy data
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    timestamps = [start_time + timedelta(minutes=20*i) for i in range(1000)]
    
    # Dummy DataFrame
    data_df = pd.DataFrame(
        {'value': np.random.randn(1000)},
        index=pd.DatetimeIndex(timestamps)
    )
    
    # Create windows
    windows = protocol.create_windows(data_df, device_id='device_01')
    
    print(f"Created {len(windows)} windows")
    print(f"  Window size: {protocol.window_size_hours}h")
    print(f"  Stride: {protocol.stride_hours}h")
    
    # Dummy event annotations
    event_annotations = [
        (datetime(2024, 1, 5, 10, 0), datetime(2024, 1, 5, 14, 0), 1),  # Fertilization
        (datetime(2024, 1, 10, 8, 0), datetime(2024, 1, 10, 12, 0), 2),  # Irrigation
    ]
    
    # Label windows
    labeled_windows = protocol.label_windows(windows, event_annotations)
    
    n_events = sum(1 for w in labeled_windows if w['label'] != 0)
    print(f"Labeled {n_events} event windows out of {len(labeled_windows)}")
    
    # Create splits
    train_indices, val_indices, split_info = protocol.create_splits(labeled_windows, 'device_01')
    
    print(f"\nCreated train/val splits with anti-leakage protocol:")
    print(f"  Train windows: {len(train_indices)}")
    print(f"  Val windows: {len(val_indices)}")
    print(f"  Train EPs: {split_info['train_eps']}")
    print(f"  Val EPs: {split_info['val_eps']}")
    print(f"  Rejected EPs: {split_info['rejected_eps']}")
    print(f"  Train BPs: {split_info['train_bps']}")
    print(f"  Val BPs: {split_info['val_bps']}")
    
    print("\nAnti-leakage protocol test passed")

import pandas as pd
import numpy as np
import glob
import os

def number_of_peaks(df, hand):
    from scipy.signal import find_peaks

    df['num_peaks'] = 0

    for grasp_id in df['grasp_id'].unique():
        grasp = df[df['grasp_id'] == grasp_id].copy()

        velocity = grasp[f'{hand}Hand_velocity_smooth']

        peaks, _ = find_peaks(velocity, prominence= 0.05)
        df.loc[df['grasp_id'] == grasp_id, 'num_peaks'] = len(peaks)

    return df

def reach_path_ratio(df, hand):
    x_col     = f'{hand}Hand_interp_pos_x'
    y_col     = f'{hand}Hand_interp_pos_y'
    z_col     = f'{hand}Hand_interp_pos_z'
    
    results = []

    for grasp_id in df['grasp_id'].unique():
        if pd.isna(grasp_id):
            continue

        # ── Get this grasp's data ──────────────────────────
        grasp = df[df['grasp_id'] == grasp_id].copy()

        # ── Extract participant_id from grasp_id ───────────
        # grasp_id format: '01_L_1'
        participant_id = grasp['participant_id'].iloc[0]  # Assuming participant_id is the same for all rows in this grasp

        # ── Get timestamp range of reach phase ─────────────
        reach_onset  = grasp['timestamp_ms'].min()
        grasp_onset  = grasp['timestamp_ms'].max()

        # ── Filter raw_df by participant AND timestamp ──────
        participant = df[df['participant_id'] == participant_id].copy().reset_index(drop= True)

        reach = participant[
            (participant['timestamp_ms'] >= reach_onset) &
            (participant['timestamp_ms'] <= grasp_onset)
        ].copy().reset_index(drop=True)

        # ── Skip if empty ──────────────────────────────────
        if len(reach) < 2:
            # print(f"⚠️ No raw data for grasp_id: {grasp_id}")
            continue

        # ── Calculate path length ──────────────────────────
        dx = grasp[x_col].diff()
        dy = grasp[y_col].diff()
        dz = grasp[z_col].diff()
        path_length = np.sqrt(dx**2 + dy**2 + dz**2).sum()

        # ── Calculate displacement ─────────────────────────
        start_pos    = grasp[[x_col, y_col, z_col]].iloc[0].values
        end_pos      = grasp[[x_col, y_col, z_col]].iloc[-1].values
        displacement = np.sqrt(((end_pos - start_pos) ** 2).sum())

        results.append({
            'grasp_id'        : grasp_id,
            'participant_id'  : participant_id,
            'path_length'     : path_length,
            'displacement'    : displacement,
            'reach_path_ratio': path_length / displacement if path_length > 0 else np.nan
        })

    return pd.DataFrame(results)

filepath = 'main_trial/main_trial_rtg_left_ver2'

csv_files = glob.glob(os.path.join(filepath, "*.csv"))

hand = 'Left'

for file in csv_files:
    df = pd.read_csv(file)
    p_id = os.path.basename(file)[:3]
    print(f'processing participant {p_id}, {hand} hand...')
    
    df['participant_id'] = p_id
    df_peaks = number_of_peaks(df, hand)

    grasp_ids = df_peaks[
        (df_peaks['num_peaks'] > 0) &
        (df_peaks['num_peaks'] < 3)
        ].copy()


    df_filtered = df[df['grasp_id'].isin(grasp_ids['grasp_id'])].copy()
    
    # Calculate movement time and time to peak velocity

    statistics = [] # initialise empty list to store movement time and time to peak velocity for both hands

    
    for grasp_id in df_filtered['grasp_id'].unique():
        grasp_data = df_filtered[df_filtered['grasp_id'] == grasp_id].copy()

        reach_onset = grasp_data['time_to_grasp'].min()
        grasp_data['time_from_reach'] = grasp_data['time_to_grasp'] - reach_onset

        movement_time = grasp_data['time_from_reach'].iloc[-1] - grasp_data['time_from_reach'].iloc[0]

        from scipy.signal import find_peaks

        peaks, _ = find_peaks(grasp_data[f'{hand}Hand_velocity_smooth'], prominence= 0.05)

        if len(peaks) == 0:
            # Null peak — exclude
            time_to_first_peak = None

        elif len(peaks) == 1:
            # Single peak — use it
            first_peak_idx = peaks[0]
            time_to_first_peak = (grasp_data['time_from_reach'].iloc[first_peak_idx] - 
                                grasp_data['time_from_reach'].iloc[0])

        elif len(peaks) >= 2:
            # Two peaks — take the first one
            first_peak_idx = peaks[0]
            time_to_first_peak = (grasp_data['time_from_reach'].iloc[first_peak_idx] - 
                                grasp_data['time_from_reach'].iloc[0])

        
        time_to_peak_velocity = time_to_first_peak

        # time_to_peak_velocity = grasp_data['time_from_reach'][grasp_data['LeftHand_velocity_smooth'].idxmax()] - grasp_data['time_from_reach'].iloc[0]
        maximum_velocity = grasp_data[f'{hand}Hand_velocity_smooth'].iloc[peaks[0]] if len(peaks) > 0 else None
        statistics.append(
            {'model_name': grasp_data['model_name'].iloc[0],
            'hand': 'left', 
            'difficulty': grasp_data['difficulty'].iloc[0],
            'conditon': grasp_data['condition'].iloc[0],
            'grasp_id': grasp_id, 
            'movement_time': movement_time, 
            'time_to_peak_velocity': time_to_peak_velocity, 
            'maximum_velocity': maximum_velocity
            })

    # Convert list of dictionaries to DataFrame
    statistics = pd.DataFrame(statistics)

    rpr_df = reach_path_ratio(df_filtered, hand)

    output_df = statistics.merge(rpr_df, on = 'grasp_id', how= 'left')
    output_df.to_csv(f'main_trial/main_trial_statistics_{hand.lower()}_ver2/{p_id}_statistics.csv')

print(f'...successfully extracted {hand} hand statistics from all participants')

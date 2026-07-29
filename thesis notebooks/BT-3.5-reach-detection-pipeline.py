import pandas as pd
import numpy as np
import glob
import os
import datetime 

# use to loop through all main trial files
# extract grasp onset and offset positions and times
def identify_grasp_onset_offset(df, hand):

    results = []
    df = df[df[f'{hand}_chunk_id'].notna()].copy()

    # loop through each model and grasp chunk
    for model in df['model_name'].unique():
        model_df = df[df['model_name'] == model].copy()
        for chunk in model_df[f'{hand}_chunk_id'].unique(): 
            chunk_df = model_df[model_df[f'{hand}_chunk_id'] == chunk].copy()

            if chunk_df.empty:
                print(f'No data for {model} - {hand} - {chunk}')
                continue

            # identify grasp onset and offset time
            onset_time = chunk_df['trial_time'].iloc[0]
            offset_time = chunk_df['trial_time'].iloc[-1]

            # identify grasp onset and offset position
            onset_pos_x = chunk_df[f'{hand}Hand_pos_x'].iloc[0]
            onset_pos_y = chunk_df[f'{hand}Hand_pos_y'].iloc[0]
            onset_pos_z = chunk_df[f'{hand}Hand_pos_z'].iloc[0]

            offset_pos_x = chunk_df[f'{hand}Hand_pos_x'].iloc[-1]
            offset_pos_y = chunk_df[f'{hand}Hand_pos_y'].iloc[-1]
            offset_pos_z = chunk_df[f'{hand}Hand_pos_z'].iloc[-1]
            
            # save results
            result = {
                'model_name': model,
                'hand': hand,
                'chunk_id': chunk,
                'onset_time': onset_time,
                'offset_time': offset_time,
                'onset_pos_x': onset_pos_x,
                'onset_pos_y': onset_pos_y,
                'onset_pos_z': onset_pos_z,
                'offset_pos_x': offset_pos_x,
                'offset_pos_y': offset_pos_y,
                'offset_pos_z': offset_pos_z,
                'condition': chunk_df['condition'].iloc[0],
                'brick_type': next((v for v in chunk_df[f'{hand}Hand_grabbed_name'] if v), False)
            }

            results.append(result)

    return pd.DataFrame(results)

# give pre-grasp windows the same chunk_id as the subsequent grasp chunk
def label_reach_window(df, hand, grasp_df):

    results = []
    
    for model in df['model_name'].unique():
        model_df = df[df['model_name'] == model].copy().reset_index(drop=True)
        chunks = grasp_df[grasp_df['model_name'] == model].copy().sort_values('onset_time')

        for i, (idx, chunk) in enumerate(chunks.iterrows()):
            onset_idx = model_df.index[model_df['trial_time'] == chunk['onset_time']][0] # retrieve index of grasp onset

            if i == 0:
                start_idx = model_df.index[0] # if it's the first grasp, start from the beginning of the data frame

            else:
                # retrieve index of previous grasp offset and start from the next timestamp until the current grasp onset
                prev_offset_idx = model_df.index[model_df['trial_time'] <= chunks.iloc[i-1]['offset_time']][-1]
                start_idx = prev_offset_idx + 1

            # label all timestamps from the start index to the index before the current grasp onset with the current chunk_id
            onset_pos = model_df.index.get_loc(onset_idx)
            end_idx = model_df.index[onset_pos - 1]
            model_df.loc[start_idx : end_idx, f'{hand}_chunk_id'] = chunk['chunk_id']

        results.append(model_df)

    return pd.concat(results, ignore_index=True)

# categorise grasps based on their onset and offset positions relative to tables
def categorise_grasps(df, resource_pos, workplace_pos, hand):
    df['grasp_type'] = 'unknown'
    transport_chunk_ids = []

    for id in df['chunk_id'].unique():
        grasp_event = df[df['chunk_id'] == id].copy()

        # retrieve onset and offset positions
        onset_x = grasp_event['onset_pos_x'].iloc[0]
        onset_z = grasp_event['onset_pos_z'].iloc[0]
        offset_x = grasp_event['offset_pos_x'].iloc[0]
        offset_z = grasp_event['offset_pos_z'].iloc[0]
        
        # determine where tables are in relation to the onset and offset positions
        onset_on_resource = (
            resource_pos['x'][0] <= onset_x <= resource_pos['x'][1] and
            resource_pos['z'][0] <= onset_z <= resource_pos['z'][1]
        )

        offset_on_resource = (
            resource_pos['x'][0] <= offset_x <= resource_pos['x'][1] and
            resource_pos['z'][0] <= offset_z <= resource_pos['z'][1]
        )

        onset_on_work = (
            workplace_pos['x'][0] <= onset_x <= workplace_pos['x'][1] and
            workplace_pos['z'][0] <= onset_z <= workplace_pos['z'][1]
        )

        offset_on_work = (
            workplace_pos['x'][0] <= offset_x <= workplace_pos['x'][1] and
            workplace_pos['z'][0] <= offset_z <= workplace_pos['z'][1]
        )

        # categorise grasps 
        if onset_on_resource and offset_on_work:
            df.loc[df['chunk_id'] == id, 'grasp_type'] = 'transport'
            transport_chunk_ids.append(id)

        elif onset_on_resource and offset_on_resource:
            df.loc[df['chunk_id'] == id, 'grasp_type'] = 'correction'

        elif onset_on_work and offset_on_work:
            df.loc[df['chunk_id'] == id, 'grasp_type'] = 'building'
        
        elif onset_on_work and offset_on_resource:
            df.loc[df['chunk_id'] == id, 'grasp_type'] = 'returning'
    
    # print(f'Transport grasp IDs: {transport_chunk_ids}')
    # print(f'Grasp type counts:\n{df.drop_duplicates("chunk_id")["grasp_type"].value_counts()}')

    return df, transport_chunk_ids
    
# workspace and resource table positions based on experimental setup
work_pos = {
    'x': (0.5, 2.0),      
    'z': (-1, 1.0)     
}
resource_pos = {
    'x': (-2, 0.5),  
    'z': (-3, -1)
}

# interpolate positions for all models and grasps, removing velocity spikes
def interpolate_positions(df, hand, trackers, max_velocity=3.0):
    import numpy as np
    import pandas as pd

    interpolated_chunks = []

    for level in df['difficulty'].unique():          
        level_df = df[df['difficulty'] == level].copy()

        for chunk_id in level_df['chunk_id'].unique():     
            chunk = level_df[level_df['chunk_id'] == chunk_id].copy()
            chunk = chunk.sort_values('trial_time').reset_index(drop=True)

            # indicate start and end time of each chunk
            start_time  = chunk['trial_time'].iloc[0]
            end_time    = chunk['trial_time'].iloc[-1]
            new_timestamp = np.arange(start_time, end_time, 11.11) # indicate new timestamps at 90Hz


            grasp_onset_time = chunk['onset_time'].iloc[0]
            time_relative_to_grasp = (new_timestamp - grasp_onset_time) / 1000

            t = chunk['trial_time'].values

            interp_dict = {
                'model_name':    chunk['model_name'].iloc[0],
                'difficulty':    chunk['difficulty'].iloc[0],
                'condition': chunk['condition'].iloc[0],      
                'grasp_id': chunk_id,
                'timestamp_ms':  new_timestamp,
                'time_to_grasp': time_relative_to_grasp,
                f'{hand}Hand_grabbed_name' : next((v for v in chunk[f'{hand}Hand_grabbed_name'] if isinstance(v, str) and v.strip() != ''), None)
            }

            for tracker in trackers:
                x_col = f'{tracker}_pos_x'
                y_col = f'{tracker}_pos_y'
                z_col = f'{tracker}_pos_z'

                if x_col not in chunk.columns:
                    # print(f"Warning: {x_col} not found for model '{chunk['model_name'].iloc[0]}', grasp {chunk_id}")
                    continue

                x = chunk[x_col].values.astype(float)
                y = chunk[y_col].values.astype(float)
                z = chunk[z_col].values.astype(float)

                # Replace zero values with NaN to avoid unwanted velocity spikes
                zero_frames = np.where((x == 0) & (y == 0) & (z == 0))[0]
                x[zero_frames] = np.nan
                y[zero_frames] = np.nan
                z[zero_frames] = np.nan

                valid_mask = ~np.isnan(x)
                valid_idx  = np.where(valid_mask)[0]
                bad_idx    = np.array([], dtype=int)   # ← initialised here to fix scoping bug

                if valid_mask.sum() > 1:
                    dx = np.diff(x[valid_mask])
                    dy = np.diff(y[valid_mask])
                    dz = np.diff(z[valid_mask])
                    dt = np.diff(t[valid_mask]) / 1000

                    tangential_velocity = np.sqrt(dx**2 + dy**2 + dz**2) / dt
                    bad_frames = np.where(tangential_velocity > max_velocity)[0] + 1
                    bad_idx    = valid_idx[bad_frames]

                    x[bad_idx] = np.nan
                    y[bad_idx] = np.nan
                    z[bad_idx] = np.nan

                # if len(zero_frames) > 0 or len(bad_idx) > 0:
                    # print(f"[{level}] grasp {chunk_id} | {tracker}: "
                        #   f"{len(zero_frames)} zero frames, {len(bad_idx)} velocity outliers removed")
                    # continue

                # Interpolate valid (non-NaN) values onto new timestamps
                valid = ~np.isnan(x)
                if valid.sum() < 2:
                    # print(f"WARNING: Not enough valid points to interpolate {tracker} "
                        #   f"in grasp {chunk_id} [{chunk['model_name'].iloc[0]}] — skipping.")
                    continue

                interp_dict[f'{tracker}_interp_pos_x'] = np.interp(new_timestamp, t[valid], x[valid])
                interp_dict[f'{tracker}_interp_pos_y'] = np.interp(new_timestamp, t[valid], y[valid])
                interp_dict[f'{tracker}_interp_pos_z'] = np.interp(new_timestamp, t[valid], z[valid])

            interpolated_chunks.append(pd.DataFrame(interp_dict))

    if len(interpolated_chunks) == 0:
        # print("No chunks were interpolated!")
        return pd.DataFrame()

    results = pd.concat(interpolated_chunks, ignore_index=True)
    results['new_time_dt'] = results.groupby(['model_name', 'grasp_id'])['timestamp_ms'].diff()  # ← updated groupby

    # quality check:
    # print(f'Models processed: {results["model_name"].nunique()}')
    # print(f'Grasps processed: {results["grasp_id"].nunique()}')

    return results

# calculate tangential velocity of each model from interpolated positions
def calculate_tangential_velocity(df, hand, trackers):
    from scipy.signal import savgol_filter
    
    if len(df) == 0:
        # print("⚠ Empty dataframe - cannot calculate velocity")
        return pd.DataFrame()
    
    velocity_chunks = []
    
    for level in df['difficulty'].unique():
        level_df = df[df['difficulty'] == level].copy()
        
        for grasp_id in level_df['grasp_id'].unique():
            chunk = level_df[level_df['grasp_id'] == grasp_id].copy()
            chunk = chunk.sort_values('time_to_grasp').reset_index(drop=True)
        
            # Calculate time differences
            dt = chunk['time_to_grasp'].diff()

            for tracker in trackers:
                # Calculate position differences
                dx = chunk[f'{tracker}_interp_pos_x'].diff()
                dy = chunk[f'{tracker}_interp_pos_y'].diff()
                dz = chunk[f'{tracker}_interp_pos_z'].diff()
            
                # Calculate tangential displacement and velocity
                displacement = np.sqrt(dx**2 + dy**2 + dz**2)
                velocity = displacement / dt
            
                # Smooth velocity
                if len(velocity) >= 21:
                    velocity_smooth = savgol_filter(velocity.fillna(0), window_length=21, polyorder=3)
                elif len(velocity) >= 11:
                    velocity_smooth = savgol_filter(velocity.fillna(0), window_length=11, polyorder=3)
                elif len(velocity) >= 5:
                    velocity_smooth = savgol_filter(velocity.fillna(0), window_length=5, polyorder=2)
                else:
                    velocity_smooth = velocity.fillna(0).values
        
                chunk[f'{tracker}_velocity_raw'] = velocity
                chunk[f'{tracker}_velocity_smooth'] = np.clip(velocity_smooth, 0, None)
                chunk[f'{hand}Hand_grabbed_name'] = chunk[f'{hand}Hand_grabbed_name'].iloc[0]  # Add brick_type column to the chunk
        
            velocity_chunks.append(chunk)

    results = pd.concat(velocity_chunks, ignore_index=True)

    # quality check:
    # print(f'Models processed: {results["model_name"].nunique()}')
    # print(f'Grasps processed: {results["grasp_id"].nunique()}')
    
    return results

def find_steepest_valley(interp_df, hand, max_reach_duration=3.0):
    
    import numpy as np
    from scipy.signal import argrelmin

    trimmed_chunks = []

    for model in interp_df['model_name'].unique():
        model_df = interp_df[interp_df['model_name'] == model].copy()

        for grasp in model_df['grasp_id'].unique():
            chunk = model_df[model_df['grasp_id'] == grasp].copy()
            reach = chunk[chunk['time_to_grasp'] < 0].copy().reset_index(drop=True)

            grasp_onset_time = reach['timestamp_ms'].max()
            reach['time_to_grasp'] = (reach['timestamp_ms'] - grasp_onset_time) / 1000
            reach = reach[reach['time_to_grasp'] >= -max_reach_duration].copy().reset_index(drop=True)

            hand_pos = np.sqrt(
                reach[f'{hand}Hand_interp_pos_x']**2 +
                reach[f'{hand}Hand_interp_pos_y']**2 +
                reach[f'{hand}Hand_interp_pos_z']**2
            )

            waist_pos = np.sqrt(
                reach['Waist_interp_pos_x']**2 +
                reach['Waist_interp_pos_y']**2 +
                reach['Waist_interp_pos_z']**2
            )

            max_waist_pos = waist_pos.max()
            exceeds = np.where((hand_pos >= max_waist_pos - 0.03) & (hand_pos <= max_waist_pos + 0.03))[0]

            hand_min_idx = int(np.argmin(hand_pos))
            exceeds = exceeds[exceeds > hand_min_idx]

            if len(exceeds) == 0:
                # print(f'Grasp {grasp}: hand never exceeds waist, skipped.')
                continue

            divergence_idx = exceeds[-1]
            divergence_time = reach['time_to_grasp'].iloc[divergence_idx]

            # save timestamps BEFORE trimming reach
            band_start_time = reach['time_to_grasp'].iloc[exceeds[0]]
            band_end_time = reach['time_to_grasp'].iloc[exceeds[-1]]

            # trim around divergence
            reach_start = divergence_time - 2.0
            reach = reach[reach['time_to_grasp'] >= reach_start].copy().reset_index(drop=True)

            # use saved timestamps to define search window in trimmed reach
            window_start_idx = reach['time_to_grasp'].searchsorted(band_start_time - 0.5)
            window_end_idx = reach['time_to_grasp'].searchsorted(band_end_time + 0.5)
            window_start = max(0, window_start_idx)
            window_end = min(len(reach), window_end_idx)

            search_region = reach.iloc[window_start:window_end].copy().reset_index(drop=True)

            if len(search_region) < 3:
                # print(f'Grasp {grasp}: search region too small, skipped.')
                continue

            velocity = search_region[f'{hand}Hand_velocity_smooth'].values
            grad = np.gradient(velocity)
            steepest_up = int(np.argmax(grad))
            pre_acceleration = velocity[:steepest_up]

            if len(pre_acceleration) == 0:
                # print(f'Grasp {grasp}: no pre-acceleration region, using fallback.')
                onset_idx_in_search = int(np.argmin(velocity))
            else:
                local_min = argrelmin(pre_acceleration, order=5)[0]
                if len(local_min) == 0:
                    onset_idx_in_search = int(np.argmin(pre_acceleration))
                else:
                    onset_idx_in_search = int(local_min[-1])

            reach_onset_time = search_region['time_to_grasp'].iloc[onset_idx_in_search]

            # print(f'Grasp {grasp}: divergence at {divergence_time:.3f}s, reach onset at {reach_onset_time:.3f}s')

            trimmed = reach[reach['time_to_grasp'] >= reach_onset_time].copy()
            trimmed[f'{hand}Hand_grabbed_name'] = reach[f'{hand}Hand_grabbed_name'].iloc[0]

            if trimmed[f'{hand}Hand_velocity_smooth'].max() > 2.5:
                # print(f'Grasp {grasp} includes large spike, skipped.')
                continue

            trimmed_chunks.append(trimmed)

    if len(trimmed_chunks) == 0:
        # print("⚠ No chunks after trimming")
        return pd.DataFrame()

    return pd.concat(trimmed_chunks, ignore_index=True)

# load data
folder_path = 'main_trial/preproc_output_main_trial'
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

for file in csv_files:
    df = pd.read_csv(file)
    p_id = os.path.basename(file)[:3]

    print(f'preprocessing participant {p_id}')

    df['UTC_timestamp'] = pd.to_datetime(df['raw_timestamp'], unit='ms')
    trial_start_time = df['UTC_timestamp'].min()
    df['trial_time'] = (df['UTC_timestamp'] - trial_start_time).dt.total_seconds() * 1000

    # reformat grasp IDs to include participant ID and hand
    # df['Left_chunk_id'] = df['Left_chunk_id'].apply(lambda x: f'{p_id}_L_{int(x)}' if pd.notna(x) else np.nan)
    # df['Right_chunk_id'] = df['Right_chunk_id'].apply(lambda x: f'{p_id}_R_{int(x)}' if pd.notna(x) else np.nan)
    df['familiarity'] = df['model_name'].apply(lambda x: 'familiar' if x.endswith('F') else 'abstract')
    df['difficulty'] = df['model_name'].apply(lambda x: 'easy' if x.startswith('C1') else 'medium' if x.startswith('C2') else 'hard')
    # run pipeline for each hand
    # identify grasp onset and offset 
    left_grasps = identify_grasp_onset_offset(df, 'Left')
    right_grasps = identify_grasp_onset_offset(df, 'Right')

    # label pre-grasp windows
    left_df = label_reach_window(df, 'Left', left_grasps)
    right_df = label_reach_window(df, 'Right', right_grasps)

    # categorise grasps and retrieve transport grasp IDs
    left_categorised, left_transport_ids = categorise_grasps(left_grasps, resource_pos, work_pos, 'Left')
    right_categorised, right_transport_ids = categorise_grasps(right_grasps, resource_pos, work_pos, 'Right')

    # filter transport grasps that are not immediately preceded by a correction grasp
    all_left = sorted(left_categorised['chunk_id'].unique(), key=lambda x: int(x.rsplit('_', 1)[1]))
    grasp_types = left_categorised.drop_duplicates('chunk_id').set_index('chunk_id')['grasp_type']

    left_clean_transport_ids = []
    for i, gid in enumerate(all_left):
        if grasp_types.get(gid) != 'transport':
            continue
        preceding = all_left[i - 1] if i > 0 else None
        if grasp_types.get(preceding) != 'correction':
            left_clean_transport_ids.append(gid)

    left_transport = left_categorised[left_categorised['chunk_id'].isin(left_clean_transport_ids)]

    all_right = sorted(right_categorised['chunk_id'].unique(), key=lambda x: int(x.rsplit('_', 1)[1]))
    grasp_types_right = right_categorised.drop_duplicates('chunk_id').set_index('chunk_id')['grasp_type']

    right_clean_transport_ids = []
    for i, gid in enumerate(all_right):
        if grasp_types_right.get(gid) != 'transport':
            continue
        preceding = all_right[i - 1] if i > 0 else None
        if grasp_types_right.get(preceding) != 'correction':
            right_clean_transport_ids.append(gid)

    right_transport = right_categorised[right_categorised['chunk_id'].isin(right_clean_transport_ids)]

    # filter transport grasps in main df using list of transport grasp IDs
    left_filtered = left_df[left_df['Left_chunk_id'].isin(left_transport['chunk_id'])].copy()
    left_filtered = left_filtered.merge(left_transport[['chunk_id', 'grasp_type', 'onset_time', 'offset_time']], 
                                        left_on='Left_chunk_id', right_on='chunk_id', how='left').drop(columns=['Left_chunk_id'])

    right_filtered = right_df[right_df['Right_chunk_id'].isin(right_transport['chunk_id'])].copy()
    right_filtered = right_filtered.merge(right_transport[['chunk_id', 'grasp_type', 'onset_time', 'offset_time']], 
                                        left_on='Right_chunk_id', right_on='chunk_id', how='left').drop(columns=['Right_chunk_id'])

    # inteprolate positions
    left_interp = interpolate_positions(left_filtered, hand= 'Left', trackers=['Waist', 'LeftHand'])
    right_interp = interpolate_positions(right_filtered, hand= 'Right', trackers=['Waist', 'RightHand'])

    # calculate tangential velocity
    left_velocity = calculate_tangential_velocity(left_interp, hand= 'Left', trackers=['Waist', 'LeftHand'])
    right_velocity = calculate_tangential_velocity(right_interp, hand= 'Right', trackers=['Waist', 'RightHand'])

    # find reach onset and trim from detected reach to grasp
    left_trimmed = find_steepest_valley(left_velocity, hand='Left')
    right_trimmed = find_steepest_valley(right_velocity, hand='Right')

    # print('Left grasp IDs before trimming:', left_velocity['grasp_id'].nunique())
    # print('Left grasp IDs after trimming:', left_trimmed['grasp_id'].nunique())

    # print('\nRight grasp IDs before trimming:', right_velocity['grasp_id'].nunique())
    # print('Right grasp IDs after trimming:', right_trimmed['grasp_id'].nunique())

    # print('\nLeft dropped percentage:', 100 * ((left_velocity['grasp_id'].nunique() - left_trimmed['grasp_id'].nunique()) / left_velocity['grasp_id'].nunique()))
    # print('Right dropped percentage:', 100 * ((right_velocity['grasp_id'].nunique() - right_trimmed['grasp_id'].nunique()) / right_velocity['grasp_id'].nunique()))

    left_trimmed['familiarity'] = left_trimmed['model_name'].apply(lambda x: 'familiar' if x.endswith('F') else 'abstract')
    right_trimmed['familiarity'] = right_trimmed['model_name'].apply(lambda x: 'familiar' if x.endswith('F') else 'abstract')

    left_trimmed.to_csv(f'main_trial/main_trial_rtg_left_ver2/{p_id}_left_rtg.csv', index=False)
    right_trimmed.to_csv(f'main_trial/main_trial_rtg_right_ver2/{p_id}_right_rtg.csv', index=False)
    print(f'participant {p_id} saved')

print('successfully detected reach for all participants')
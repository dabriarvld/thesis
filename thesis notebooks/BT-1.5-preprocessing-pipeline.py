import pandas as pd
import numpy as np
import glob
import os

# loop through all main trial files
def clean_body_data(df):
    mask = (
            (df['model_name'].notna()) &
            (~df['model_name'].str.contains('TM', na=False))
    )
        
    df = df[mask].copy()
    mask_r = (df.get('RightHand_grabbed_name', pd.Series(dtype=object)) == 'NextItemButton') & \
             (df.get('RightHand_grip_pressed', pd.Series(dtype=bool)) == True)
    mask_l = (df.get('LeftHand_grabbed_name', pd.Series(dtype=object)) == 'NextItemButton') & \
             (df.get('LeftHand_grip_pressed', pd.Series(dtype=bool)) == True)
    mask &= mask_r | mask_l
    indices = set()
    for idx in df[mask].index:
        current_model = df.loc[idx, 'model_name']
        indices.add(idx)
        for follow_idx in range(idx + 1, len(df)):
            if follow_idx not in df.index:
                continue
            if df.loc[follow_idx, 'model_name'] == current_model:
                indices.add(follow_idx)
            else:
                break
    return df.drop(index=indices, errors='ignore')

def grasp_chunking(df):

    hands = ['Left', 'Right']

    for hand in hands:
        grip_col = f'{hand}Hand_grip_pressed'
        grasp_col = f'{hand}_chunk_id'

        df[grasp_col] = (
            df[grip_col] & ~df[grip_col].shift(1, fill_value=False)
        ).cumsum().where(df[grip_col])

    return df

def interpolate_brick_labels(df):
    left_grabs = df.groupby('Left_chunk_id')['LeftHand_grabbed_name'].agg(
        lambda x: x[x.str.contains('brick_', na= False)].mode()[0]
        if x.str.contains('brick_', na= False).any()
        else None
    )

    right_grabs = df.groupby('Right_chunk_id')['RightHand_grabbed_name'].agg(
        lambda x: x[x.str.contains('brick_', na= False)].mode()[0]
        if x.str.contains('brick_', na= False).any()
        else None
    )

    df['LeftHand_grabbed_name'] = df['Left_chunk_id'].map(left_grabs).fillna(df['LeftHand_grabbed_name'])
    df['RightHand_grabbed_name'] = df['Right_chunk_id'].map(right_grabs).fillna(df['RightHand_grabbed_name'])

    return df

def categorise_grabs(folder_path):
    all_summaries = []
    pattern = os.path.join(folder_path, "*.csv")

    for filepath in glob.glob(pattern):
        df= pd.read_csv(filepath)

        for hand in ['Left', 'Right']:
            df['is_conventional'] = df[f'{hand}Hand_grabbed_name'].str.startswith('brick_')

            summary = df.groupby('participant_id')['is_conventional'].agg(
                no_conventional= 'sum',
                no_unconventional= lambda x: (~x).sum()
            ).reset_index()

            unconventional_df = df[~df['is_conventional']].copy()
            pivot =  (
                unconventional_df
                .groupby(['participant_id', f'{hand}Hand_grabbed_name'])
                .size()
                .unstack(fill_value=0)
                .reset_index()
            )

            merged = summary.merge(pivot, on= 'participant_id', how='left')
            all_summaries.append(merged)

        final_df = pd.concat(all_summaries, ignore_index=True)
        label_cols = [
            c for c in final_df.columns
            if c not in ["participant_id", "no_conventional", "no_unconventional"]
        ]
        final_df[label_cols] = final_df[label_cols].fillna(0).astype(int)

        return final_df



folder_path = '/Users/drivaldi/Documents/thesis-repo/thesis/main_trial/clean_main_trial'
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

# Use glob to find all files matching pattern
for file in csv_files:
    # Process in chunks if file is large
    df = pd.read_csv(file)
    participant_id = os.path.basename(file)[:3]

    print(f"Processing participant: {participant_id}")

    df = df[~df['segment_label'].str.endswith('T0')].copy()
    df['participant_id'] = participant_id
    df['condition'] = df['condition_number'].apply(lambda x: 'constant' if x == 1 else '0.7s_delay' if x == 2 else '2.0s_delay')
    
    df_filtered = clean_body_data(df)
    df_chunked = grasp_chunking(df_filtered)
    df_interpolated = interpolate_brick_labels(df_chunked)
    
    df_interpolated['Left_chunk_id'] = df_interpolated['Left_chunk_id'].apply(lambda x: f'{participant_id}_L_{int(x)}' if pd.notna(x) else np.nan)
    df_interpolated['Right_chunk_id'] = df_interpolated['Right_chunk_id'].apply(lambda x: f'{participant_id}_R_{int(x)}' if pd.notna(x) else np.nan)

    df_interpolated.to_csv(f'main_trial/preproc_output_main_trial/{participant_id}_cleaned.csv')

print('All participants processed.')
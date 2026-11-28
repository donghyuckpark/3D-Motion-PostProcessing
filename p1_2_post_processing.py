
import os
import sys
import numpy as np
import pandas as pd
from glob import glob

# ==========================================
# 1. PROJECT PATH
# ==========================================

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(
    ROOT, "data", "raw_keypoints"
)

OUT_DIR = os.path.join(
    ROOT, "data", "processed"
)

os.makedirs(OUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD RAW KEYPOINTS
# ==========================================

def load_raw_keypoints(npz_path):

    """Load BlazePose raw data (T,33,3)."""

    data = np.load(
        npz_path,
        allow_pickle=True
    )["data"]

    df = pd.DataFrame(
        data,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    pts_seq = []
    visibility_seq = []

    for f, group in df.groupby("frame"):

        group = group.sort_values("landmark")

        pts = group[["x", "y", "z"]].values
        visibility = group["visibility"].values

        if len(pts) != 33:
            raise ValueError(
                f"Frame {f}: Expected 33 landmarks, "
                f"but got {len(pts)}"
            )

        pts_seq.append(pts)
        visibility_seq.append(visibility)

    return (
        np.array(pts_seq, dtype=np.float32),
        np.array(visibility_seq, dtype=np.float32)
    )


# ==========================================
# 3. HEIGHT CORRECTION
# ==========================================

def create_height_corrected_target(raw_seq):

    """
    raw_seq: (T,33,3)

    Return height corrected target (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # Ground level based on foot coordinates
    foot_y = np.minimum(
        seq[:, LEFT_FOOT, 1],
        seq[:, RIGHT_FOOT, 1]
    )

    frame_ground = foot_y[:, None]

    # Height correction
    seq[:, :, 1] -= frame_ground

    # Clamp negative values
    seq[:, :, 1] = np.maximum(
        seq[:, :, 1],
        0
    )

    return seq


# ==========================================
# 4. EXPORT UNITY CSV
# ==========================================

def export_unity_csv(
    motion,
    visibility,
    output_path
):

    """
    motion: (T,33,3)
    visibility: (T,33)
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):

        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                float(visibility[t, landmark])
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print("\nUnity CSV saved:")
    print(output_path)
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


# ==========================================
# 5. VISUALIZATION
# ==========================================

def visualize_sequence(file_path):

    print("\n================================")
    print("Starting Pose Visualization")
    print("================================")

    if not os.path.exists(file_path):

        print("Visualization file not found!")
        return

    motion = np.load(file_path)

    print(f"File: {file_path}")
    print(f"Shape: {motion.shape}")

    vis = PoseViser(fps=30)

    vis.play_sequence(motion)


# ==========================================
# 6. MAIN
# ==========================================

def main():

    paths = sorted(
        glob(
            os.path.join(
                RAW_KEYPOINTS_DIR,
                "*.npz"
            )
        )
    )

    print("================================")
    print("POST PROCESSING START")
    print("================================")

    print(f"Found {len(paths)} raw keypoint files")

    if not paths:

        print("No NPZ files found!")
        return

    last_target_path = None

    for path in paths:

        base = os.path.splitext(
            os.path.basename(path)
        )[0]

        print("\n--------------------------------")
        print(f"Processing: {base}")
        print("--------------------------------")

        # ------------------------------
        # 1. Load raw keypoints
        # ------------------------------

        raw_seq, visibility = load_raw_keypoints(
            path
        )

        print("Raw shape:", raw_seq.shape)

        raw_out_path = os.path.join(
            OUT_DIR,
            f"{base}_raw.npy"
        )

        np.save(
            raw_out_path,
            raw_seq
        )

        print(f"Saved raw: {raw_out_path}")

        # ------------------------------
        # 2. Height correction
        # ------------------------------

        target_seq = create_height_corrected_target(
            raw_seq
        )

        target_out_path = os.path.join(
            OUT_DIR,
            f"{base}_target.npy"
        )

        np.save(
            target_out_path,
            target_seq
        )

        print(f"Saved target: {target_out_path}")

        # ------------------------------
        # 3. Export Unity CSV
        # ------------------------------

        output_csv = os.path.join(
            OUT_DIR,
            f"{base}_target.csv"
        )

        export_unity_csv(
            target_seq,
            visibility,
            output_csv
        )

        last_target_path = target_out_path

    print("\n================================")
    print("ALL PROCESSING COMPLETED")
    print("================================")

    # ------------------------------
    # 4. Visualization
    # ------------------------------

    if last_target_path:

        visualize_sequence(
            last_target_path
        )


# ==========================================
# 7. RUN
# ==========================================

if __name__ == "__main__":

    main()

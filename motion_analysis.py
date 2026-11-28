
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# MediaPipe Pose landmark indices
LEFT_FOOT, RIGHT_FOOT = 31, 32
LEFT_HIP, RIGHT_HIP = 23, 24

CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31),
    (28, 30), (30, 32),
]


def load_data(path):
    data = np.load(path, allow_pickle=False)

    if data.ndim != 3 or data.shape[1:] != (33, 3):
        raise ValueError(
            'Expected motion data with shape (frames, 33, 3)'
        )

    if len(data) < 3 or not np.isfinite(data).all():
        raise ValueError(
            'Motion data is empty or contains invalid coordinates'
        )

    return data


def correct_height(data):
    result = data.copy()

    if not np.issubdtype(result.dtype, np.floating):
        result = result.astype(float)

    # Use the lower foot as the height reference for each frame
    floor_y = np.minimum(
        result[:, LEFT_FOOT, 1],
        result[:, RIGHT_FOOT, 1]
    )

    result[:, :, 1] -= floor_y[:, None]
    before_clamp = result[:, :, 1].copy()
    result[:, :, 1] = np.maximum(result[:, :, 1], 0)

    return result, before_clamp


def smooth_motion(data, window=5):
    if window < 3 or window % 2 == 0 or window > len(data):
        raise ValueError(
            'Smoothing window must be an odd number >= 3'
        )

    pad = window // 2

    padded = np.pad(
        data,
        ((pad, pad), (0, 0), (0, 0)),
        mode='edge'
    )

    smoothed = np.zeros(data.shape, dtype=np.float64)

    for i in range(window):
        smoothed += padded[i:i + len(data)]

    return (smoothed / window).astype(data.dtype)


def motion_change(data):
    # Compare abrupt frame-to-frame changes
    d2 = np.diff(
        data.astype(np.float64),
        n=2,
        axis=0
    )

    return float(
        np.sqrt(np.mean(np.sum(d2 ** 2, axis=2)))
    )


def foot_height(data):
    return np.minimum(
        data[:, LEFT_FOOT, 1],
        data[:, RIGHT_FOOT, 1]
    )


def get_metrics(raw, corrected, smoothed, before_clamp):
    values = {
        'frames': len(raw),
        'landmarks': 33,

        'raw_foot_mean': float(
            foot_height(raw).mean()
        ),

        'raw_foot_std': float(
            foot_height(raw).std()
        ),

        'corrected_foot_mean': float(
            foot_height(corrected).mean()
        ),

        'clamped_coordinates': int(
            np.count_nonzero(before_clamp < 0)
        ),

        'raw_motion_change': motion_change(raw),

        'corrected_motion_change': motion_change(corrected),

        'smoothed_motion_change':
            motion_change(smoothed)
            if smoothed is not None else None,

        'x_unchanged': bool(
            np.array_equal(
                raw[:, :, 0],
                corrected[:, :, 0]
            )
        ),

        'z_unchanged': bool(
            np.array_equal(
                raw[:, :, 2],
                corrected[:, :, 2]
            )
        ),
    }

    if values['raw_motion_change']:
        values['height_change_percent'] = 100 * (
            values['corrected_motion_change']
            / values['raw_motion_change'] - 1
        )

    if smoothed is not None and values['corrected_motion_change']:
        values['smoothing_reduction_percent'] = 100 * (
            1 - values['smoothed_motion_change']
            / values['corrected_motion_change']
        )

    return values


def plot_foot_height(raw, corrected, smoothed, folder):
    plt.figure(figsize=(11, 4))

    plt.plot(
        foot_height(raw),
        label='Before correction'
    )

    plt.plot(
        foot_height(corrected),
        label='After correction'
    )

    if smoothed is not None:
        plt.plot(
            foot_height(smoothed),
            label='After smoothing',
            alpha=0.8
        )

    plt.axhline(
        0,
        linestyle='--',
        color='gray',
        linewidth=0.8
    )

    plt.xlabel('Frame')
    plt.ylabel('Foot Y coordinate')
    plt.title('Foot height before and after correction')

    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        folder / '01_ground_reference.png',
        dpi=180
    )

    plt.close()


def plot_skeleton(raw, corrected, frame, folder):
    fig = plt.figure(figsize=(10, 5))

    both = np.concatenate(
        [raw[frame], corrected[frame]],
        axis=0
    )

    low = both.min(axis=0)
    high = both.max(axis=0)

    low[1] = min(low[1], 0)
    high[1] = max(high[1], 0)

    for n, (data, title) in enumerate(
        [(raw, 'Before'), (corrected, 'After')],
        1
    ):
        ax = fig.add_subplot(
            1, 2, n,
            projection='3d'
        )

        p = data[frame]

        for a, b in CONNECTIONS:
            ax.plot(
                p[[a, b], 0],
                p[[a, b], 2],
                p[[a, b], 1],
                linewidth=2
            )

        ax.scatter(
            p[:, 0],
            p[:, 2],
            p[:, 1],
            s=10
        )

        ax.set(
            xlim=(low[0], high[0]),
            ylim=(low[2], high[2]),
            zlim=(low[1], high[1]),
            xlabel='X',
            ylabel='Z',
            zlabel='Y'
        )

        ax.set_title(title)
        ax.view_init(elev=14, azim=-62)

    fig.suptitle(
        f'Motion comparison - frame {frame}'
    )

    plt.tight_layout()

    plt.savefig(
        folder / '02_skeleton_comparison.png',
        dpi=180
    )

    plt.close(fig)


def plot_motion_trace(
    raw, corrected, smoothed, landmark, folder
):
    plt.figure(figsize=(11, 4))

    plt.plot(
        raw[:, landmark, 1],
        label='Before'
    )

    plt.plot(
        corrected[:, landmark, 1],
        label='After height correction'
    )

    if smoothed is not None:
        plt.plot(
            smoothed[:, landmark, 1],
            label='After smoothing'
        )

    plt.title(
        f'Y position of landmark {landmark}'
    )

    plt.xlabel('Frame')
    plt.ylabel('Y coordinate')

    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        folder / '03_motion_trace.png',
        dpi=180
    )

    plt.close()


def save_metrics(metrics, folder):
    (folder / 'metrics.json').write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False
        ),
        encoding='utf-8'
    )

    with (folder / 'metrics.csv').open(
        'w',
        newline='',
        encoding='utf-8-sig'
    ) as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        writer.writerows(metrics.items())


def main():
    parser = argparse.ArgumentParser(
        description='3D motion post-processing and comparison'
    )

    parser.add_argument(
        '--raw',
        type=Path,
        required=True
    )

    parser.add_argument(
        '--target',
        type=Path
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True
    )

    parser.add_argument(
        '--smooth-window',
        type=int,
        default=5
        
    )

    parser.add_argument(
        '--frame',
        type=int,
        default=None
    )

    parser.add_argument(
        '--landmark',
        type=int,
        default=15
    )

    args = parser.parse_args()

    raw = load_data(args.raw)

    corrected, before_clamp = correct_height(raw)

    smoothed = (
        smooth_motion(corrected, args.smooth_window)
        if args.smooth_window else None
    )

    if args.target is not None:
        target = load_data(args.target)

        if target.shape != corrected.shape:
            raise ValueError(
                'Target and corrected data have different shapes'
            )

        print(
            'Target matches:',
            np.array_equal(target, corrected)
        )

    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)

    np.save(
        folder / 'height_corrected.npy',
        corrected
    )

    if smoothed is not None:
        np.save(
            folder / 'bonus_smoothed_target.npy',
            smoothed
        )

    metrics = get_metrics(
        raw,
        corrected,
        smoothed,
        before_clamp
    )

    save_metrics(metrics, folder)

    frame = (
        len(raw) // 2
        if args.frame is None else args.frame
    )

    if not 0 <= frame < len(raw):
        raise ValueError('Frame index is out of range')

    if not 0 <= args.landmark < 33:
        raise ValueError(
            'Landmark index must be between 0 and 32'
        )

    plot_foot_height(
        raw, corrected, smoothed, folder
    )

    plot_skeleton(
        raw, corrected, frame, folder
    )

    plot_motion_trace(
        raw, corrected, smoothed,
        args.landmark, folder
    )

    for key, value in metrics.items():
        print(f'{key}: {value}')

    print('Saved to:', folder)


if __name__ == '__main__':
    main()

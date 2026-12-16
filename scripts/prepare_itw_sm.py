"""
Split the ITW-SM benchmark (https://huggingface.co/datasets/dkarageo/itw-sm) into one folder per platform.

The download keeps all real images in 0_real and all fake images in 1_fake, and metadata.csv says which
platform (Facebook, Instagram, LinkedIn or X) each image comes from. This script makes
<itw_sm_dir>/by_platform/<platform>/0_real and 1_fake, which configs/datasets/itw_sm_by_platform.yaml
then uses. The folders hold links to the original images, not copies, so they take no extra space.

    python scripts/prepare_itw_sm.py ../datasets/ITW-SM

takes about a second.
"""
import argparse
import collections
import csv
import os

LABEL_FOLDERS = {'0': '0_real', '1': '1_fake'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('itw_sm_dir', help='folder the dataset was downloaded to, containing metadata.csv')
    args = parser.parse_args()

    root = os.path.abspath(args.itw_sm_dir)
    metadata = os.path.join(root, 'metadata.csv')
    if not os.path.isfile(metadata):
        raise SystemExit(f'{metadata} not found. Is this the ITW-SM folder?')

    output = os.path.join(root, 'by_platform')
    if os.path.isdir(output) and os.listdir(output):
        raise SystemExit(f'{output} already exists and is not empty. Delete it first to make it again.')

    with open(metadata, newline='') as f:
        rows = list(csv.DictReader(f))

    # Check everything first, so a problem doesn't leave half-made folders behind
    for row in rows:
        if row['target'] not in LABEL_FOLDERS:
            raise SystemExit(f"Unknown label {row['target']!r} for {row['file_name']}")
        if not os.path.isfile(os.path.join(root, row['file_name'])):
            raise SystemExit(f"{row['file_name']} is listed in metadata.csv but missing. Is the download complete?")

    counts = collections.Counter()
    for row in rows:
        platform = row['platform'].lower()
        folder = os.path.join(output, platform, LABEL_FOLDERS[row['target']])
        os.makedirs(folder, exist_ok=True)
        link = os.path.join(folder, os.path.basename(row['file_name']))
        # Relative link, so it still works if the whole ITW-SM folder is moved
        os.symlink(os.path.relpath(os.path.join(root, row['file_name']), folder), link)
        counts[platform, row['target']] += 1

    print(f"{'platform':<12}{'real':>7}{'fake':>7}")
    for platform in sorted({p for p, _ in counts}):
        print(f"{platform:<12}{counts[platform, '0']:>7}{counts[platform, '1']:>7}")
    print(f"{'total':<12}{sum(v for (_, t), v in counts.items() if t == '0'):>7}"
          f"{sum(v for (_, t), v in counts.items() if t == '1'):>7}")
    print(f'Written to {output}')


if __name__ == '__main__':
    main()

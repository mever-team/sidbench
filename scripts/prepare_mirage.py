"""
Unpack the MIRAGE benchmark (https://huggingface.co/datasets/MIRAGE-GROUP/MIRAGE) into folders of images.

The download is a set of parquet files: tables with one row per image, holding the image's JPEG file,
its label (0 = real, 1 = fake) and the subset it belongs to (IID, OOD-R, T2I, ...). This script writes
each image to <output>/<subset>/0_real or <output>/<subset>/1_fake, which configs/datasets/mirage.yaml
then uses. The JPEG files are written exactly as stored, without decoding and saving them again, so
they are not compressed a second time.

    python scripts/prepare_mirage.py ../datasets/MIRAGE

needs the pyarrow package (pip install pyarrow) and takes a few seconds.
"""
import argparse
import collections
import glob
import os
import re

LABEL_FOLDERS = {0: '0_real', 1: '1_fake'}


def subset_folder(source):
    """Folder name for a subset, e.g. 'IP/OP' -> 'ip_op', 'OOD-R' -> 'ood_r'."""
    return re.sub(r'[^a-z0-9]+', '_', source.lower()).strip('_')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mirage_dir', help='folder the dataset was downloaded to, containing data/test-*.parquet')
    parser.add_argument('--output', default=None, help='where to write the images (default: <mirage_dir>/images)')
    args = parser.parse_args()

    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit('This script needs the pyarrow package: pip install pyarrow')

    files = sorted(glob.glob(os.path.join(args.mirage_dir, 'data', '*.parquet')))
    if not files:
        raise SystemExit(f'No parquet files found in {os.path.join(args.mirage_dir, "data")}. '
                         f'Download the dataset first (see the README).')

    output = args.output or os.path.join(args.mirage_dir, 'images')
    if os.path.isdir(output) and os.listdir(output):
        raise SystemExit(f'{output} is not empty. The dataset seems to be prepared already; '
                         f'delete that folder to prepare it again.')

    counts = collections.Counter()
    written = set()
    for file in files:
        parquet = pq.ParquetFile(file)
        # one row group at a time, so the whole dataset is never in memory at once
        for group in range(parquet.num_row_groups):
            table = parquet.read_row_group(group, columns=['image', 'label', 'source'])
            for image, label, source in zip(table.column('image').to_pylist(),
                                            table.column('label').to_pylist(),
                                            table.column('source').to_pylist()):
                if label not in LABEL_FOLDERS:
                    raise SystemExit(f'{file}: unexpected label {label!r} (expected 0 for real or 1 for fake)')

                folder = os.path.join(output, subset_folder(source), LABEL_FOLDERS[label])
                # basename keeps the file inside its folder whatever the stored path says
                name = os.path.basename(image['path'] or '') or f'{len(written)}.jpg'
                path = os.path.join(folder, name)
                if path in written:
                    raise SystemExit(f'{file}: two images would be saved as {path}')

                os.makedirs(folder, exist_ok=True)
                with open(path, 'wb') as f:
                    f.write(image['bytes'])
                written.add(path)
                counts[(subset_folder(source), LABEL_FOLDERS[label])] += 1

    print(f'Images written to {output}:')
    print(f'{"subset":<8}{"real":>8}{"fake":>8}')
    for subset in sorted({subset for subset, _ in counts}):
        print(f'{subset:<8}{counts[(subset, "0_real")]:>8}{counts[(subset, "1_fake")]:>8}')
    print(f'{"total":<8}{sum(v for (_, l), v in counts.items() if l == "0_real"):>8}'
          f'{sum(v for (_, l), v in counts.items() if l == "1_fake"):>8}')


if __name__ == '__main__':
    main()

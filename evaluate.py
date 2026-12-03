import argparse
import copy
import datetime
import os
import json
import shlex
import sys

import yaml
from numpyencoder import NumpyEncoder

from dataset.dataset import SyntheticImagesDataset
from dataset.sources import build_datasets, group_by_source, DATASET_FIELDS, DATA_OPTIONS
from dataset import patch_collate

import shutil

import torch
from tqdm import tqdm

import numpy as np

from models import get_model, set_default_ckpt, FIXED_CROP_SIZES
from utils.evaluation_utils import calculate_performance_metrics

from options import EvalOptions
from options.config import parse_with_config, user_options, print_options
from utils.util import set_random_seed, setup_device

from dataset.process import processing

SEED = 0

def write_metrics(output_folder, all_metrics):
    if os.path.exists(output_folder):
       shutil.rmtree(output_folder)
    os.makedirs(output_folder)

    with open( os.path.join(output_folder, 'ap.txt'), 'a') as f:
        headers = [['Generative', 'Average'], ['Model', 'Precision']]
        column_widths = [12, 12] 

        for header_names in headers:
            header_line = f"{header_names[0]:<{column_widths[0]}} {header_names[1]:>{column_widths[1]}}"
            f.write(header_line + '\n')
        f.write('-' * sum(column_widths) + '\n')
        for metrics in all_metrics:
            key = metrics['generative_model'] if 'generative_model' in metrics and metrics['generative_model'] is not None else 'unknown'
            ap_formatted = f"{metrics['ap']*100:6.2f}"
            f.write(f"{key:<{12}} {ap_formatted:>{12}}" + '\n')

    # Write accuracies to a file
    with open( os.path.join(output_folder, 'acc_05.txt'), 'a') as f:
        headers = [['Generative', 'TNR', 'TPR', ''], ['Model', '(Reals)', 'Fakes', 'Accuracy']]
        column_widths = [12, 12, 12, 12] 

        for header_names in headers:
            header_line = f"{header_names[0]:<{column_widths[0]}} {header_names[1]:>{column_widths[1]}} {header_names[2]:>{column_widths[2]}} {header_names[3]:>{column_widths[3]}}"
            f.write(header_line + '\n')
        f.write('-' * sum(column_widths) + '\n')
        for metrics in all_metrics:
            key = metrics['generative_model'] if 'generative_model' in metrics and metrics['generative_model'] is not None else 'unknown'
            m = metrics['threshold_05']

            # Formatting each metric with a specified precision (e.g., 2 decimal places)
            r_acc_formatted = f"{m['r_acc']*100:6.2f}"  # Multiplies by 100 to convert to percentage
            f_acc_formatted = f"{m['f_acc']*100:6.2f}"
            acc_formatted = f"{m['acc']*100:6.2f}"
            
            data_line = f"{key:<{column_widths[0]}} {r_acc_formatted:>{column_widths[1]}} {f_acc_formatted:>{column_widths[2]}} {acc_formatted:>{column_widths[3]}}"
            f.write(data_line + '\n')

    with open( os.path.join(output_folder, 'acc_oracle.txt'), 'a') as f:
        headers = [['Generative', 'TNR', 'TPR', '', 'Best'], ['Model', '(Reals)', 'Fakes', 'Accuracy', 'Threshold']]
        column_widths = [12, 12, 12, 12, 12] 

        for header_names in headers:
            header_line = f"{header_names[0]:<{column_widths[0]}} {header_names[1]:>{column_widths[1]}} {header_names[2]:>{column_widths[2]}} {header_names[3]:>{column_widths[3]}} {header_names[4]:>{column_widths[4]}}"
            f.write(header_line + '\n')
        f.write('-' * sum(column_widths) + '\n')
        for metrics in all_metrics:   
            key = metrics['generative_model'] if 'generative_model' in metrics and metrics['generative_model'] is not None else 'unknown'
            m = metrics['oracle_threshold']
            
            # Formatting each metric with a specified precision (e.g., 2 decimal places)
            r_acc_formatted = f"{m['r_acc']*100:6.2f}"  # Multiplies by 100 to convert to percentage
            f_acc_formatted = f"{m['f_acc']*100:6.2f}"
            acc_formatted = f"{m['acc']*100:6.2f}"
            best_threshold = f"{metrics['best_threshold']:6.3f}"

            data_line = f"{key:<{column_widths[0]}} {r_acc_formatted:>{column_widths[1]}} {f_acc_formatted:>{column_widths[2]}} {acc_formatted:>{column_widths[3]}} {best_threshold:>{column_widths[4]}}"
            f.write(data_line + '\n')
    
    curves = [
        {
            'roc_curve': metrics.pop('roc_curve'), 
            'precision_recall_curve': metrics.pop('precision_recall_curve'),
            'generative_model': metrics['generative_model'] if 'generative_model' in metrics and metrics['generative_model'] is not None else 'unknown',
            'source': metrics['source'] if 'source' in metrics else 'unknown',
            'family': metrics['family'] if 'family' in metrics else 'unknown'
        } 
        for metrics in all_metrics
    ]

    with open(os.path.join(output_folder, 'metrics.json'), 'w') as f:
        json.dump(all_metrics, f, indent=4, cls=NumpyEncoder)
    
    with open(os.path.join(output_folder, 'curves.json'), 'w') as f:
        json.dump(curves, f, indent=4, cls=NumpyEncoder)


def validate(model, loader, device, dataset_length, find_threshold=False):
    y_true, y_pred = [], []
    with tqdm(total=dataset_length) as pbar:
        for img, label, _ in loader:
            # if list move each part to device
            if isinstance(img, list):
                img = [
                    # i.to(device) if isinstance(i, torch.Tensor) else [j.to(device) for j in i]
                    i.to(device) if isinstance(i, torch.Tensor) else i for i in img
                ]
                predictions = model.predict(*img)
            else:
                img = img.to(device) 
                predictions = model.predict(img)    

            y_pred.extend(predictions)
            y_true.extend(label.flatten().tolist())
            
            pbar.update(len(predictions))

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    return calculate_performance_metrics(y_true, y_pred, find_threshold)


def get_results_path(opt, source):
    """
    <resultFolder>/<source>/<modelName>/<preprocessing and degradation settings>. benchmark.py also sets
    opt.trainedOn, which adds a folder before modelName so checkpoints of the same model are kept apart.
    """
    components = []

    if opt.cropSize is not None:
        components.append(f"crop_{opt.cropSize}")
    else:
        components.append("noCrop")

    if opt.loadSize is not None:
        components.append(f"resize_{opt.loadSize}")
    else:
        components.append("noResize")

    if opt.jpegQuality is not None:
        components.append(f"jpeg_{opt.jpegQuality}")

    if opt.gaussianSigma is not None:
        components.append(f"gaussian_{opt.gaussianSigma}")

    trained_on = [opt.trainedOn] if getattr(opt, 'trainedOn', None) else []
    output_folder = os.path.join(opt.resultFolder, source, *trained_on, opt.modelName, '_'.join(components))
    return output_folder


def planned_results_paths(datasets, opt):
    """The result folders run_for_model() will write, known before the model is loaded."""
    planned_opt = copy.copy(opt)
    # get_model() changes cropSize for some models, which changes the folder name
    planned_opt.cropSize = FIXED_CROP_SIZES.get(opt.modelName, opt.cropSize)
    return [get_results_path(planned_opt, source) for source in group_by_source(datasets)]


def check_results_folders(paths, overwrite=False):
    """Stop before any work if results would be replaced, unless overwrite is set."""
    duplicates = sorted({path for path in paths if paths.count(path) > 1})
    if duplicates:
        raise SystemExit('These result folders would be written more than once in this run, so earlier results '
                         'would be lost (is an entry listed twice?):\n  ' + '\n  '.join(duplicates))

    if overwrite:
        return

    existing = [path for path in paths if os.path.isdir(path) and os.listdir(path)]
    if existing:
        shown = existing[:10] + ([f'... and {len(existing) - 10} more'] if len(existing) > 10 else [])
        raise SystemExit('Results already exist in:\n  ' + '\n  '.join(shown) +
                         '\nUse another --resultFolder or --source, or add --overwrite to replace them.')



def write_config(output_folder, options, opt, datasets):
    """
    Save how this result was made in config.yaml: the run's options (see user_options()), with this folder's
    model, checkpoint and degradation, and its datasets. It is a config file that evaluate.py can run again.
    """
    config = {key: value for key, value in options.items() if key not in DATA_OPTIONS and key != 'overwrite'}
    # benchmark.py sets these for each model and degradation, and get_model() may change cropSize
    for key in ('modelName', 'ckpt', 'cropSize', 'jpegQuality', 'gaussianSigma'):
        config[key] = getattr(opt, key)
    config['datasets'] = [{field: os.path.abspath(entry[field]) if field in ('real_path', 'fake_path') else entry.get(field)
                           for field in DATASET_FIELDS[0]} for entry in datasets]

    header = [f'# Written by: python {shlex.join(sys.argv)}',
              f'# on {datetime.datetime.now().isoformat(sep=" ", timespec="seconds")}']
    if getattr(opt, 'trainedOn', None):
        header.append(f'# trainedOn: {opt.trainedOn}')
    header.append('# Run it again with: python evaluate.py --config <this file> --resultFolder <another folder>')

    with open(os.path.join(output_folder, 'config.yaml'), 'w') as f:
        f.write('\n'.join(header) + '\n' + yaml.safe_dump(config, sort_keys=False))


def run_for_model(datasets, model, opt, options):
    """options: the run's options from user_options(), saved with each result in config.yaml."""
    device = setup_device(opt.gpus)

    collate_fn = patch_collate if opt.modelName == 'Fusing' else None

    # Each source (dataset) gets its own results folder
    for source, source_datasets in group_by_source(datasets).items():
        all_metrics = [evaluate_dataset(dataset_params, model, device, collate_fn, opt) for dataset_params in source_datasets]
        output_folder = get_results_path(opt, source)
        write_metrics(output_folder, all_metrics)
        write_config(output_folder, options, opt, source_datasets)


def evaluate_dataset(dataset_params, model, device, collate_fn, opt):
    """Evaluate the model on one dataset entry and return its metrics, labelled with source, generator and family."""
    set_random_seed()

    dataset = SyntheticImagesDataset(real_list=dataset_params['real_images'], fake_list=dataset_params['fake_images'],
                                     opt=opt, process_fn=processing)

    source = dataset_params.get('source', 'N/A') or 'N/A'
    generative_model = dataset_params.get('generative_model', 'N/A') or 'N/A'
    dataset_length = len(dataset) if dataset is not None else 'N/A'
    print(f'Source: {source:<20} Generative Model: {generative_model:<20} Dataset Length: {dataset_length:<15}')

    loader = torch.utils.data.DataLoader(dataset,
                                         batch_size=opt.batchSize,
                                         shuffle=False,
                                         num_workers=opt.numThreads,
                                         collate_fn=collate_fn)

    metrics = validate(model, loader, device, dataset_length=dataset_length, find_threshold=True)
    metrics['source'] = dataset_params['source'] if 'source' in dataset_params else 'unknown'
    metrics['generative_model'] = dataset_params['generative_model'] if 'generative_model' in dataset_params else 'unknown'
    metrics['family'] = dataset_params['family'] if 'family' in dataset_params else 'unknown'

    return metrics


if __name__ == '__main__':

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser = EvalOptions().initialize(parser)

    opt, config_lists = parse_with_config(parser, lists={'datasets': DATASET_FIELDS}, replace_groups=[DATA_OPTIONS])
    set_default_ckpt(opt)

    options = user_options(parser, opt)
    print_options({**options, **config_lists})

    datasets = build_datasets(opt, config_lists.get('datasets'))

    check_results_folders(planned_results_paths(datasets, opt), opt.overwrite)

    model = get_model(opt)

    run_for_model(datasets=datasets, model=model, opt=opt, options=options)


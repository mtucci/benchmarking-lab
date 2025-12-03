import argparse
import json
import numpy as np
import os
import analyze

def load_results(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)['results'][0]['times']
    
    # Convert to numpy array
    data = np.array(data)
    return data

def get_basename(file_path):
    return os.path.splitext(os.path.basename(file_path))[0]

def analyze_single(data, filename):
    # Compute and print summary statistics
    stats = analyze.summary_stats(data)
    print(f"Summary statistics for {filename}:")
    analyze.print_stats(stats)
    print()

    # Generate and save histogram
    histogram_file = f"{get_basename(filename)}_histogram.png"
    analyze.histogram(data, save_to=histogram_file, overlay_normal=True, ci=0.95)

    # Plot over time
    timeseries_file = f"{get_basename(filename)}_timeseries.png"
    analyze.timeseries(data, save_to=timeseries_file)

def compare(experiments):
    # Histogram comparison
    histogram_file = f"{'_vs_'.join(get_basename(f) for f in experiments)}_histogram.png"
    analyze.histogram(experiments.values(), save_to=histogram_file, overlay_normal=True, ci=0.95)
    print(f"Comparison histogram saved to {histogram_file}")

    # Overlay time series comparison
    timeseries_file = f"{'_vs_'.join(get_basename(f) for f in experiments)}_timeseries.png"
    analyze.overlay_timeseries(experiments.values(), save_to=timeseries_file)
    print(f"Comparison overlay time series plot saved to {timeseries_file}")

    # Compute comparative statistics for each pair
    filenames = list(experiments.keys())
    for i in range(len(filenames)):
        for j in range(i + 1, len(filenames)):
            print(f"\nComparative statistics between {filenames[i]} and {filenames[j]}:")
            analyze.compare_stats(experiments[filenames[i]], experiments[filenames[j]])
            print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze hyperfine benchmark results.")
    parser.add_argument('file', type=str, help="Path to the hyperfine JSON results file.")
    parser.add_argument('more_files', type=str, nargs='*', default=None,
                        help="(Optional) Path to other hyperfine JSON results files for comparison.")
    args = parser.parse_args()
    
    # Load benchmark results
    experiments = {}
    experiments[args.file] = load_results(args.file)
    if args.more_files:
        for f in args.more_files:
            experiments[f] = load_results(f)

    # Analyze each experiment separately
    for filename, data in experiments.items():
        analyze_single(data, filename)
        print()
    
    # If more than one file is provided, compare them
    if len(experiments) > 1:
        compare(experiments)
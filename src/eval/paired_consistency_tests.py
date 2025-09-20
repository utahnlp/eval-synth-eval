#!/usr/bin/env python3
"""
Independent samples t-test statistical analysis for CondaQA consistency results.
Compares human vs generated consistency using independent samples t-tests across multiple runs.

Usage: python paired_consistency_tests.py <model_base_name> <num_runs>
Example: python paired_consistency_tests.py o3-mini 5
"""

import sys
import re
import os
from scipy import stats
import numpy as np
from typing import Dict, List, Tuple


def match(model_response: str, gold_response: str) -> bool:
    """Check if model response matches gold response."""
    return model_response.strip().lower() == gold_response.strip().lower()


def extract_responses_from_line(line: str) -> List[str]:
    """Extract responses from Model/Gold responses line."""
    match_obj = re.search(r'\[(.*?)\]', line)
    if match_obj:
        responses_str = match_obj.group(1)
        try:
            return eval('[' + responses_str + ']')
        except:
            return []
    return []



def parse_bundle_consistency_fast(file_path: str) -> Dict[str, List[float]]:
    """
    Fast parse of bundle results file to extract consistency scores.
    Same logic as consistency_statistical_tests_fast.py
    """
    results = {
        'bundle_consistency': [],
        'paraphrase_consistency': [],
        'scope_consistency': [],
        'affirmative_consistency': []
    }

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Warning: File not found: {file_path}")
        return results

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("Model responses:"):
            model_responses = extract_responses_from_line(line)
            i += 1

            # Look for the next Gold responses line
            while i < len(lines) and not lines[i].strip().startswith("Gold responses:"):
                i += 1

            if i < len(lines):
                gold_responses = extract_responses_from_line(lines[i])

                if len(model_responses) >= 4 and len(gold_responses) >= 4:
                    # Convert to strings and strip
                    model_resp = [str(r).strip() if r else "" for r in model_responses[:4]]
                    gold_resp = [str(r).strip() if r else "" for r in gold_responses[:4]]

                    # Paraphrase consistency: both original and paraphrase correct
                    if model_resp[0] != "" and model_resp[1] != "":
                        para_consistent = (match(model_resp[1], gold_resp[1]) and
                                         match(model_resp[0], gold_resp[0]))
                        results['paraphrase_consistency'].append(1.0 if para_consistent else 0.0)

                    # Scope consistency: both original and scope correct
                    if model_resp[0] != "" and model_resp[2] != "":
                        scope_consistent = (match(model_resp[2], gold_resp[2]) and
                                          match(model_resp[0], gold_resp[0]))
                        results['scope_consistency'].append(1.0 if scope_consistent else 0.0)

                    # Affirmative consistency: both original and affirmative correct
                    if model_resp[0] != "" and model_resp[3] != "":
                        aff_consistent = (match(model_resp[3], gold_resp[3]) and
                                        match(model_resp[0], gold_resp[0]))
                        results['affirmative_consistency'].append(1.0 if aff_consistent else 0.0)

                    # Bundle consistency: all 4 responses correct
                    if all(resp != "" for resp in model_resp):
                        bundle_consistent = all(match(mr, gr) for mr, gr in zip(model_resp, gold_resp))
                        results['bundle_consistency'].append(1.0 if bundle_consistent else 0.0)

        i += 1

    return results


def combine_consistency_results(completed_results: Dict[str, List[float]],
                              incomplete_results: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Combine completed and incomplete consistency results."""
    combined = {}
    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']

    for category in categories:
        combined[category] = completed_results.get(category, []) + incomplete_results.get(category, [])

    return combined


def load_multiple_runs(model_base: str, num_runs: int) -> Tuple[Dict[str, List[List[float]]], Dict[str, List[List[float]]]]:
    """
    Load consistency data from multiple runs as individual data points.
    Returns (human_data, generated_data) where each is dict[category] = list of lists (one per run)
    """
    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']

    human_data = {cat: [] for cat in categories}
    generated_data = {cat: [] for cat in categories}

    for run_num in range(1, num_runs + 1):
        run_folder = f"{model_base}-run{run_num}"
        base_path = os.path.join("src", "eval", "chat-eval", run_folder)

        if not os.path.exists(base_path):
            print(f"Warning: Run folder not found: {base_path}")
            continue

        # Load human data
        human_completed_file = os.path.join(base_path, "og_edits_og_qs", "completed_bundle_results.txt")
        human_incomplete_file = os.path.join(base_path, "og_edits_og_qs", "incomplete_bundle_results.txt")

        # Load generated data
        gen_completed_file = os.path.join(base_path, "gen_edits_gen_qs", "completed_bundle_results.txt")
        gen_incomplete_file = os.path.join(base_path, "gen_edits_gen_qs", "incomplete_bundle_results.txt")

        print(f"Loading Run {run_num}...")

        # Parse human data using fast method
        human_completed = parse_bundle_consistency_fast(human_completed_file)
        human_incomplete = parse_bundle_consistency_fast(human_incomplete_file)

        # Parse generated data using fast method
        gen_completed = parse_bundle_consistency_fast(gen_completed_file)
        gen_incomplete = parse_bundle_consistency_fast(gen_incomplete_file)

        # Combine completed and incomplete for this run
        human_run_combined = combine_consistency_results(human_completed, human_incomplete)
        gen_run_combined = combine_consistency_results(gen_completed, gen_incomplete)

        # Add to data lists
        for category in categories:
            human_data[category].append(human_run_combined[category])
            generated_data[category].append(gen_run_combined[category])

    return human_data, generated_data


def perform_independent_ttest(human_runs: List[List[float]], generated_runs: List[List[float]], category: str) -> Tuple[float, float, int, int]:
    """
    Perform independent samples t-test using individual data points from multiple runs.
    Each run contributes individual bundle scores as independent observations.
    Returns (t_statistic, p_value, n_human, n_generated)
    """
    # Flatten all runs into single lists of individual scores
    human_scores = []
    generated_scores = []

    for run_data in human_runs:
        human_scores.extend(run_data)
    for run_data in generated_runs:
        generated_scores.extend(run_data)

    if len(human_scores) == 0 or len(generated_scores) == 0:
        print(f"Warning: No data available for {category}")
        return None, None, 0, 0

    # Perform independent samples t-test (Generated > Human)
    t_stat, p_value = stats.ttest_ind(generated_scores, human_scores, alternative='greater')

    return t_stat, p_value, len(human_scores), len(generated_scores)


def print_independent_results(human_data: Dict[str, List[List[float]]], generated_data: Dict[str, List[List[float]]], num_runs: int):
    """Print independent samples t-test results summary."""

    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']
    category_names = {
        'bundle_consistency': 'Bundle',
        'paraphrase_consistency': 'Paraphrase',
        'scope_consistency': 'Scope',
        'affirmative_consistency': 'Affirmative'
    }

    print("=" * 80)
    print("INDEPENDENT SAMPLES T-TEST CONSISTENCY RESULTS")
    print(f"Number of runs: {num_runs}")
    print("=" * 80)
    print()

    print("DATA SUMMARY:")
    print("-" * 70)
    print(f"{'Category':<12} {'Human':<15} {'Generated':<15} {'Total':<15}")
    print(f"{'':12} {'Total Bundles':<15} {'Total Bundles':<15} {'Human/Gen':<15}")
    print("-" * 70)

    for category in categories:
        # Count total bundles across all runs
        human_total = sum(len(run_data) for run_data in human_data[category])
        gen_total = sum(len(run_data) for run_data in generated_data[category])

        print(f"{category_names[category]:<12} {human_total:>13}   {gen_total:>13}   {human_total:>6}/{gen_total:<6}")
    print()

    print("MEAN CONSISTENCY COMPARISON:")
    print("-" * 60)
    print(f"{'Category':<12} {'Human':<8} {'Generated':<10} {'Difference':<10}")
    print("-" * 60)

    for category in categories:
        # Calculate overall means across all runs
        human_all_scores = []
        gen_all_scores = []

        for run_data in human_data[category]:
            human_all_scores.extend(run_data)
        for run_data in generated_data[category]:
            gen_all_scores.extend(run_data)

        if human_all_scores and gen_all_scores:
            human_mean = np.mean(human_all_scores)
            gen_mean = np.mean(gen_all_scores)
            diff = gen_mean - human_mean

            print(f"{category_names[category]:<12} {human_mean:>6.3f}   {gen_mean:>8.3f}   {diff:>+8.3f}")
        else:
            print(f"{category_names[category]:<12} {'N/A':<8} {'N/A':<10} {'N/A':<10}")
    print()

    print("INDEPENDENT T-TEST RESULTS (Generated > Human):")
    print("-" * 90)
    print(f"{'Category':<12} {'t-statistic':<12} {'p-value':<10} {'n_human':<8} {'n_gen':<8} {'Significant':<12}")
    print("-" * 90)

    for category in categories:
        if human_data[category] and generated_data[category]:
            t_stat, p_value, n_human, n_gen = perform_independent_ttest(
                human_data[category], generated_data[category], category
            )

            if t_stat is not None and p_value is not None:
                significant = "Yes*" if p_value < 0.05 else "No"
                print(f"{category_names[category]:<12} {t_stat:>10.3f}   {p_value:>8.4f}   {n_human:>6}   {n_gen:>6}   {significant:<12}")
            else:
                print(f"{category_names[category]:<12} {'N/A':<12} {'N/A':<10} {n_human:>6}   {n_gen:>6}   {'N/A':<12}")
        else:
            print(f"{category_names[category]:<12} {'N/A':<12} {'N/A':<10} {'N/A':<8} {'N/A':<8} {'N/A':<12}")

    print()
    print("* p < 0.05 (one-tailed independent samples t-test: Generated > Human)")
    print()
    print("Analysis Details:")
    print("- Uses individual bundle scores from each run as independent observations")
    print("- Independent samples t-test compares group means")
    print("- Includes both completed and incomplete bundles")
    print("- Should match single-run analysis when num_runs=1")
    print("- Multiple runs increase sample size and statistical power")
    print("=" * 80)


def main():
    if len(sys.argv) != 3:
        print("Usage: python paired_consistency_tests.py <model_base_name> <num_runs>")
        print("Example: python paired_consistency_tests.py o3-mini 5")
        sys.exit(1)

    model_base = sys.argv[1]
    num_runs = int(sys.argv[2])

    print(f"Loading paired consistency data for {model_base} with {num_runs} runs...")
    print()

    # Load data from multiple runs
    human_data, generated_data = load_multiple_runs(model_base, num_runs)

    # Print results
    print_independent_results(human_data, generated_data, num_runs)


if __name__ == "__main__":
    main()
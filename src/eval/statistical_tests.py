#!/usr/bin/env python3
"""
Statistical testing script for CondaQA evaluation results.
Performs t-tests comparing human vs generated question/edit performance.

Usage: python statistical_tests.py <model_folder>
Example: python statistical_tests.py o3
"""

import sys
import re
import os
from scipy import stats
import numpy as np
from typing import Dict, List, Tuple


def parse_bundle_results(file_path: str) -> Dict[str, List[float]]:
    """
    Parse bundle results file to extract individual accuracies for each category.

    Returns dict with keys: 'original', 'paraphrase', 'scope', 'affirmative'
    Each value is a list of 0s and 1s representing individual bundle accuracies.
    """
    results = {
        'original': [],
        'paraphrase': [],
        'scope': [],
        'affirmative': []
    }

    categories = ['original', 'paraphrase', 'scope', 'affirmative']

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Warning: File not found: {file_path}")
        return results

    # Split by bundle headers
    bundle_sections = re.split(r'Results for bundle: \d+/\d+', content)[1:]

    for section in bundle_sections:
        lines = section.strip().split('\n')

        model_responses = None
        gold_responses = None

        for line in lines:
            if line.startswith("Model responses:"):
                # Extract list from string representation
                match = re.search(r'\[(.*?)\]', line)
                if match:
                    responses_str = match.group(1)
                    # Parse the list - handle quoted strings
                    model_responses = eval('[' + responses_str + ']')
            elif line.startswith("Gold responses:"):
                match = re.search(r'\[(.*?)\]', line)
                if match:
                    responses_str = match.group(1)
                    gold_responses = eval('[' + responses_str + ']')

        # Calculate accuracies for this bundle
        if model_responses and gold_responses and len(model_responses) == len(gold_responses):
            # Handle cases where there are fewer than 4 responses (missing edit types)
            num_responses = min(len(model_responses), len(gold_responses), 4)

            for i in range(num_responses):
                if i < len(categories):
                    category = categories[i]

                    # Skip if this edit type doesn't exist for this bundle (empty string)
                    model_resp = str(model_responses[i]).strip()
                    gold_resp = str(gold_responses[i]).strip()

                    if model_resp == '' or gold_resp == '':
                        continue  # Skip this edit type for this bundle

                    # Normalize responses for comparison
                    model_resp = model_resp.upper()
                    gold_resp = gold_resp.upper()

                    # Handle "Don't Know" responses
                    if model_resp in ["DON'T KNOW", "DONT KNOW", "UNKNOWN"]:
                        model_resp = "DON'T KNOW"

                    accuracy = 1.0 if model_resp == gold_resp else 0.0
                    results[category].append(accuracy)

    return results


def combine_bundle_results(completed_results: Dict[str, List[float]],
                          incomplete_results: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Combine completed and incomplete bundle results."""
    combined = {}
    categories = ['original', 'paraphrase', 'scope', 'affirmative']

    for category in categories:
        combined[category] = completed_results.get(category, []) + incomplete_results.get(category, [])

    return combined


def perform_ttest(human_data: List[float], generated_data: List[float], category: str) -> Tuple[float, float]:
    """Perform independent samples t-test."""
    if len(human_data) == 0 or len(generated_data) == 0:
        print(f"Warning: No data available for {category}")
        return None, None

    # Perform independent samples t-test
    t_stat, p_value = stats.ttest_ind(generated_data, human_data, alternative='greater')

    return t_stat, p_value


def print_summary_with_breakdown(human_results: Dict[str, List[float]],
                                generated_results: Dict[str, List[float]],
                                human_completed: Dict[str, List[float]],
                                human_incomplete: Dict[str, List[float]],
                                generated_completed: Dict[str, List[float]],
                                generated_incomplete: Dict[str, List[float]]) -> None:
    """Print summary statistics and test results with breakdown."""

    categories = ['original', 'paraphrase', 'scope', 'affirmative']
    category_names = {
        'original': 'Questions',
        'paraphrase': 'Paraphrase',
        'scope': 'Scope',
        'affirmative': 'Affirmative'
    }

    print("=" * 80)
    print("STATISTICAL TESTING RESULTS (INCLUDING INCOMPLETE BUNDLES)")
    print("=" * 80)
    print()

    print("DATA SUMMARY:")
    print("-" * 70)
    print(f"{'Category':<12} {'Human':<15} {'Generated':<15} {'Total':<15}")
    print(f"{'':12} {'Comp/Inc':<15} {'Comp/Inc':<15} {'Human/Gen':<15}")
    print("-" * 70)

    for category in categories:
        h_comp = len(human_completed[category])
        h_inc = len(human_incomplete[category])
        g_comp = len(generated_completed[category])
        g_inc = len(generated_incomplete[category])
        h_total = h_comp + h_inc
        g_total = g_comp + g_inc

        print(f"{category_names[category]:<12} {h_comp:2d}/{h_inc:2d} ({h_total:2d})    {g_comp:2d}/{g_inc:2d} ({g_total:2d})     {h_total:2d}/{g_total:2d}")
    print()

    print("ACCURACY COMPARISON:")
    print("-" * 60)
    print(f"{'Category':<12} {'Human':<8} {'Generated':<10} {'Difference':<10}")
    print("-" * 60)

    for category in categories:
        human_acc = np.mean(human_results[category]) if human_results[category] else 0
        generated_acc = np.mean(generated_results[category]) if generated_results[category] else 0
        diff = generated_acc - human_acc

        print(f"{category_names[category]:<12} {human_acc:>6.3f}   {generated_acc:>8.3f}   {diff:>+8.3f}")
    print()

    print("T-TEST RESULTS (Generated > Human):")
    print("-" * 60)
    print(f"{'Category':<12} {'t-statistic':<12} {'p-value':<10} {'Significant':<12}")
    print("-" * 60)

    for category in categories:
        t_stat, p_value = perform_ttest(human_results[category],
                                      generated_results[category],
                                      category)

        if t_stat is not None and p_value is not None:
            significant = "Yes*" if p_value < 0.05 else "No"
            print(f"{category_names[category]:<12} {t_stat:>10.3f}   {p_value:>8.4f}   {significant:<12}")
        else:
            print(f"{category_names[category]:<12} {'N/A':<12} {'N/A':<10} {'N/A':<12}")

    print()
    print("* p < 0.05 (one-tailed test: Generated > Human)")
    print("=" * 80)


def main():
    if len(sys.argv) != 2:
        print("Usage: python statistical_tests.py <model_folder>")
        print("Example: python statistical_tests.py o3")
        sys.exit(1)

    model_folder = sys.argv[1]
    base_path = os.path.join("src", "eval", model_folder)

    if not os.path.exists(base_path):
        print(f"Error: Model folder not found: {base_path}")
        sys.exit(1)

    # Paths to human and generated data
    human_path = os.path.join(base_path, "og_edits_og_qs")
    generated_path = os.path.join(base_path, "gen_edits_gen_qs")

    if not os.path.exists(human_path):
        print(f"Error: Human data folder not found: {human_path}")
        sys.exit(1)

    if not os.path.exists(generated_path):
        print(f"Error: Generated data folder not found: {generated_path}")
        sys.exit(1)

    # Load individual bundle results for both completed and incomplete
    human_completed_file = os.path.join(human_path, "completed_bundle_results.txt")
    human_incomplete_file = os.path.join(human_path, "incomplete_bundle_results.txt")
    generated_completed_file = os.path.join(generated_path, "completed_bundle_results.txt")
    generated_incomplete_file = os.path.join(generated_path, "incomplete_bundle_results.txt")

    print(f"Loading data for model: {model_folder}")
    print(f"Human completed: {human_completed_file}")
    print(f"Human incomplete: {human_incomplete_file}")
    print(f"Generated completed: {generated_completed_file}")
    print(f"Generated incomplete: {generated_incomplete_file}")
    print()

    # Parse both completed and incomplete results
    human_completed = parse_bundle_results(human_completed_file)
    human_incomplete = parse_bundle_results(human_incomplete_file)
    generated_completed = parse_bundle_results(generated_completed_file)
    generated_incomplete = parse_bundle_results(generated_incomplete_file)

    # Combine completed and incomplete results
    human_results = combine_bundle_results(human_completed, human_incomplete)
    generated_results = combine_bundle_results(generated_completed, generated_incomplete)

    # Print results with breakdown information
    print_summary_with_breakdown(human_results, generated_results,
                                human_completed, human_incomplete,
                                generated_completed, generated_incomplete)


if __name__ == "__main__":
    main()
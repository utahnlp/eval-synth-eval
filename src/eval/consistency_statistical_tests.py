#!/usr/bin/env python3
"""
Statistical testing script for CondaQA consistency results.
Performs t-tests comparing human vs generated consistency scores.

Usage: python consistency_statistical_tests.py <model_folder>
Example: python consistency_statistical_tests.py gpt4-o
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


def parse_bundle_consistency(file_path: str) -> Dict[str, List[float]]:
    """
    Parse bundle results file to extract individual consistency scores for each category.

    Consistency definitions:
    - bundle_consistency: All 4 responses correct
    - paraphrase_consistency: Both original and paraphrase correct
    - scope_consistency: Both original and scope correct
    - affirmative_consistency: Both original and affirmative correct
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

    model_responses = None
    gold_responses = None

    for line in lines:
        line = line.strip()
        if line.startswith("Model responses:"):
            # Extract list from string representation
            match_obj = re.search(r'\[(.*?)\]', line)
            if match_obj:
                responses_str = match_obj.group(1)
                try:
                    model_responses = eval('[' + responses_str + ']')
                except:
                    model_responses = None
        elif line.startswith("Gold responses:"):
            match_obj = re.search(r'\[(.*?)\]', line)
            if match_obj:
                responses_str = match_obj.group(1)
                try:
                    gold_responses = eval('[' + responses_str + ']')
                except:
                    gold_responses = None

            # Process the bundle when we have both responses
            if model_responses and gold_responses:
                # Ensure we have strings and handle missing responses
                model_resp = [str(r).strip() if r else "" for r in model_responses]
                gold_resp = [str(r).strip() if r else "" for r in gold_responses]

                # Paraphrase consistency: both original and paraphrase correct
                if (len(model_resp) > 1 and len(gold_resp) > 1 and
                    model_resp[0] != "" and model_resp[1] != ""):
                    para_consistent = (match(model_resp[1], gold_resp[1]) and
                                     match(model_resp[0], gold_resp[0]))
                    results['paraphrase_consistency'].append(1.0 if para_consistent else 0.0)

                # Scope consistency: both original and scope correct
                if (len(model_resp) > 2 and len(gold_resp) > 2 and
                    model_resp[0] != "" and model_resp[2] != ""):
                    scope_consistent = (match(model_resp[2], gold_resp[2]) and
                                      match(model_resp[0], gold_resp[0]))
                    results['scope_consistency'].append(1.0 if scope_consistent else 0.0)

                # Affirmative consistency: both original and affirmative correct
                if (len(model_resp) > 3 and len(gold_resp) > 3 and
                    model_resp[0] != "" and model_resp[3] != ""):
                    aff_consistent = (match(model_resp[3], gold_resp[3]) and
                                    match(model_resp[0], gold_resp[0]))
                    results['affirmative_consistency'].append(1.0 if aff_consistent else 0.0)

                # Bundle consistency: all 4 responses correct
                if (len(model_resp) >= 4 and len(gold_resp) >= 4 and
                    all(resp != "" for resp in model_resp[:4])):
                    bundle_consistent = all(match(mr, gr) for mr, gr in zip(model_resp[:4], gold_resp[:4]))
                    results['bundle_consistency'].append(1.0 if bundle_consistent else 0.0)

                # Reset for next bundle
                model_responses = None
                gold_responses = None

    return results


def combine_consistency_results(completed_results: Dict[str, List[float]],
                              incomplete_results: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Combine completed and incomplete consistency results."""
    combined = {}
    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']

    for category in categories:
        combined[category] = completed_results.get(category, []) + incomplete_results.get(category, [])

    return combined


def perform_ttest(human_data: List[float], generated_data: List[float], category: str) -> Tuple[float, float]:
    """Perform independent samples t-test."""
    if len(human_data) == 0 or len(generated_data) == 0:
        print(f"Warning: No data available for {category}")
        return None, None

    # Perform independent samples t-test (Generated > Human)
    t_stat, p_value = stats.ttest_ind(generated_data, human_data, alternative='greater')

    return t_stat, p_value


def print_consistency_summary(human_results: Dict[str, List[float]],
                            generated_results: Dict[str, List[float]],
                            human_completed: Dict[str, List[float]],
                            human_incomplete: Dict[str, List[float]],
                            generated_completed: Dict[str, List[float]],
                            generated_incomplete: Dict[str, List[float]]) -> None:
    """Print consistency summary statistics and test results."""

    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']
    category_names = {
        'bundle_consistency': 'Bundle',
        'paraphrase_consistency': 'Paraphrase',
        'scope_consistency': 'Scope',
        'affirmative_consistency': 'Affirmative'
    }

    print("=" * 80)
    print("CONSISTENCY STATISTICAL TESTING RESULTS")
    print("=" * 80)
    print()

    print("CONSISTENCY DATA SUMMARY:")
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

    print("CONSISTENCY COMPARISON:")
    print("-" * 60)
    print(f"{'Category':<12} {'Human':<8} {'Generated':<10} {'Difference':<10}")
    print("-" * 60)

    for category in categories:
        human_consistency = np.mean(human_results[category]) if human_results[category] else 0
        generated_consistency = np.mean(generated_results[category]) if generated_results[category] else 0
        diff = generated_consistency - human_consistency

        print(f"{category_names[category]:<12} {human_consistency:>6.3f}   {generated_consistency:>8.3f}   {diff:>+8.3f}")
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
    print()
    print("Consistency Definitions:")
    print("- Bundle: All 4 responses (original, paraphrase, scope, affirmative) correct")
    print("- Paraphrase: Both original and paraphrase responses correct")
    print("- Scope: Both original and scope responses correct")
    print("- Affirmative: Both original and affirmative responses correct")
    print("=" * 80)


def main():
    if len(sys.argv) != 2:
        print("Usage: python consistency_statistical_tests.py <model_folder>")
        print("Example: python consistency_statistical_tests.py gpt4-o")
        sys.exit(1)

    model_folder = sys.argv[1]
    base_path = os.path.join("src", "eval", "chat-eval", model_folder)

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

    print(f"Loading consistency data for model: {model_folder}")
    print(f"Human completed: {human_completed_file}")
    print(f"Human incomplete: {human_incomplete_file}")
    print(f"Generated completed: {generated_completed_file}")
    print(f"Generated incomplete: {generated_incomplete_file}")
    print()

    # Parse both completed and incomplete results
    human_completed = parse_bundle_consistency(human_completed_file)
    human_incomplete = parse_bundle_consistency(human_incomplete_file)
    generated_completed = parse_bundle_consistency(generated_completed_file)
    generated_incomplete = parse_bundle_consistency(generated_incomplete_file)

    # Combine completed and incomplete results
    human_results = combine_consistency_results(human_completed, human_incomplete)
    generated_results = combine_consistency_results(generated_completed, generated_incomplete)

    # Print results with breakdown information
    print_consistency_summary(human_results, generated_results,
                             human_completed, human_incomplete,
                             generated_completed, generated_incomplete)


if __name__ == "__main__":
    main()
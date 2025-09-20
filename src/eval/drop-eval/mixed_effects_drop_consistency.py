#!/usr/bin/env python3
"""
Mixed-effects model statistical analysis for DROP F1 score and consistency comparison.
Performs 2 statistical tests:
1. F1 score comparison between original vs generated questions
2. Consistency comparison (both questions F1 > 0.8) between original vs generated

Usage: python mixed_effects_drop_consistency.py <model_base_name> <num_runs>
Example: python mixed_effects_drop_consistency.py o3 5
"""

import sys
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

try:
    from statsmodels.formula.api import mixedlm
    MIXED_EFFECTS_AVAILABLE = True
except ImportError:
    MIXED_EFFECTS_AVAILABLE = False
    print("Error: statsmodels not available. Please install with: pip install statsmodels")
    sys.exit(1)


def parse_drop_results_text(file_path: str) -> List[Dict]:
    """
    Parse the DROP results text file format.
    Extracts bundle results with F1 scores.
    """
    results = []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return []

    # Split by "Results for bundle:" to get individual bundles
    bundles = content.split("Results for bundle: ")[1:]  # Skip empty first element

    for bundle in bundles:
        lines = bundle.strip().split('\n')
        if len(lines) < 3:
            continue

        try:
            # Extract bundle ID from first line
            bundle_id = lines[0].split()[0].split('/')[0]

            # Find scoring results line (handle both quote formats)
            scoring_line = None
            for line in lines:
                if line.startswith('"Scoring results:') or line.startswith("Scoring results:"):
                    scoring_line = line
                    break

            if scoring_line:
                # Extract the JSON from the scoring results line
                # Handle both quote formats
                if scoring_line.startswith('"Scoring results: '):
                    json_str = scoring_line.replace('"Scoring results: ', '').rstrip('"\\n')
                else:
                    json_str = scoring_line.replace('Scoring results: ', '').strip()

                # Handle escaped characters in the string
                json_str = json_str.replace('\\n', '').replace('\\', '')

                try:
                    # Use ast.literal_eval for safer evaluation
                    import ast
                    scoring_data = ast.literal_eval(json_str)
                except:
                    # Fallback to eval if ast.literal_eval fails
                    try:
                        scoring_data = eval(json_str)
                    except Exception as e:
                        print(f"Error parsing scoring data: {e}")
                        print(f"Raw string: {json_str}")
                        continue

                # Extract F1 scores
                gen_f1 = scoring_data.get('gen_q', {}).get('f1', None)
                compositional_f1 = scoring_data.get('compositional', {}).get('f1', None)

                results.append({
                    'query_id': bundle_id,
                    'gen_f1': gen_f1,
                    'compositional_f1': compositional_f1
                })
        except Exception as e:
            print(f"Error parsing bundle in {file_path}: {e}")
            continue

    return results


def load_f1_score_data(model_base: str, num_runs: int, base_dir: str = "src/eval/drop-results/chat") -> pd.DataFrame:
    """
    Load F1 scores from multiple runs for statistical comparison.
    Returns DataFrame with columns: run, condition, f1_score, query_id, obs_id
    """
    data = []

    for run_num in range(1, num_runs + 1):
        print(f"Loading F1 data from Run {run_num}...")

        run_folder = f"{model_base}-run{run_num}"
        run_path = os.path.join(base_dir, run_folder)

        if not os.path.exists(run_path):
            print(f"Warning: Run folder not found: {run_path}")
            continue

        original_path = os.path.join(run_path, "original")
        generated_path = os.path.join(run_path, "generated")

        if not os.path.exists(original_path) or not os.path.exists(generated_path):
            print(f"Warning: Missing original/generated subdirectories in {run_path}")
            continue

        # Parse original (human) data - both completed and incomplete bundles
        original_files = [f for f in os.listdir(original_path) if f.endswith('.json')]
        for file_name in original_files:
            if os.path.basename(file_name) in ['completed_bundle_results.json', 'incomplete_bundle_results.json']:
                file_path = os.path.join(original_path, file_name)
                results = parse_drop_results_text(file_path)

                for result in results:
                    if result['gen_f1'] is not None:
                        data.append({
                            'run': run_num,
                            'condition': 'original',
                            'f1_score': result['gen_f1'],
                            'query_id': result['query_id'],
                            'obs_id': f'orig_r{run_num}_q{result["query_id"]}'
                        })

        # Parse generated (contrastive) data - both completed and incomplete bundles
        generated_files = [f for f in os.listdir(generated_path) if f.endswith('.json')]
        for file_name in generated_files:
            if os.path.basename(file_name) in ['completed_bundle_results.json', 'incomplete_bundle_results.json']:
                file_path = os.path.join(generated_path, file_name)
                results = parse_drop_results_text(file_path)

                for result in results:
                    if result['gen_f1'] is not None:
                        data.append({
                            'run': run_num,
                            'condition': 'generated',
                            'f1_score': result['gen_f1'],
                            'query_id': result['query_id'],
                            'obs_id': f'gen_r{run_num}_q{result["query_id"]}'
                        })

    return pd.DataFrame(data) if data else pd.DataFrame()


def load_consistency_data(model_base: str, num_runs: int, base_dir: str = "src/eval/drop-results/chat") -> pd.DataFrame:
    """
    Load consistency data from multiple runs for statistical comparison.
    Consistency = both original and generated questions have F1 > 0.8
    Returns DataFrame with columns: run, query_id, consistency, obs_id
    """
    data = []

    for run_num in range(1, num_runs + 1):
        print(f"Loading consistency data from Run {run_num}...")

        run_folder = f"{model_base}-run{run_num}"
        run_path = os.path.join(base_dir, run_folder)

        if not os.path.exists(run_path):
            continue

        original_path = os.path.join(run_path, "original")
        generated_path = os.path.join(run_path, "generated")

        if not os.path.exists(original_path) or not os.path.exists(generated_path):
            continue

        # Parse both original and generated data
        original_file = os.path.join(original_path, "completed_bundle_results.json")
        generated_file = os.path.join(generated_path, "completed_bundle_results.json")

        if os.path.exists(original_file) and os.path.exists(generated_file):
            original_results = parse_drop_results_text(original_file)
            generated_results = parse_drop_results_text(generated_file)

            # Match by query_id and compute consistency
            for orig_result in original_results:
                question_f1 = orig_result.get("gen_f1")
                comp_f1 = orig_result.get("compositional_f1")

                is_consistent = question_f1 > 0.8 and comp_f1 >0.8

                data.append({
                    'run': run_num,
                    'query_id': orig_result["query_id"],
                    'condition': "original",
                    'consistency': 1.0 if is_consistent else 0.0,
                    'obs_id': f'cons_r{run_num}_q{orig_result["query_id"]}'
                })
            for gen_result in generated_results:
                question_f1 = orig_result["gen_f1"]
                generated_f1 = gen_result["compositional_f1"]

                # Consistency = both F1 > 0.8
                is_consistent = question_f1 > 0.8 and generated_f1 > 0.8

                data.append({
                    'run': run_num,
                    'query_id': gen_result["query_id"],
                    'condition': "generated",
                    'consistency': 1.0 if is_consistent else 0.0,
                    'obs_id': f'cons_r{run_num}_q{gen_result["query_id"]}'
                })

    return pd.DataFrame(data) if data else pd.DataFrame()


def perform_f1_mixed_effects(f1_df: pd.DataFrame) -> dict:
    """
    Perform mixed-effects analysis for F1 score comparison.
    Returns model results dictionary.
    """
    if f1_df.empty:
        return None

    conditions = f1_df['condition'].unique()
    if len(conditions) < 2:
        return None

    try:
        # Fit mixed-effects model: f1_score ~ condition + (1|query_id)
        model = mixedlm("f1_score ~ condition", f1_df, groups=f1_df["query_id"])
        fitted_model = model.fit()

        # Extract key statistics
        condition_coef = fitted_model.params.get('condition[T.original]', 0)
        condition_pvalue_twotailed = fitted_model.pvalues.get('condition[T.original]', 1)

        # One-tailed p-value for hypothesis: Generated > Original (matching CondaQA logic)
        # Coefficient is Original - Generated, so negative coef means Generated > Original
        if condition_coef < 0:  # Generated > Original (our hypothesis)
            condition_pvalue = condition_pvalue_twotailed / 2
        else:  # Original > Generated (opposite of our hypothesis)
            condition_pvalue = 1 - (condition_pvalue_twotailed / 2)

        # Calculate means and standard deviations by condition
        means = f1_df.groupby('condition')['f1_score'].mean()
        stds = f1_df.groupby('condition')['f1_score'].std()
        counts = f1_df.groupby('condition').size()

        original_mean = means.get('original', 0)
        generated_mean = means.get('generated', 0)
        original_std = stds.get('original', 0)
        generated_std = stds.get('generated', 0)
        original_count = counts.get('original', 0)
        generated_count = counts.get('generated', 0)

        # Calculate run-level standard errors
        run_means = f1_df.groupby(['condition', 'run'])['f1_score'].mean().unstack(level=0)
        original_run_se = run_means['original'].std() if 'original' in run_means.columns else 0
        generated_run_se = run_means['generated'].std() if 'generated' in run_means.columns else 0

        return {
            'model': fitted_model,
            'condition_coefficient': condition_coef,
            'p_value': condition_pvalue,
            'p_value_twotailed': condition_pvalue_twotailed,
            'original_mean': original_mean,
            'generated_mean': generated_mean,
            'original_std': original_std,
            'generated_std': generated_std,
            'original_run_se': original_run_se,
            'generated_run_se': generated_run_se,
            'n_obs': len(f1_df),
            'n_original': original_count,
            'n_generated': generated_count,
            'n_runs': f1_df['run'].nunique(),
            'n_queries': f1_df['query_id'].nunique()
        }

    except Exception as e:
        print(f"Warning: F1 mixed-effects model failed: {e}")
        return None


def perform_consistency_mixed_effects(consistency_df: pd.DataFrame) -> dict:
    """
    Perform mixed-effects analysis for consistency scores.
    Returns model results dictionary.
    """
    if consistency_df.empty:
        return None

    try:
        
        model = mixedlm("consistency ~ condition", consistency_df, groups=consistency_df["query_id"])
        fitted_model = model.fit()
        condition_coef = fitted_model.params.get('condition[T.original]', 0)
        condition_pvalue_twotailed = fitted_model.pvalues.get('condition[T.original]', 1)

        # One-tailed p-value for hypothesis: Generated > Original (matching CondaQA logic)
        # Coefficient is Original - Generated, so negative coef means Generated > Original
        if condition_coef < 0:  # Generated > Original (our hypothesis)
            condition_pvalue = condition_pvalue_twotailed / 2
        else:  # Original > Generated (opposite of our hypothesis)
            condition_pvalue = 1 - (condition_pvalue_twotailed / 2)

        means = consistency_df.groupby('condition')['consistency'].mean()
        stds = consistency_df.groupby('condition')['consistency'].std()
        counts = consistency_df.groupby('condition').size()

        original_mean = means.get('original', 0)
        generated_mean = means.get('generated', 0)
        original_std = stds.get('original', 0)
        generated_std = stds.get('generated', 0)
        original_count = counts.get('original', 0)
        generated_count = counts.get('generated', 0)

        run_means = consistency_df.groupby(['condition', 'run'])['consistency'].mean().unstack(level=0)
        original_run_se = run_means['original'].std() if 'original' in run_means.columns else 0
        generated_run_se = run_means['generated'].std() if 'generated' in run_means.columns else 0

        return {
            'model': fitted_model,
            'condition_coefficient': condition_coef,
            'p_value': condition_pvalue,
            'p_value_twotailed': condition_pvalue_twotailed,
            'original_mean': original_mean,
            'generated_mean': generated_mean,
            'original_std': original_std,
            'generated_std': generated_std,
            'run_means': run_means.to_dict(orient='index'),
            'original_run_se': original_run_se,
            'generated_run_se': generated_run_se,
            'n_obs': len(consistency_df),
            'n_original': original_count,
            'n_generated': generated_count,
            'n_queries': consistency_df['query_id'].nunique(),
            'n_runs': consistency_df['run'].nunique()
        }

    except Exception as e:
        print(f"Warning: Consistency mixed-effects model failed: {e}")
        return None


def print_f1_results(f1_results: dict, num_runs: int):
    """Print F1 score comparison analysis results."""

    print("=" * 100)
    print("DROP F1 SCORE COMPARISON - MIXED-EFFECTS MODEL RESULTS")
    print(f"Number of runs: {num_runs}")
    print("Comparing F1 scores: Original (human) vs Generated (contrastive) questions")
    print("=" * 100)
    print()

    if not f1_results:
        print("No F1 data available for analysis or model failed to converge.")
        print("=" * 100)
        return

    print("DATA SUMMARY:")
    print("-" * 80)
    print(f"Total Observations: {f1_results['n_obs']}")
    print(f"Original Observations: {f1_results['n_original']}")
    print(f"Generated Observations: {f1_results['n_generated']}")
    print(f"Unique Queries: {f1_results['n_queries']}")
    print(f"Runs: {f1_results['n_runs']}")
    print()

    print("F1 SCORE COMPARISON:")
    print("-" * 80)
    print(f"Original Mean F1: {f1_results['original_mean']:.3f} (±{f1_results['original_run_se']:.3f})")
    print(f"Generated Mean F1: {f1_results['generated_mean']:.3f} (±{f1_results['generated_run_se']:.3f})")

    difference = f1_results['original_mean'] - f1_results['generated_mean']
    print(f"Difference (Original - Generated): {difference:.3f}")
    print()

    print("MIXED-EFFECTS MODEL SUMMARY:")
    print("-" * 80)
    print("Model: f1_score ~ condition + (1|query_id)")
    print(f"Condition Coefficient: {f1_results['condition_coefficient']:.4f}")
    print(f"Two-tailed p-value: {f1_results['p_value_twotailed']:.4f}")
    print(f"One-tailed p-value: {f1_results['p_value']:.4f}")

    significant = "Yes*" if f1_results['p_value'] < 0.05 else "No"
    print(f"Significant difference (p<0.05): {significant}")
    print()

    print("INTERPRETATION:")
    print("- Positive coefficient: Original questions have higher F1 scores")
    print("- Negative coefficient: Generated questions have higher F1 scores")
    print("- One-tailed p-value tests hypothesis: Generated > Original")
    print("- Mixed-effects model accounts for query difficulty variation")
    if difference > 0:
        print("- Results suggest original questions are easier than generated questions")
    else:
        print("- Results suggest generated questions are easier than original questions")
    print("=" * 100)
    print()


def print_consistency_results(consistency_results: dict, num_runs: int):
    """Print consistency analysis results."""

    print("=" * 100)
    print("DROP CONSISTENCY ANALYSIS - MIXED-EFFECTS MODEL RESULTS")
    print(f"Number of runs: {num_runs}")
    print("Consistency = both original and generated questions have F1 > 0.8")
    print("=" * 100)
    print()

    if not consistency_results:
        print("No consistency data available for analysis or model failed to converge.")
        print("=" * 100)
        return

    print("DATA SUMMARY:")
    print("-" * 80)
    print(f"Total Observations: {consistency_results['n_obs']}")
    print(f"Unique Queries: {consistency_results['n_queries']}")
    print(f"Runs: {consistency_results['n_runs']}")
    print(f"Original Observations: {consistency_results['n_original']}")
    print(f"Generated Observations: {consistency_results['n_generated']}")
    print()

    print("CONSISTENCY SCORE COMPARISON:")
    print("-" * 80)
    print(f"Original Consistency: {consistency_results['original_mean']:.3f}% (±{consistency_results['original_run_se']:.3f}%)")
    print(f"Generated Consistency: {consistency_results['generated_mean']:.3f}% (±{consistency_results['generated_run_se']:.3f}%)")
    difference = consistency_results['original_mean'] - consistency_results['generated_mean']
    print(f"Difference (Original - Generated): {difference:.3f}%")
    print()

    print("MIXED-EFFECTS MODEL SUMMARY:")
    print("-" * 80)
    print("Model: consistency ~ condition + (1|query_id)")
    print(f"Condition Coefficient: {consistency_results['condition_coefficient']:.4f}")
    print(f"Two-tailed p-value: {consistency_results['p_value_twotailed']:.4f}")
    print(f"One-tailed p-value: {consistency_results['p_value']:.4f}")

    significant = "Yes*" if consistency_results['p_value'] < 0.05 else "No"
    print(f"Significant difference (p<0.05): {significant}")
    print()

    print("INTERPRETATION:")
    print("- Positive coefficient: Original questions have higher consistency")
    print("- Negative coefficient: Generated questions have higher consistency")
    print("- One-tailed p-value tests hypothesis: Generated > Original")
    print("- Mixed-effects model accounts for query difficulty variation")
    print("=" * 100)
    print()

def main():
    if len(sys.argv) != 3:
        print("Usage: python mixed_effects_drop_consistency.py <model_base_name> <num_runs>")
        print("Example: python mixed_effects_drop_consistency.py o3 5")
        print()
        print("Expected directory structure:")
        print("src/eval/drop-results/chat/{model_base}-run{num}/")
        print("  - original/completed_bundle_results.json")
        print("  - generated/completed_bundle_results.json")
        print("  (and other .json result files)")
        sys.exit(1)

    model_base = sys.argv[1]
    num_runs = int(sys.argv[2])

    if num_runs < 2:
        print("Error: Mixed-effects analysis requires at least 2 runs")
        sys.exit(1)

    print(f"Loading DROP data for {model_base} with {num_runs} runs...")
    print("Performing 2 statistical analyses:")
    print("1. F1 score comparison between original vs generated questions")
    print("2. Consistency analysis (both questions F1 > 0.8)")
    print()

    # Analysis 1: F1 Score Comparison
    print("Loading F1 score data...")
    f1_df = load_f1_score_data(model_base, num_runs)

    if not f1_df.empty:
        f1_results = perform_f1_mixed_effects(f1_df)
        print_f1_results(f1_results, num_runs)
    else:
        print("No F1 data found for analysis.")
        print()

    # Analysis 2: Consistency Analysis
    print("Loading consistency data...")
    consistency_df = load_consistency_data(model_base, num_runs)

    if not consistency_df.empty:
        consistency_results = perform_consistency_mixed_effects(consistency_df)
        print_consistency_results(consistency_results, num_runs)
    else:
        print("No consistency data found for analysis.")

    if f1_df.empty and consistency_df.empty:
        print("No DROP data found. Please check:")
        print(f"- Model base name: {model_base}")
        print(f"- Expected directory structure: src/eval/drop-results/chat/{model_base}-run{{1..{num_runs}}}/")
        print("- original/ and generated/ subdirectories with .json result files")
        print("- Files should contain bundle results with F1 scores")
        sys.exit(1)


if __name__ == "__main__":
    main()
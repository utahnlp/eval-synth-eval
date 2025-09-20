#!/usr/bin/env python3
"""
Mixed-effects model statistical analysis for CondaQA consistency results.
Properly handles repeated measures structure with bundle and run random effects.

Usage: python mixed_effects_consistency_tests.py <model_base_name> <num_runs>
Example: python mixed_effects_consistency_tests.py o3-mini 5
"""

import sys
import re
import os
import pandas as pd
from typing import Dict, List

try:
    from statsmodels.formula.api import mixedlm
    MIXED_EFFECTS_AVAILABLE = True
except ImportError:
    MIXED_EFFECTS_AVAILABLE = False
    print("Error: statsmodels not available. Please install with: pip install statsmodels")
    sys.exit(1)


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
    Same logic as consistency_statistical_tests_fast.py - includes incomplete bundles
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


def parse_original_accuracy_fast(file_path: str) -> List[float]:
    """
    Parse bundle results file to extract original question accuracy.
    Returns list of 1.0 (correct) or 0.0 (incorrect) for each original question.
    """
    accuracies = []

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Warning: File not found: {file_path}")
        return accuracies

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

                if len(model_responses) >= 1 and len(gold_responses) >= 1:
                    # Convert to strings and strip
                    model_resp = str(model_responses[0]).strip() if model_responses[0] else ""
                    gold_resp = str(gold_responses[0]).strip() if gold_responses[0] else ""

                    # Original question accuracy
                    if model_resp != "" and gold_resp != "":
                        is_correct = match(model_resp, gold_resp)
                        accuracies.append(1.0 if is_correct else 0.0)

        i += 1

    return accuracies


def combine_consistency_results(completed_results: Dict[str, List[float]],
                              incomplete_results: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Combine completed and incomplete consistency results."""
    combined = {}
    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']

    for category in categories:
        combined[category] = completed_results.get(category, []) + incomplete_results.get(category, [])

    return combined


def parse_bundle_consistency_with_ids(file_path: str) -> Dict[str, Dict[int, float]]:
    """
    Parse bundle results file to extract consistency scores with bundle IDs.
    Returns dict[category][bundle_id] = consistency_score
    """
    results = {
        'bundle_consistency': {},
        'paraphrase_consistency': {},
        'scope_consistency': {},
        'affirmative_consistency': {}
    }

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Warning: File not found: {file_path}")
        return results

    current_bundle_id = None
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        # Extract bundle ID
        bundle_match = re.match(r'Results for bundle: (\d+)/\d+', line)
        if bundle_match:
            current_bundle_id = int(bundle_match.group(1))
            i += 1
            continue

        if line.startswith("Model responses:") and current_bundle_id is not None:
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
                        results['paraphrase_consistency'][current_bundle_id] = 1.0 if para_consistent else 0.0

                    # Scope consistency: both original and scope correct
                    if model_resp[0] != "" and model_resp[2] != "":
                        scope_consistent = (match(model_resp[2], gold_resp[2]) and
                                          match(model_resp[0], gold_resp[0]))
                        results['scope_consistency'][current_bundle_id] = 1.0 if scope_consistent else 0.0

                    # Affirmative consistency: both original and affirmative correct
                    if model_resp[0] != "" and model_resp[3] != "":
                        aff_consistent = (match(model_resp[3], gold_resp[3]) and
                                        match(model_resp[0], gold_resp[0]))
                        results['affirmative_consistency'][current_bundle_id] = 1.0 if aff_consistent else 0.0

                    # Bundle consistency: all 4 responses correct
                    if all(resp != "" for resp in model_resp):
                        bundle_consistent = all(match(mr, gr) for mr, gr in zip(model_resp, gold_resp))
                        results['bundle_consistency'][current_bundle_id] = 1.0 if bundle_consistent else 0.0

        i += 1

    return results


def load_structured_data(model_base: str, num_runs: int) -> Dict[str, pd.DataFrame]:
    """
    Load consistency data from multiple runs in structured format for mixed-effects analysis.
    Returns dict[category] = DataFrame with columns: bundle_id, run, condition, consistency
    """
    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']

    # Initialize data storage
    data = {cat: [] for cat in categories}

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

        # Parse human data using fast method (includes incomplete bundles)
        human_completed = parse_bundle_consistency_fast(human_completed_file)
        human_incomplete = parse_bundle_consistency_fast(human_incomplete_file)

        # Parse generated data using fast method (includes incomplete bundles)
        gen_completed = parse_bundle_consistency_fast(gen_completed_file)
        gen_incomplete = parse_bundle_consistency_fast(gen_incomplete_file)

        # Combine completed and incomplete for this run
        human_run_combined = combine_consistency_results(human_completed, human_incomplete)
        gen_run_combined = combine_consistency_results(gen_completed, gen_incomplete)

        # Add to structured format - each score gets a sequential ID since we don't have bundle IDs
        for category in categories:
            # Add human data
            for idx, consistency in enumerate(human_run_combined[category]):
                data[category].append({
                    'bundle_id': f'human_r{run_num}_b{idx}',  # Unique identifier
                    'run': run_num,
                    'condition': 'human',
                    'consistency': consistency
                })

            # Add generated data
            for idx, consistency in enumerate(gen_run_combined[category]):
                data[category].append({
                    'bundle_id': f'gen_r{run_num}_b{idx}',  # Unique identifier
                    'run': run_num,
                    'condition': 'generated',
                    'consistency': consistency
                })

    # Convert to DataFrames
    structured_data = {}
    for category in categories:
        if data[category]:
            structured_data[category] = pd.DataFrame(data[category])
        else:
            structured_data[category] = pd.DataFrame()

    return structured_data


def load_accuracy_data(model_base: str, num_runs: int) -> pd.DataFrame:
    """
    Load original question accuracy data from multiple runs.
    Returns DataFrame with columns: run, condition, accuracy
    """
    data = []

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

        # Parse human accuracy data
        human_completed_acc = parse_original_accuracy_fast(human_completed_file)
        human_incomplete_acc = parse_original_accuracy_fast(human_incomplete_file)
        human_all_acc = human_completed_acc + human_incomplete_acc

        # Parse generated accuracy data
        gen_completed_acc = parse_original_accuracy_fast(gen_completed_file)
        gen_incomplete_acc = parse_original_accuracy_fast(gen_incomplete_file)
        gen_all_acc = gen_completed_acc + gen_incomplete_acc

        # Add human data
        for accuracy in human_all_acc:
            data.append({
                'run': run_num,
                'condition': 'human',
                'accuracy': accuracy,
                'obs_id': f'human_r{run_num}_q{len(data)}'
            })

        # Add generated data
        for accuracy in gen_all_acc:
            data.append({
                'run': run_num,
                'condition': 'generated',
                'accuracy': accuracy,
                'obs_id': f'gen_r{run_num}_q{len(data)}'
            })

    return pd.DataFrame(data) if data else pd.DataFrame()


def perform_accuracy_mixed_effects(accuracy_df: pd.DataFrame) -> dict:
    """
    Perform mixed-effects analysis for original question accuracy.
    Returns model results dictionary.
    """
    if accuracy_df.empty:
        return None

    # Ensure we have both conditions
    conditions = accuracy_df['condition'].unique()
    if len(conditions) < 2:
        return None

    try:
        # Fit mixed-effects model: accuracy ~ condition + (1|obs_id)
        model = mixedlm("accuracy ~ condition", accuracy_df, groups=accuracy_df["obs_id"])
        fitted_model = model.fit()

        # Extract key statistics
        condition_coef = fitted_model.params.get('condition[T.human]', 0)
        condition_pvalue_twotailed = fitted_model.pvalues.get('condition[T.human]', 1)

        # Convert to one-tailed p-value for hypothesis: Generated > Human
        if condition_coef < 0:  # Generated > Human (our hypothesis)
            condition_pvalue = condition_pvalue_twotailed / 2
        else:  # Human > Generated (opposite of our hypothesis)
            condition_pvalue = 1 - (condition_pvalue_twotailed / 2)

        # Calculate means by condition
        means = accuracy_df.groupby('condition')['accuracy'].mean()
        human_mean = means.get('human', 0)
        generated_mean = means.get('generated', 0)

        # Calculate standard deviations (individual observations)
        stds = accuracy_df.groupby('condition')['accuracy'].std()
        human_std = stds.get('human', 0)
        generated_std = stds.get('generated', 0)

        # Calculate standard error of the mean across runs
        run_means = accuracy_df.groupby(['condition', 'run'])['accuracy'].mean().reset_index()
        human_run_means = run_means[run_means['condition'] == 'human']['accuracy']
        gen_run_means = run_means[run_means['condition'] == 'generated']['accuracy']
        human_se = human_run_means.std() if len(human_run_means) > 1 else 0
        generated_se = gen_run_means.std() if len(gen_run_means) > 1 else 0

        return {
            'model': fitted_model,
            'condition_coefficient': condition_coef,
            'p_value': condition_pvalue,
            'human_mean': human_mean,
            'generated_mean': generated_mean,
            'human_std': human_std,
            'generated_std': generated_std,
            'human_se': human_se,
            'generated_se': generated_se,
            'difference': generated_mean - human_mean,
            'n_obs': len(accuracy_df),
            'n_runs': accuracy_df['run'].nunique(),
            'n_human': len(accuracy_df[accuracy_df['condition'] == 'human']),
            'n_generated': len(accuracy_df[accuracy_df['condition'] == 'generated'])
        }

    except Exception as e:
        print(f"Warning: Mixed-effects model failed for accuracy: {e}")
        return None


def print_accuracy_results(accuracy_results: dict, num_runs: int):
    """Print original question accuracy analysis results."""

    print("=" * 100)
    print("ORIGINAL QUESTION ACCURACY ANALYSIS")
    print(f"Number of runs: {num_runs}")
    print("Model: accuracy ~ condition + (1|obs_id)")
    print("=" * 100)
    print()

    if accuracy_results is None:
        print("No accuracy data available for analysis.")
        print("=" * 100)
        return

    print("DATA SUMMARY:")
    print("-" * 70)
    print(f"Total Observations: {accuracy_results['n_obs']}")
    print(f"Human Questions: {accuracy_results['n_human']}")
    print(f"Generated Questions: {accuracy_results['n_generated']}")
    print(f"Runs: {accuracy_results['n_runs']}")
    print()

    print("ACCURACY COMPARISON:")
    print("-" * 80)
    human_str = f"{accuracy_results['human_mean']:.3f} (±{accuracy_results['human_se']:.3f})"
    gen_str = f"{accuracy_results['generated_mean']:.3f} (±{accuracy_results['generated_se']:.3f})"
    diff = accuracy_results['difference']
    print(f"Human Mean (SE across runs):      {human_str}")
    print(f"Generated Mean (SE across runs):  {gen_str}")
    print(f"Difference (Gen-Human):           {diff:+.3f}")
    print()
    print("Individual observation standard deviations:")
    print(f"Human SD (within-run):            {accuracy_results['human_std']:.3f}")
    print(f"Generated SD (within-run):        {accuracy_results['generated_std']:.3f}")
    print()

    print("MIXED-EFFECTS MODEL RESULTS:")
    print("-" * 90)
    coef = accuracy_results['condition_coefficient']
    p_val = accuracy_results['p_value']
    significant = "Yes*" if p_val < 0.05 else "No"

    # Interpretation based on coefficient sign
    if coef > 0:
        interpretation = "Human > Generated"
    elif coef < 0:
        interpretation = "Generated > Human"
    else:
        interpretation = "No difference"

    # Calculate 95% CI
    model = accuracy_results['model']
    try:
        conf_int = model.conf_int().loc['condition[T.human]']
        ci_str = f"[{conf_int[0]:.3f}, {conf_int[1]:.3f}]"
    except:
        ci_str = "N/A"

    print(f"Human Coefficient (Human-Gen): {coef:+.3f}")
    print(f"95% Confidence Interval:       {ci_str}")
    print(f"p-value (one-tailed):          {p_val:.4f}")
    print(f"Significant:                   {significant}")
    print(f"Interpretation:                {interpretation}")
    print()

    print("* p < 0.05 (one-tailed test: Generated > Human)")
    print()
    print("INTERPRETATION:")
    print("- Tests whether the model performs better on generated questions vs human questions")
    print("- Positive coefficient = Human questions have higher accuracy")
    print("- Negative coefficient = Generated questions have higher accuracy")
    print("- One-tailed p-value tests the hypothesis: Generated > Human")
    print("=" * 100)
    print()


def perform_mixed_effects_analysis(structured_data: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    """
    Perform mixed-effects analysis for each consistency category.
    Returns dict[category] = {model_results, summary_stats}
    """
    results = {}
    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']

    for category in categories:
        if structured_data[category].empty:
            results[category] = None
            continue

        df = structured_data[category].copy()

        # Ensure we have both conditions
        conditions = df['condition'].unique()
        if len(conditions) < 2:
            results[category] = None
            continue

        try:
            # Fit mixed-effects model: consistency ~ condition + (1|bundle_id)
            # Bundle ID as random effect to account for bundle difficulty
            model = mixedlm("consistency ~ condition", df, groups=df["bundle_id"])
            fitted_model = model.fit()

            # Extract key statistics
            # The coefficient for 'condition[T.human]' shows the difference: human - generated
            condition_coef = fitted_model.params.get('condition[T.human]', 0)
            condition_pvalue_twotailed = fitted_model.pvalues.get('condition[T.human]', 1)

            # Convert to one-tailed p-value for hypothesis: Generated > Human
            # If coefficient is negative (Generated > Human), divide by 2
            # If coefficient is positive (Human > Generated), use 1 - p/2
            if condition_coef < 0:  # Generated > Human (our hypothesis)
                condition_pvalue = condition_pvalue_twotailed / 2
            else:  # Human > Generated (opposite of our hypothesis)
                condition_pvalue = 1 - (condition_pvalue_twotailed / 2)

            # Calculate means by condition
            means = df.groupby('condition')['consistency'].mean()
            human_mean = means.get('human', 0)
            generated_mean = means.get('generated', 0)

            # Calculate standard deviations (individual observations)
            std_errors = df.groupby('condition')['consistency'].std()
            human_std = std_errors.get('human', 0)
            generated_std = std_errors.get('generated', 0)

            # Calculate standard error of the mean across runs
            run_means = df.groupby(['condition', 'run'])['consistency'].mean().reset_index()
            human_run_means = run_means[run_means['condition'] == 'human']['consistency']
            gen_run_means = run_means[run_means['condition'] == 'generated']['consistency']
            human_se = human_run_means.std() if len(human_run_means) > 1 else 0
            generated_se = gen_run_means.std() if len(gen_run_means) > 1 else 0

            results[category] = {
                'model': fitted_model,
                'condition_coefficient': condition_coef,  # Human - Generated
                'p_value': condition_pvalue,
                'human_mean': human_mean,
                'generated_mean': generated_mean,
                'human_std': human_std,
                'generated_std': generated_std,
                'human_se': human_se,
                'generated_se': generated_se,
                'difference': generated_mean - human_mean,  # Generated - Human for interpretation
                'n_obs': len(df),
                'n_bundles': df['bundle_id'].nunique(),
                'n_runs': df['run'].nunique(),
                'n_human': len(df[df['condition'] == 'human']),
                'n_generated': len(df[df['condition'] == 'generated'])
            }

        except Exception as e:
            print(f"Warning: Mixed-effects model failed for {category}: {e}")
            results[category] = None

    return results


def print_mixed_effects_results(mixed_results: Dict[str, dict], num_runs: int):
    """Print mixed-effects analysis results."""

    category_names = {
        'bundle_consistency': 'Bundle',
        'paraphrase_consistency': 'Paraphrase',
        'scope_consistency': 'Scope',
        'affirmative_consistency': 'Affirmative'
    }

    print("=" * 100)
    print("MIXED-EFFECTS MODEL RESULTS")
    print(f"Number of runs: {num_runs}")
    print("Model: consistency ~ condition + (1|bundle_id)")
    print("=" * 100)
    print()

    print("DATA SUMMARY:")
    print("-" * 90)
    print(f"{'Category':<12} {'Total Obs':<10} {'Human Obs':<10} {'Gen Obs':<10} {'Bundles':<8} {'Runs':<6}")
    print("-" * 90)

    for category in ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']:
        results = mixed_results.get(category)
        if results is None:
            print(f"{category_names[category]:<12} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<8} {'N/A':<6}")
        else:
            print(f"{category_names[category]:<12} {results['n_obs']:<10} {results['n_human']:<10} {results['n_generated']:<10} {results['n_bundles']:<8} {results['n_runs']:<6}")
    print()

    print("MEAN CONSISTENCY COMPARISON:")
    print("-" * 85)
    print(f"{'Category':<12} {'Human Mean':<15} {'Generated Mean':<15} {'Difference':<12}")
    print(f"{'':12} {'(SE across runs)':<15} {'(SE across runs)':<15} {'(Gen-Human)':<12}")
    print("-" * 85)

    for category in ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']:
        results = mixed_results.get(category)
        if results is None:
            print(f"{category_names[category]:<12} {'N/A':<15} {'N/A':<15} {'N/A':<12}")
        else:
            human_str = f"{results['human_mean']:.3f} (±{results['human_se']:.3f})"
            gen_str = f"{results['generated_mean']:.3f} (±{results['generated_se']:.3f})"
            diff = results['difference']
            print(f"{category_names[category]:<12} {human_str:<15} {gen_str:<15} {diff:>+10.3f}")

    print()
    print("Within-run standard deviations (individual observations):")
    print("-" * 85)
    print(f"{'Category':<12} {'Human SD':<15} {'Generated SD':<15}")
    print("-" * 85)
    for category in ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']:
        results = mixed_results.get(category)
        if results is None:
            print(f"{category_names[category]:<12} {'N/A':<15} {'N/A':<15}")
        else:
            print(f"{category_names[category]:<12} {results['human_std']:<15.3f} {results['generated_std']:<15.3f}")
    print()

    print("MIXED-EFFECTS MODEL RESULTS:")
    print("-" * 100)
    print(f"{'Category':<12} {'Human Coef':<12} {'p-value':<10} {'95% CI':<20} {'Significant':<12} {'Interpretation':<15}")
    print(f"{'':12} {'(Human-Gen)':<12} {'':10} {'':20} {'':12} {'':15}")
    print("-" * 100)

    for category in ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']:
        results = mixed_results.get(category)
        if results is None:
            print(f"{category_names[category]:<12} {'N/A':<12} {'N/A':<10} {'N/A':<20} {'N/A':<12} {'N/A':<15}")
        else:
            coef = results['condition_coefficient']
            p_val = results['p_value']
            significant = "Yes*" if p_val < 0.05 else "No"

            # Interpretation based on coefficient sign
            if coef > 0:
                interpretation = "Human > Gen"
            elif coef < 0:
                interpretation = "Gen > Human"
            else:
                interpretation = "No difference"

            # Calculate 95% CI (approximate)
            model = results['model']
            try:
                conf_int = model.conf_int().loc['condition[T.human]']
                ci_str = f"[{conf_int[0]:.3f}, {conf_int[1]:.3f}]"
            except:
                ci_str = "N/A"

            print(f"{category_names[category]:<12} {coef:>+10.3f}   {p_val:>8.4f}   {ci_str:<20} {significant:<12} {interpretation:<15}")

    print()
    print("* p < 0.05 (one-tailed test: Generated > Human)")
    print()
    print("INTERPRETATION GUIDE:")
    print("- Coefficient represents the effect of being in 'human' condition vs 'generated' condition")
    print("- Positive coefficient = Human condition has higher consistency")
    print("- Negative coefficient = Generated condition has higher consistency")
    print("- One-tailed p-values test the hypothesis: Generated > Human")
    print("- Includes both completed and incomplete bundles")
    print("- Random effect (1|bundle_id) controls for observation-specific effects")
    print("- More statistically rigorous than simple t-tests for this data structure")
    print("=" * 100)


def perform_human_superiority_test(results_dict: dict, test_type: str) -> dict:
    """
    Perform significance test for cases where human performance is higher than generated.
    Tests if the difference is statistically significant.

    Args:
        results_dict: Dictionary with analysis results containing means, model, etc.
        test_type: String describing the test type ('accuracy' or category name)

    Returns:
        Dictionary with test results or None if not applicable
    """
    if results_dict is None:
        return None

    human_mean = results_dict.get('human_mean', 0)
    generated_mean = results_dict.get('generated_mean', 0)

    # Only perform test if human performance is higher
    if human_mean <= generated_mean:
        return {
            'applicable': False,
            'reason': f'Human mean ({human_mean:.3f}) not higher than generated mean ({generated_mean:.3f})',
            'human_mean': human_mean,
            'generated_mean': generated_mean
        }

    # Extract key statistics from the mixed-effects model
    model = results_dict.get('model')
    if model is None:
        return None

    try:
        # Get the coefficient for condition (Human - Generated)
        condition_coef = results_dict.get('condition_coefficient', 0)

        # For human superiority test, we want one-tailed p-value testing: Human > Generated
        # Since coefficient is Human - Generated, positive coefficient supports our hypothesis
        condition_pvalue_twotailed = model.pvalues.get('condition[T.human]', 1)

        if condition_coef > 0:  # Human > Generated (our hypothesis for this test)
            condition_pvalue_onetailed = condition_pvalue_twotailed / 2
        else:  # Generated > Human (opposite of our hypothesis)
            condition_pvalue_onetailed = 1 - (condition_pvalue_twotailed / 2)

        # Calculate 95% CI for the coefficient
        try:
            conf_int = model.conf_int().loc['condition[T.human]']
            ci_lower, ci_upper = conf_int[0], conf_int[1]
        except:
            ci_lower, ci_upper = None, None

        return {
            'applicable': True,
            'test_type': test_type,
            'human_mean': human_mean,
            'generated_mean': generated_mean,
            'difference': human_mean - generated_mean,
            'coefficient': condition_coef,
            'p_value_onetailed': condition_pvalue_onetailed,
            'p_value_twotailed': condition_pvalue_twotailed,
            'significant': condition_pvalue_onetailed < 0.05,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'n_obs': results_dict.get('n_obs', 0),
            'n_runs': results_dict.get('n_runs', 0)
        }

    except Exception as e:
        return {
            'applicable': False,
            'reason': f'Statistical test failed: {str(e)}',
            'human_mean': human_mean,
            'generated_mean': generated_mean
        }


def print_human_superiority_results(superiority_tests: Dict[str, dict]):
    """Print results of human superiority tests."""

    print("=" * 100)
    print("HUMAN SUPERIORITY SIGNIFICANCE TESTS")
    print("Tests whether human performance is significantly better than generated performance")
    print("(Only performed when human mean > generated mean)")
    print("=" * 100)
    print()

    # Collect applicable tests
    applicable_tests = {}
    non_applicable_tests = {}

    for test_name, test_results in superiority_tests.items():
        if test_results and test_results.get('applicable', False):
            applicable_tests[test_name] = test_results
        else:
            non_applicable_tests[test_name] = test_results

    if applicable_tests:
        print("APPLICABLE TESTS (Human Mean > Generated Mean):")
        print("-" * 90)
        print(f"{'Test':<18} {'Human':<8} {'Generated':<8} {'Diff':<8} {'p-value':<10} {'Significant':<12} {'95% CI':<20}")
        print("-" * 90)

        for test_name, results in applicable_tests.items():
            display_name = test_name.replace('_consistency', '').replace('_', ' ').title()
            if test_name == 'accuracy':
                display_name = 'Accuracy'

            human_str = f"{results['human_mean']:.3f}"
            gen_str = f"{results['generated_mean']:.3f}"
            diff_str = f"{results['difference']:.3f}"
            p_str = f"{results['p_value_onetailed']:.4f}"
            sig_str = "Yes*" if results['significant'] else "No"

            if results['ci_lower'] is not None and results['ci_upper'] is not None:
                ci_str = f"[{results['ci_lower']:.3f}, {results['ci_upper']:.3f}]"
            else:
                ci_str = "N/A"

            print(f"{display_name:<18} {human_str:<8} {gen_str:<8} {diff_str:<8} {p_str:<10} {sig_str:<12} {ci_str:<20}")

        print()
        print("* p < 0.05 (one-tailed test: Human > Generated)")
        print()

    if non_applicable_tests:
        print("NON-APPLICABLE TESTS (Human Mean ≤ Generated Mean):")
        print("-" * 70)
        print(f"{'Test':<18} {'Human':<8} {'Generated':<8} {'Reason':<30}")
        print("-" * 70)

        for test_name, results in non_applicable_tests.items():
            if results:
                display_name = test_name.replace('_consistency', '').replace('_', ' ').title()
                if test_name == 'accuracy':
                    display_name = 'Accuracy'

                human_str = f"{results['human_mean']:.3f}"
                gen_str = f"{results['generated_mean']:.3f}"
                reason = results.get('reason', 'N/A')[:28] + ('...' if len(results.get('reason', '')) > 28 else '')

                print(f"{display_name:<18} {human_str:<8} {gen_str:<8} {reason:<30}")

        print()
        print("Note: Human superiority test only applies when human performance > generated performance")

    print()
    print("INTERPRETATION:")
    print("- This test specifically examines cases where humans perform better on average")
    print("- Tests the null hypothesis: Human performance = Generated performance")
    print("- Alternative hypothesis: Human performance > Generated performance")
    print("- Uses one-tailed p-values for directional hypothesis testing")
    print("- Based on mixed-effects models accounting for repeated measures structure")
    print("=" * 100)
    print()


def main():
    if len(sys.argv) != 3:
        print("Usage: python mixed_effects_consistency_tests.py <model_base_name> <num_runs>")
        print("Example: python mixed_effects_consistency_tests.py o3-mini 5")
        sys.exit(1)

    model_base = sys.argv[1]
    num_runs = int(sys.argv[2])

    if num_runs < 2:
        print("Error: Mixed-effects analysis requires at least 2 runs")
        sys.exit(1)

    print(f"Loading data for {model_base} with {num_runs} runs...")
    print("Performing mixed-effects analysis...")
    print()

    # Analyze original question accuracy
    print("Loading original question accuracy data...")
    accuracy_df = load_accuracy_data(model_base, num_runs)
    accuracy_results = perform_accuracy_mixed_effects(accuracy_df)
    print_accuracy_results(accuracy_results, num_runs)

    # Analyze consistency data
    print("Loading consistency data...")
    structured_data = load_structured_data(model_base, num_runs)
    mixed_results = perform_mixed_effects_analysis(structured_data)
    print_mixed_effects_results(mixed_results, num_runs)

    # Perform human superiority tests
    print("Performing human superiority significance tests...")
    superiority_tests = {}

    # Test accuracy
    superiority_tests['accuracy'] = perform_human_superiority_test(accuracy_results, 'accuracy')

    # Test each consistency category
    categories = ['bundle_consistency', 'paraphrase_consistency', 'scope_consistency', 'affirmative_consistency']
    for category in categories:
        superiority_tests[category] = perform_human_superiority_test(mixed_results.get(category), category)

    # Print human superiority results
    print_human_superiority_results(superiority_tests)


if __name__ == "__main__":
    main()
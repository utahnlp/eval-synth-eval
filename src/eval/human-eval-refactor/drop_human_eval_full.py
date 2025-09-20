#!/usr/bin/env python3
"""
DROP Human Evaluation - Full Analysis Pipeline

This script runs the complete DROP human evaluation analysis pipeline:
1. Extracts annotator preferences from survey data
2. Analyzes validity comparisons between human assessor and annotators
3. Analyzes preference comparisons between generated and original content

Author: Generated for DROP evaluation
"""

import os
import sys
import time
from datetime import datetime

# Add the current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from read_drop_human_preferences import read_drop_human_preferences
from drop_human_validity import calculate_validity_statistics, print_validity_report, load_personal_validity_assessments
from drop_preferences import calculate_preference_statistics, print_preference_report


def print_section_header(title, section_num=None):
    """Print a formatted section header"""
    print("\n" + "="*100)
    if section_num:
        print(f"SECTION {section_num}: {title}")
    else:
        print(title)
    print("="*100)
    print()


def print_subsection_header(title):
    """Print a formatted subsection header"""
    print("\n" + "-"*80)
    print(title)
    print("-"*80)
    print()


def print_step_info(step_description):
    """Print step information with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {step_description}")


def main():
    """Run the complete DROP human evaluation analysis"""

    # Parse command-line arguments
    import argparse
    parser = argparse.ArgumentParser(description='DROP Human Evaluation - Complete Analysis Pipeline')
    parser.add_argument('--detailed-csvs', action='store_true',
                       help='Generate detailed agreement/disagreement CSV files')
    args = parser.parse_args()

    print_section_header("DROP HUMAN EVALUATION - COMPLETE ANALYSIS PIPELINE")

    print("This script performs a comprehensive analysis of DROP human evaluation data.")
    print("The analysis includes:")
    print("  1. Extraction of annotator preferences from survey responses")
    print("  2. Validity comparison analysis between human assessor and annotators")
    print("  3. Preference analysis comparing generated vs original content")
    print()

    # Define file paths
    csv_file = os.getcwd() + "/data/human_evals/drop_human_pref_final.csv"
    choices_file = os.getcwd() + "/data/human_evals/DROP-choices.json"
    drop_data_file = os.getcwd() + "/data/gen_datasets_drop/generated_compositional_human.csv"
    validity_file = os.getcwd() + "/data/human_evals/my_validity_drop.json"
    q_validity_file = os.getcwd() + "/data/human_evals/drop_questions_full_evaluated.csv"

    # Output files
    preferences_output = os.getcwd() + "/data/human_evals_refactor/drop_annotator_preferences.csv"
    validity_output = os.getcwd() + "/data/human_evals_refactor/drop_validity_analysis.csv"

    # Verify input files exist
    input_files = {
        "Survey responses CSV": csv_file,
        "DROP choices JSON": choices_file,
        "DROP data CSV": drop_data_file,
        "Personal validity JSON": validity_file,
        "Question validity CSV": q_validity_file
    }

    print_step_info("Verifying input files...")
    missing_files = []
    for name, path in input_files.items():
        if os.path.exists(path):
            print(f"  ✓ {name}: {os.path.basename(path)}")
        else:
            print(f"  ✗ {name}: {os.path.basename(path)} (MISSING)")
            missing_files.append(name)

    if missing_files:
        print(f"\nERROR: Missing required input files: {', '.join(missing_files)}")
        print("Please ensure all input files are present before running the analysis.")
        return 1

    print("\nAll input files found. Proceeding with analysis...")
    time.sleep(2)


    # =========================================================================
    # SECTION 1: PREFERENCE EXTRACTION
    # =========================================================================

    print_section_header("ANNOTATOR PREFERENCE EXTRACTION", 1)

    print("This section extracts annotator preferences and validity assessments from the survey data.")
    print("It processes the raw CSV responses and maps them to specific bundles with preference")
    print("and validity judgments for questions and compositional edits.")
    print()

    print_step_info("Extracting annotator preferences from survey responses...")
    try:
        output_data = read_drop_human_preferences(csv_file, choices_file, drop_data_file, preferences_output)
        print(f"Successfully extracted preferences for {len(output_data)} bundles")
        print(f"Output saved to: {preferences_output}")
    except Exception as e:
        print(f"ERROR extracting preferences: {e}")
        return 1

    print_subsection_header("PREFERENCE EXTRACTION SUMMARY")
    print(f"Total bundles processed: {len(output_data)}")
    print(f"Output file: {os.path.basename(preferences_output)}")
    print("Each bundle contains:")
    print("  - Bundle number and passage text")
    print("  - Annotator preferences (gen/og/tie-as-good/tie-as-bad) for questions and compositional edits")
    print("  - Annotator validity assessments (Y/N) for generated and original content")


    # =========================================================================
    # SECTION 2: VALIDITY ANALYSIS
    # =========================================================================

    print_section_header("VALIDITY COMPARISON ANALYSIS", 2)

    print("This section compares validity assessments between the human assessor (you) and")
    print("the annotators for both generated and original content across questions and")
    print("compositional edits. It calculates agreement rates and validity percentages.")
    print()

    print_step_info("Calculating validity statistics...")
    try:
        validity_df, validity_statistics, completed_bundles, duplicates = calculate_validity_statistics(
            preferences_output, validity_file, q_validity_file, choices_file,
            csv_file, drop_data_file, validity_output, generate_detailed_csvs=args.detailed_csvs
        )
        print(f"Successfully calculated validity statistics for {len(validity_df)} entries")
        print(f"Detailed data saved to: {validity_output}")
    except Exception as e:
        print(f"ERROR calculating validity statistics: {e}")
        return 1

    print_subsection_header("VALIDITY ANALYSIS RESULTS")
    my_validity = load_personal_validity_assessments(validity_file, q_validity_file, choices_file)
    print_validity_report(validity_statistics, completed_bundles, duplicates, my_validity)


    # =========================================================================
    # SECTION 3: PREFERENCE ANALYSIS
    # =========================================================================

    print_section_header("PREFERENCE COMPARISON ANALYSIS", 3)

    print("This section analyzes annotator preferences comparing generated vs original content.")
    print("It shows overall preference patterns and focuses on cases where both assessors")
    print("agree that the generated content is valid.")
    print()

    print_step_info("Calculating preference statistics...")
    try:
        preference_stats, mutual_valid_stats, total_entries = calculate_preference_statistics(
            preferences_output, validity_file, q_validity_file, choices_file
        )
        print(f"Successfully calculated preference statistics for {total_entries} entries")
    except Exception as e:
        print(f"ERROR calculating preference statistics: {e}")
        return 1

    print_subsection_header("PREFERENCE ANALYSIS RESULTS")
    print_preference_report(preference_stats, mutual_valid_stats, total_entries)


    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================

    print_section_header("ANALYSIS COMPLETE - SUMMARY")

    print("The complete DROP human evaluation analysis has finished successfully!")
    print()
    print("GENERATED OUTPUT FILES:")
    print(f"  1. Annotator Preferences:     {os.path.basename(preferences_output)}")
    print(f"  2. Validity Analysis:         {os.path.basename(validity_output)}")
    print()
    print("KEY FINDINGS SUMMARY:")

    # Calculate some key summary statistics
    avg_my_valid = sum(stats['my_valid_percentage'] for stats in validity_statistics.values()) / len(validity_statistics)
    avg_ann_gen_valid = sum(stats['annotator_gen_valid_percentage'] for stats in validity_statistics.values()) / len(validity_statistics)
    avg_agreement = sum(stats['mutual_agreement_percentage'] for stats in validity_statistics.values()) / len(validity_statistics)

    avg_gen_pref = sum(preference_stats[cat]['gen'] for cat in preference_stats.keys()) / (len(preference_stats) * total_entries) * 100
    avg_og_pref = sum(preference_stats[cat]['og'] for cat in preference_stats.keys()) / (len(preference_stats) * total_entries) * 100

    print(f"  • Human assessor validity rate (generated content):    {avg_my_valid:.1f}%")
    print(f"  • Annotator validity rate (generated content):        {avg_ann_gen_valid:.1f}%")
    print(f"  • Mutual agreement rate on validity:                  {avg_agreement:.1f}%")
    print(f"  • Annotator preference for generated content:         {avg_gen_pref:.1f}%")
    print(f"  • Annotator preference for original content:          {avg_og_pref:.1f}%")
    print()
    print("BUNDLE INFORMATION:")
    print(f"  • Total completed bundles:                            {len(completed_bundles)}")
    print(f"  • Total duplicate bundles:                            {len(duplicates)}")
    if duplicates:
        print(f"  • Duplicate bundle numbers:                           {sorted(duplicates.keys())}")
    print()
    print("Analysis completed at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
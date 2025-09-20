import pandas as pd
import json
import os
import csv


def load_personal_validity_assessments(validity_file, q_validity_file, choices_file):
    """Load personal validity assessments from JSON and CSV files"""
    
    # Load compositional edit validities
    with open(validity_file, "r") as f:
        validity_dict = json.load(f)
    
    my_validity = {}
    for bundle_num, item in validity_dict.items():
        my_validity[str(int(bundle_num))] = {}
        my_validity[str(int(bundle_num))]["compositional"] = "Y" if item["GEN Edit"] == "y" else "N"
    
    # Load question validities
    with open(choices_file, "r") as f:
        choices = json.load(f)
    
    q_validity = pd.read_csv(q_validity_file)
    
    for i, row in q_validity.iterrows():
        bundle_key = f"Bundle {i+1}"
        if choices.get(bundle_key) is None:
            continue
        choice_data = choices[bundle_key]
        
        if choice_data["First Question"]["Type"] == "GEN":
            gen_question = choice_data["First Question"]["Question"]
        elif choice_data["First Question"]["Type"] == "OG":
            gen_question = choice_data["Second Question"]["Question"]
        
        if gen_question == row["Generated Question"]:
            if my_validity.get(str(i+1)) is None:
                my_validity[str(i+1)] = {}
            if row["Validity"].lower() == "y":
                my_validity[str(i+1)]["question"] = "Y"
            elif row["Validity"].lower() == "n":
                my_validity[str(i+1)]["question"] = "N"
    
    return my_validity


def load_completed_bundles_with_duplicates(csv_file):
    """Load completed bundles including duplicates from the CSV file"""
    completed_bundles = {}
    duplicates = {}
    
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for x, row in enumerate(reader):
            if x == 0:
                bundle_finder = row
                continue
            elif x == 1:
                questions = row
                continue
            elif x == 2:
                continue
            else:
                i = 0
                while i < len(row):
                    if row[i] != "" and questions[i].startswith("Which question is better according to the definition?"):
                        bundle = row[i:i+5]
                        bundle_questions = questions[i:i+5]
                        bundle_start = bundle_finder[i]
                        question_labels = bundle_finder[i:i+5]
                        bundle_num = (int)(((int)(bundle_start.strip("Q"))- 4)/9+1)
                        
                        if bundle_num in completed_bundles:
                            duplicates[bundle_num] = {
                                "q_labels": question_labels, 
                                "answers": bundle, 
                                "questions": bundle_questions
                            }
                        else:
                            completed_bundles[bundle_num] = {
                                "q_labels": question_labels, 
                                "answers": bundle, 
                                "questions": bundle_questions
                            }
                        i += 5
                    else:
                        i += 1
    
    return completed_bundles, duplicates


def process_duplicates_to_annotator_format(duplicates, choices, drop_data):
    """Convert duplicate bundle data to the same format as annotator preferences"""
    from read_drop_human_preferences import _get_preference, _get_validity
    
    duplicate_entries = []
    
    for bundle_num, bundle in duplicates.items():
        if f"Bundle {bundle_num}" not in choices:
            continue
            
        choice_data = choices[f"Bundle {bundle_num}"]
        answers = bundle["answers"]
        questions = bundle["questions"]
        
        # Get passage text
        bundle_passage = drop_data.iloc[bundle_num-1]['Original Passage']
        
        # Initialize data structure
        bundle_data = {
            "bundle_number": bundle_num,
            "bundle_passage": bundle_passage,
            "question_annotator_preference": None,
            "question_annotator_gen_validity": None,
            "question_annotator_og_validity": None,
            "compositional_annotator_preference": None,
            "compositional_annotator_gen_validity": None,
            "compositional_annotator_og_validity": None
        }
        
        # Process each question-answer pair
        for i, question in enumerate(questions):
            if question.startswith("Which question is better according to the definition?"):
                bundle_data["question_annotator_preference"] = _get_preference(
                    choice_data, answers[i], "question"
                )
            
            elif question.startswith("Are either of the questions invalid according to the definition?"):
                gen_valid, og_valid = _get_validity(choice_data, answers[i], "question")
                bundle_data["question_annotator_gen_validity"] = gen_valid
                bundle_data["question_annotator_og_validity"] = og_valid
            
            elif question.startswith("Which compositional edit is better according to the definition?"):
                bundle_data["compositional_annotator_preference"] = _get_preference(
                    choice_data, answers[i], "compositional"
                )
            
            elif question.startswith("Are either of the compositional edits invalid according to the definition?"):
                gen_valid, og_valid = _get_validity(choice_data, answers[i], "compositional")
                bundle_data["compositional_annotator_gen_validity"] = gen_valid
                bundle_data["compositional_annotator_og_validity"] = og_valid
        
        duplicate_entries.append(bundle_data)
    
    return duplicate_entries


def generate_detailed_agreement_csvs(validity_df, choices, drop_data, q_validity_data, output_dir):
    """Generate detailed CSV files for agreement and disagreement cases"""

    categories = {
        'question': {
            'my_validity_col': 'my_question_validity',
            'ann_gen_validity_col': 'annotator_question_gen_validity'
        },
        'compositional': {
            'my_validity_col': 'my_compositional_validity',
            'ann_gen_validity_col': 'annotator_compositional_gen_validity'
        }
    }

    for category, config in categories.items():
        my_col = config['my_validity_col']
        ann_col = config['ann_gen_validity_col']

        agree_cases = []
        disagree_cases = []

        for _, row in validity_df.iterrows():
            bundle_num = row['bundle_number']
            my_validity = row[my_col]
            ann_validity = row[ann_col]

            # Skip if either assessment is missing
            if pd.isna(my_validity) or pd.isna(ann_validity) or my_validity == "N/A":
                continue

            # Extract base bundle number for duplicates
            if '_dup' in str(bundle_num):
                base_bundle_num = int(str(bundle_num).replace('_dup', ''))
            else:
                base_bundle_num = int(bundle_num)

            # Get the bundle data
            choice_key = f"Bundle {base_bundle_num}"
            if choice_key not in choices:
                continue

            choice_data = choices[choice_key]

            if category == 'question':
                # For questions, find the right row by matching generated question text
                q_row = None
                # Find generated question from choices
                if choice_data["First Question"]["Type"] == "GEN":
                    gen_question = choice_data["First Question"]["Question"]
                    generated_content = choice_data["First Question"]["Question"]
                    original_content = choice_data["Second Question"]["Question"]
                else:
                    gen_question = choice_data["Second Question"]["Question"]
                    generated_content = choice_data["Second Question"]["Question"]
                    original_content = choice_data["First Question"]["Question"]

                # Find matching row in q_validity_data by generated question
                for _, q_val_row in q_validity_data.iterrows():
                    if q_val_row["Generated Question"] == gen_question:
                        q_row = q_val_row
                        break

                if q_row is None:
                    continue

                original_passage = q_row['Original Passage']
                original_question = "N/A"  # Not available in question validity data
            else:  # compositional
                # For compositional edits, use the DROP compositional data
                try:
                    drop_row = drop_data.iloc[base_bundle_num-1]
                    original_passage = drop_row['Original Passage']
                    original_question = drop_row['Original Question']
                    # Find generated compositional edit
                    if choice_data["First Edit"]["Type"] == "GEN":
                        generated_content = choice_data["First Edit"]["Question"]
                        original_content = choice_data["Second Edit"]["Question"]
                    else:
                        generated_content = choice_data["Second Edit"]["Question"]
                        original_content = choice_data["First Edit"]["Question"]
                except (IndexError, KeyError):
                    continue

            case_data = {
                'bundle_number': bundle_num,
                'original_passage': original_passage,
                'original_question': original_question,
                'original_content': original_content,
                'generated_content': generated_content,
                'my_validity': my_validity,
                'annotator_validity': ann_validity
            }

            # Determine agreement/disagreement
            if my_validity == ann_validity:
                agree_cases.append(case_data)
            else:
                disagree_cases.append(case_data)

        # Write agreement cases
        if agree_cases:
            agree_df = pd.DataFrame(agree_cases)
            agree_file = os.path.join(output_dir, f"drop_{category}_agreement.csv")
            agree_df.to_csv(agree_file, index=False)
            print(f"Generated {category} agreement cases: {agree_file} ({len(agree_cases)} cases)")

        # Write disagreement cases
        if disagree_cases:
            disagree_df = pd.DataFrame(disagree_cases)
            disagree_file = os.path.join(output_dir, f"drop_{category}_disagreement.csv")
            disagree_df.to_csv(disagree_file, index=False)
            print(f"Generated {category} disagreement cases: {disagree_file} ({len(disagree_cases)} cases)")


def calculate_validity_statistics(annotator_csv_file, validity_file, q_validity_file, choices_file, raw_csv_file, drop_data_file, output_csv_file, generate_detailed_csvs=False):
    """Calculate validity statistics comparing personal and annotator assessments"""
    
    annotator_data = pd.read_csv(annotator_csv_file)
    my_validity = load_personal_validity_assessments(validity_file, q_validity_file, choices_file)
    completed_bundles, duplicates = load_completed_bundles_with_duplicates(raw_csv_file)
    
    # Load additional data needed for processing duplicates
    with open(choices_file, "r") as f:
        choices = json.load(f)
    drop_data = pd.read_csv(drop_data_file)
    
    # Process duplicates into the same format as annotator data
    duplicate_entries = process_duplicates_to_annotator_format(duplicates, choices, drop_data)
    
    validity_data = []
    
    # Process original annotator data
    for _, ann_row in annotator_data.iterrows():
        bundle_num = ann_row['bundle_number']
        
        # Get personal validity assessments for this bundle
        personal_assessments = my_validity.get(str(bundle_num), {})
        
        validity_entry = {
            'bundle_number': bundle_num,
            
            'my_question_validity': personal_assessments.get("question", "N/A"),
            'annotator_question_gen_validity': ann_row['question_annotator_gen_validity'],
            'annotator_question_og_validity': ann_row['question_annotator_og_validity'],
            
            'my_compositional_validity': personal_assessments.get("compositional", "N/A"),
            'annotator_compositional_gen_validity': ann_row['compositional_annotator_gen_validity'],
            'annotator_compositional_og_validity': ann_row['compositional_annotator_og_validity'],
        }
        
        validity_data.append(validity_entry)
    
    # Process duplicate entries
    for dup_entry in duplicate_entries:
        bundle_num = dup_entry['bundle_number']
        
        # Get personal validity assessments for this bundle
        personal_assessments = my_validity.get(str(bundle_num), {})
        
        validity_entry = {
            'bundle_number': f"{bundle_num}_dup",  # Mark as duplicate
            
            'my_question_validity': personal_assessments.get("question", "N/A"),
            'annotator_question_gen_validity': dup_entry['question_annotator_gen_validity'],
            'annotator_question_og_validity': dup_entry['question_annotator_og_validity'],
            
            'my_compositional_validity': personal_assessments.get("compositional", "N/A"),
            'annotator_compositional_gen_validity': dup_entry['compositional_annotator_gen_validity'],
            'annotator_compositional_og_validity': dup_entry['compositional_annotator_og_validity'],
        }
        
        validity_data.append(validity_entry)
    
    validity_df = pd.DataFrame(validity_data)
    validity_df.to_csv(output_csv_file, index=False)

    # Generate detailed agreement/disagreement CSVs if requested
    if generate_detailed_csvs:
        output_dir = os.path.dirname(output_csv_file)
        print("\nGenerating detailed agreement/disagreement CSV files...")
        # Load question validity data for proper question context
        q_validity_data = pd.read_csv(q_validity_file)
        generate_detailed_agreement_csvs(validity_df, choices, drop_data, q_validity_data, output_dir)

    return validity_df, calculate_statistics(validity_df), completed_bundles, duplicates


def calculate_statistics(validity_df):
    """Calculate validity statistics and agreement rates"""
    categories = ['question', 'compositional']
    statistics = {}
    
    for category in categories:
        my_col = f'my_{category}_validity'
        ann_gen_col = f'annotator_{category}_gen_validity'
        ann_og_col = f'annotator_{category}_og_validity'
        
        # Filter to include only entries where we have both annotator data and personal assessments
        category_entries = validity_df[
            (validity_df[ann_gen_col].notna()) &
            (validity_df[my_col] != "N/A") &
            (validity_df[my_col].notna())
        ]
        
        valid_personal_entries = category_entries  # Already filtered for non-N/A
        
        category_count = len(category_entries)
        valid_personal_count = len(valid_personal_entries)
        
        if category_count == 0:
            statistics[category] = {
                'my_valid_count': 0,
                'my_valid_percentage': 0.0,
                'annotator_gen_valid_count': 0,
                'annotator_gen_valid_percentage': 0.0,
                'annotator_og_valid_count': 0,
                'annotator_og_valid_percentage': 0.0,
                'mutual_agreement_count': 0,
                'mutual_agreement_percentage': 0.0,
                'both_valid_count': 0,
                'both_valid_percentage': 0.0,
                'both_invalid_count': 0,
                'both_invalid_percentage': 0.0,
                'total_entries': 0
            }
            continue
        
        # Personal validity calculations
        my_valid = (valid_personal_entries[my_col] == 'Y').sum()
        my_valid_pct = (my_valid / valid_personal_count) * 100 if valid_personal_count > 0 else 0
        
        # Annotator validity calculations for this category
        ann_gen_valid = (category_entries[ann_gen_col] == 'Y').sum()
        ann_gen_valid_pct = (ann_gen_valid / category_count) * 100
        
        ann_og_valid = (category_entries[ann_og_col] == 'Y').sum()
        ann_og_valid_pct = (ann_og_valid / category_count) * 100
        
        # Agreement calculations only for entries where both have assessments
        both_agree_gen_valid = ((valid_personal_entries[my_col] == 'Y') & (valid_personal_entries[ann_gen_col] == 'Y')).sum()
        both_agree_gen_invalid = ((valid_personal_entries[my_col] == 'N') & (valid_personal_entries[ann_gen_col] == 'N')).sum()
        total_agreement = both_agree_gen_valid + both_agree_gen_invalid
        agreement_pct = (total_agreement / valid_personal_count) * 100 if valid_personal_count > 0 else 0
        
        both_valid_pct = (both_agree_gen_valid / valid_personal_count) * 100 if valid_personal_count > 0 else 0
        both_invalid_pct = (both_agree_gen_invalid / valid_personal_count) * 100 if valid_personal_count > 0 else 0
        
        statistics[category] = {
            'my_valid_count': my_valid,
            'my_valid_percentage': round(my_valid_pct, 2),
            'annotator_gen_valid_count': ann_gen_valid,
            'annotator_gen_valid_percentage': round(ann_gen_valid_pct, 2),
            'annotator_og_valid_count': ann_og_valid,
            'annotator_og_valid_percentage': round(ann_og_valid_pct, 2),
            'mutual_agreement_count': total_agreement,
            'mutual_agreement_percentage': round(agreement_pct, 2),
            'both_valid_count': both_agree_gen_valid,
            'both_valid_percentage': round(both_valid_pct, 2),
            'both_invalid_count': both_agree_gen_invalid,
            'both_invalid_percentage': round(both_invalid_pct, 2),
            'total_entries': category_count
        }
    
    return statistics


def print_validity_report(statistics, completed_bundles, duplicates, my_validity):
    """Print formatted validity analysis report"""
    print("=" * 80)
    print("DROP HUMAN VALIDITY ANALYSIS REPORT")
    print("=" * 80)
    print()
    
    # Print bundle information
    print(f"BUNDLE INFORMATION:")
    print(f"  Completed bundles: {len(completed_bundles)}")
    print(f"  Duplicate bundles: {len(duplicates)}")
    if duplicates:
        print(f"  Duplicate bundle numbers: {sorted(duplicates.keys())}")
    print()
    
    # Print personal validity counts
    q_valid_count = sum(1 for bundle_num in completed_bundles if my_validity.get(str(bundle_num), {}).get("question") == "Y")
    q_invalid_count = sum(1 for bundle_num in completed_bundles if my_validity.get(str(bundle_num), {}).get("question") == "N")
    
    comp_valid_count = sum(1 for bundle_num in completed_bundles if my_validity.get(str(bundle_num), {}).get("compositional") == "Y")
    comp_invalid_count = sum(1 for bundle_num in completed_bundles if my_validity.get(str(bundle_num), {}).get("compositional") == "N")
    
    # Add duplicates to counts
    for bundle_num in duplicates:
        if my_validity.get(str(bundle_num), {}).get("question") == "Y":
            q_valid_count += 1
        elif my_validity.get(str(bundle_num), {}).get("question") == "N":
            q_invalid_count += 1
            
        if my_validity.get(str(bundle_num), {}).get("compositional") == "Y":
            comp_valid_count += 1
        elif my_validity.get(str(bundle_num), {}).get("compositional") == "N":
            comp_invalid_count += 1
    
    print(f"MY OVERALL VALIDITY STATS:")
    print(f"  Question Validity: Valid - {q_valid_count}, Invalid - {q_invalid_count}")
    print(f"  Compositional Validity: Valid - {comp_valid_count}, Invalid - {comp_invalid_count}")
    print()
    
    categories_display = {
        'question': 'QUESTIONS',
        'compositional': 'COMPOSITIONAL EDITS'
    }
    
    for category, display_name in categories_display.items():
        stats = statistics[category]
        print(f"{display_name}")
        print("-" * len(display_name))
        print(f"Total entries analyzed: {stats['total_entries']}")
        print()
        print("VALIDITY ASSESSMENTS:")
        print(f"  My assessment - Generated valid:    {stats['my_valid_count']}/{stats['total_entries']} ({stats['my_valid_percentage']}%)")
        print(f"  Annotator assessment - Generated valid: {stats['annotator_gen_valid_count']}/{stats['total_entries']} ({stats['annotator_gen_valid_percentage']}%)")
        print(f"  Annotator assessment - OG valid:        {stats['annotator_og_valid_count']}/{stats['total_entries']} ({stats['annotator_og_valid_percentage']}%)")
        print()
        print("AGREEMENT ANALYSIS:")
        print(f"  Mutual agreement (both assess generated same way): {stats['mutual_agreement_count']}/{stats['total_entries']} ({stats['mutual_agreement_percentage']}%)")
        print(f"    - Both consider generated valid:   {stats['both_valid_count']}/{stats['total_entries']} ({stats['both_valid_percentage']}%)")
        print(f"    - Both consider generated invalid: {stats['both_invalid_count']}/{stats['total_entries']} ({stats['both_invalid_percentage']}%)")
        print()
        print()
    
    print("=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print()
    
    avg_my_valid = sum(stats['my_valid_percentage'] for stats in statistics.values()) / len(statistics)
    avg_ann_gen_valid = sum(stats['annotator_gen_valid_percentage'] for stats in statistics.values()) / len(statistics)
    avg_ann_og_valid = sum(stats['annotator_og_valid_percentage'] for stats in statistics.values()) / len(statistics)
    avg_agreement = sum(stats['mutual_agreement_percentage'] for stats in statistics.values()) / len(statistics)
    
    print(f"Average validity rate - My assessments (generated):      {avg_my_valid:.2f}%")
    print(f"Average validity rate - Annotator assessments (generated): {avg_ann_gen_valid:.2f}%")
    print(f"Average validity rate - Annotator assessments (OG):        {avg_ann_og_valid:.2f}%")
    print(f"Average mutual agreement rate:                             {avg_agreement:.2f}%")
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='DROP Human Validity Analysis')
    parser.add_argument('--detailed-csvs', action='store_true',
                       help='Generate detailed agreement/disagreement CSV files')
    args = parser.parse_args()

    annotator_csv = os.getcwd() + "/data/human_evals_refactor/drop_annotator_preferences.csv"
    validity_file = os.getcwd() + "/data/human_evals/my_validity_drop.json"
    q_validity_file = os.getcwd() + "/data/human_evals/drop_questions_full_evaluated.csv"
    choices_file = os.getcwd() + "/data/human_evals/DROP-choices.json"
    raw_csv_file = os.getcwd() + "/data/human_evals/drop_human_pref_final.csv"
    drop_data_file = os.getcwd() + "/data/gen_datasets_drop/generated_compositional_human.csv"
    output_csv = os.getcwd() + "/data/human_evals_refactor/drop_validity_analysis.csv"

    validity_df, statistics, completed_bundles, duplicates = calculate_validity_statistics(
        annotator_csv, validity_file, q_validity_file, choices_file, raw_csv_file, drop_data_file, output_csv,
        generate_detailed_csvs=args.detailed_csvs
    )

    my_validity = load_personal_validity_assessments(validity_file, q_validity_file, choices_file)

    print_validity_report(statistics, completed_bundles, duplicates, my_validity)

    print(f"Detailed validity data saved to: {output_csv}")
    print(f"Total entries in analysis (including duplicates): {len(validity_df)}")
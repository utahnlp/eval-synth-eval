import csv
import pandas as pd
import jsonlines
import re
import os


def replace_negation_sentence(original_passage, original_sentence, paraphrased_sentence):
    pattern = re.escape(original_sentence)
    revised_passage = re.sub(pattern, paraphrased_sentence, original_passage, flags=re.IGNORECASE)
    return revised_passage


def read_data(filename, og_file):
    data = []
    with jsonlines.open(og_file) as reader:
        for instance in reader:
            data.append(instance)

    og_data = pd.DataFrame(data)
    og_no_edit = og_data[og_data['PassageEditID']==0]
    og_para = og_data[og_data["PassageEditID"] == 1]
    og_scope = og_data[og_data["PassageEditID"] == 2]
    og_affirm= og_data[og_data["PassageEditID"] == 3]

    og_no_edit = og_no_edit.groupby('original passage').apply(lambda x: x.sample(1, random_state=42)).reset_index(drop=True)
    og_para = og_para.groupby('original passage').apply(lambda x: x.sample(1, random_state=42)).reset_index(drop=True)
    og_scope = og_scope.groupby('original passage').apply(lambda x: x.sample(1, random_state=42)).reset_index(drop=True)
    og_affirm = og_affirm.groupby('original passage').apply(lambda x: x.sample(1, random_state=42)).reset_index(drop=True)

    common_passages = set(og_no_edit["original passage"])& set(og_para["original passage"]) &set(og_scope["original passage"]) & set(og_affirm["original passage"])

    og_para = og_para[og_para['original passage'].isin(common_passages)]
    og_scope = og_scope[og_scope['original passage'].isin(common_passages)]
    og_affirm = og_affirm[og_affirm['original passage'].isin(common_passages)]
    og_no_edit = og_no_edit[og_no_edit['original passage'].isin(common_passages)]

    questions = pd.read_excel(filename, sheet_name = "Generated Questions Full")
    paras = pd.read_excel(filename, sheet_name = "Full Paraphrase #2")
    affirms = pd.read_excel(filename, sheet_name = "Affirmative Re-Run Full Eval")
    scopes = pd.read_excel(filename, sheet_name = "Scope Evals #2")
    paras["para_validity"] = paras["Valid?"]
    paras = paras.drop(columns=['Negation', "Valid?", "Explanation"])
    paras["original passage"] = paras["Input Passage"]
    paras["gen_q"] = questions["Generated Question"]
    paras["q_validity"] = questions["Valid"]
    paras["gen_scope"] = scopes["Scope Edit (Run #9 Prompt)"]
    paras["scope_validity"] = scopes["Valid?"]
    paras["gen_affirm"] = affirms["Affirmative Edit"]
    paras["affirm_validity"] = affirms["Valid"]
    paras["gen_para"] = paras["Paraphrase Edit"]
    paras = paras.dropna()  
    for index, rown in paras.iterrows():
        paras.at[index, 'original passage'] = paras.at[index, 'original passage'].strip('\n') 

    paras = paras[paras["original passage"].isin(common_passages)]

    paras["og_para"] = og_para["sentence1"]
    paras["og_scope"] = og_scope["sentence1"]
    paras["og_affirm"] = og_affirm["sentence1"]
    paras["og_q"] = og_no_edit["sentence2"]
    paras["og_sentence"] = og_no_edit["original sentence"]
    paras["og_cue"] = og_no_edit["original cue"]
    paras = paras.drop(columns = ["Paraphrase Edit", "Input Passage"]) 

    for index, row in paras.iterrows():
        paras.at[index,'og_para'] = og_para.loc[og_para["original passage"] == paras.at[index, "original passage"], "sentence1"].values[0]
        paras.at[index,'og_scope'] = og_scope.loc[og_scope["original passage"] == paras.at[index, "original passage"], "sentence1"].values[0]
        paras.at[index,'og_affirm'] = og_affirm.loc[og_affirm["original passage"] == paras.at[index, "original passage"], "sentence1"].values[0]
        paras.at[index,'og_q'] = og_no_edit.loc[og_no_edit["original passage"] == paras.at[index, "original passage"], "sentence2"].values[0]
        paras.at[index,'og_sentence'] = og_no_edit.loc[og_no_edit["original passage"] == paras.at[index, "original passage"], "original sentence"].values[0]
        paras.at[index,'og_cue'] = og_no_edit.loc[og_no_edit["original passage"] == paras.at[index, "original passage"], "original cue"].values[0]

    for index, row in paras.iterrows():
        paras.at[index, 'gen_para'] = replace_negation_sentence(paras.at[index, "original passage"], paras.at[index, "og_sentence"], paras.at[index, "gen_para"])

    return paras


def generate_detailed_agreement_csvs(validity_df, dataset, output_dir):
    """Generate detailed CSV files for agreement and disagreement cases"""

    categories = {
        'question': {
            'my_validity_col': 'my_question_validity',
            'ann_gen_validity_col': 'annotator_question_gen_validity',
            'original_col': 'og_q',
            'generated_col': 'gen_q'
        },
        'paraphrase': {
            'my_validity_col': 'my_paraphrase_validity',
            'ann_gen_validity_col': 'annotator_paraphrase_gen_validity',
            'original_col': 'og_para',
            'generated_col': 'gen_para'
        },
        'scope': {
            'my_validity_col': 'my_scope_validity',
            'ann_gen_validity_col': 'annotator_scope_gen_validity',
            'original_col': 'og_scope',
            'generated_col': 'gen_scope'
        },
        'affirmative': {
            'my_validity_col': 'my_affirmative_validity',
            'ann_gen_validity_col': 'annotator_affirmative_gen_validity',
            'original_col': 'og_affirm',
            'generated_col': 'gen_affirm'
        }
    }

    # Create dataset lookup by bundle number
    dataset_lookup = {}
    for _, row in validity_df.iterrows():
        bundle_num = row['bundle_number']
        bundle_passage = row.get('bundle_passage', '')
        for dataset_idx, dataset_row in dataset.iterrows():
            if dataset_row['original passage'].strip() == bundle_passage.strip():
                dataset_lookup[bundle_num] = dataset_row
                break

    for category, config in categories.items():
        my_col = config['my_validity_col']
        ann_col = config['ann_gen_validity_col']
        orig_col = config['original_col']
        gen_col = config['generated_col']

        agree_cases = []
        disagree_cases = []

        for _, row in validity_df.iterrows():
            bundle_num = row['bundle_number']
            my_validity = row[my_col]
            ann_validity = row[ann_col]

            # Skip if either assessment is missing
            if pd.isna(my_validity) or pd.isna(ann_validity):
                continue

            dataset_row = dataset_lookup.get(bundle_num)
            if dataset_row is None:
                continue

            # Get the original passage and content
            original_passage = dataset_row['original passage']
            if category == 'question':
                original_content = dataset_row[orig_col]
                generated_content = dataset_row[gen_col]
            else:
                # For edits, we need to show the edited passage
                original_content = original_passage  # Original passage
                if orig_col in dataset_row:
                    # Use the human edit if available
                    generated_content = replace_negation_sentence(
                        original_passage,
                        dataset_row['og_sentence'],
                        dataset_row[gen_col]
                    )
                else:
                    generated_content = dataset_row[gen_col]

            case_data = {
                'bundle_number': bundle_num,
                'original_passage': original_passage,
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
            agree_file = os.path.join(output_dir, f"condaqa_{category}_agreement.csv")
            agree_df.to_csv(agree_file, index=False)
            print(f"Generated {category} agreement cases: {agree_file} ({len(agree_cases)} cases)")

        # Write disagreement cases
        if disagree_cases:
            disagree_df = pd.DataFrame(disagree_cases)
            disagree_file = os.path.join(output_dir, f"condaqa_{category}_disagreement.csv")
            disagree_df.to_csv(disagree_file, index=False)
            print(f"Generated {category} disagreement cases: {disagree_file} ({len(disagree_cases)} cases)")


def calculate_validity_statistics(annotator_csv_file, dataset_file, og_file, output_csv_file, generate_detailed_csvs=False):
    dataset = read_data(dataset_file, og_file)
    
    annotator_data = pd.read_csv(annotator_csv_file)
    
    validity_data = []
    
    for index, ann_row in annotator_data.iterrows():
        bundle_num = ann_row['bundle_number']
        
        if index >= len(dataset):
            continue
            
        for index, dataset_row in dataset.iterrows():
            if dataset_row['original passage'] == ann_row['bundle_passage']:
                break
        else:
            raise ValueError(f"No matching passage found in dataset for bundle {bundle_num}. Bundle passage: '{ann_row['bundle_passage'][:100]}...')")
        
        validity_entry = {
            'bundle_number': bundle_num,
            'bundle_passage': ann_row['bundle_passage'],

            'my_paraphrase_validity': dataset_row['para_validity'],
            'annotator_paraphrase_gen_validity': ann_row['paraphrase_annotator_gen_validity'],
            'annotator_paraphrase_human_validity': ann_row['paraphrase_annotator_human_validity'],

            'my_scope_validity': dataset_row['scope_validity'],
            'annotator_scope_gen_validity': ann_row['scope_annotator_gen_validity'],
            'annotator_scope_human_validity': ann_row['scope_annotator_human_validity'],

            'my_affirmative_validity': dataset_row['affirm_validity'],
            'annotator_affirmative_gen_validity': ann_row['affirmative_annotator_gen_validity'],
            'annotator_affirmative_human_validity': ann_row['affirmative_annotator_human_validity'],

            'my_question_validity': dataset_row['q_validity'],
            'annotator_question_gen_validity': ann_row['question_annotator_gen_validity'],
            'annotator_question_human_validity': ann_row['question_annotator_human_validity'],
        }
        
        validity_data.append(validity_entry)
    
    validity_df = pd.DataFrame(validity_data)

    validity_df.to_csv(output_csv_file, index=False)

    # Generate detailed agreement/disagreement CSVs if requested
    if generate_detailed_csvs:
        output_dir = os.path.dirname(output_csv_file)
        print("\nGenerating detailed agreement/disagreement CSV files...")
        generate_detailed_agreement_csvs(validity_df, dataset, output_dir)

    return validity_df, calculate_statistics(validity_df)


def calculate_statistics(validity_df):
    categories = ['paraphrase', 'scope', 'affirmative', 'question']
    statistics = {}
    
    total_entries = len(validity_df)
    
    for category in categories:
        my_col = f'my_{category}_validity'
        ann_gen_col = f'annotator_{category}_gen_validity'
        ann_human_col = f'annotator_{category}_human_validity'
        
        my_valid = (validity_df[my_col] == 'Y').sum()
        my_valid_pct = (my_valid / total_entries) * 100
        
        ann_gen_valid = (validity_df[ann_gen_col] == 'Y').sum()
        ann_gen_valid_pct = (ann_gen_valid / total_entries) * 100
        
        ann_human_valid = (validity_df[ann_human_col] == 'Y').sum()
        ann_human_valid_pct = (ann_human_valid / total_entries) * 100
        
        both_agree_gen_valid = ((validity_df[my_col] == 'Y') & (validity_df[ann_gen_col] == 'Y')).sum()
        both_agree_gen_invalid = ((validity_df[my_col] == 'N') & (validity_df[ann_gen_col] == 'N')).sum()
        total_agreement = both_agree_gen_valid + both_agree_gen_invalid
        agreement_pct = (total_agreement / total_entries) * 100
        
        both_valid_pct = (both_agree_gen_valid / total_entries) * 100
        both_invalid_pct = (both_agree_gen_invalid / total_entries) * 100
        
        statistics[category] = {
            'my_valid_count': my_valid,
            'my_valid_percentage': round(my_valid_pct, 2),
            'annotator_gen_valid_count': ann_gen_valid,
            'annotator_gen_valid_percentage': round(ann_gen_valid_pct, 2),
            'annotator_human_valid_count': ann_human_valid,
            'annotator_human_valid_percentage': round(ann_human_valid_pct, 2),
            'mutual_agreement_count': total_agreement,
            'mutual_agreement_percentage': round(agreement_pct, 2),
            'both_valid_count': both_agree_gen_valid,
            'both_valid_percentage': round(both_valid_pct, 2),
            'both_invalid_count': both_agree_gen_invalid,
            'both_invalid_percentage': round(both_invalid_pct, 2),
            'total_entries': total_entries
        }
    
    return statistics


def print_validity_report(statistics):
    print("=" * 80)
    print("CONDAQA HUMAN VALIDITY ANALYSIS REPORT")
    print("=" * 80)
    print()
    
    categories_display = {
        'paraphrase': 'PARAPHRASE EDITS',
        'scope': 'SCOPE EDITS', 
        'affirmative': 'AFFIRMATIVE EDITS',
        'question': 'QUESTIONS'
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
        print(f"  Annotator assessment - Human valid:     {stats['annotator_human_valid_count']}/{stats['total_entries']} ({stats['annotator_human_valid_percentage']}%)")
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
    avg_ann_human_valid = sum(stats['annotator_human_valid_percentage'] for stats in statistics.values()) / len(statistics)
    avg_agreement = sum(stats['mutual_agreement_percentage'] for stats in statistics.values()) / len(statistics)
    
    print(f"Average validity rate - My assessments (generated):      {avg_my_valid:.2f}%")
    print(f"Average validity rate - Annotator assessments (generated): {avg_ann_gen_valid:.2f}%")
    print(f"Average validity rate - Annotator assessments (human):     {avg_ann_human_valid:.2f}%")
    print(f"Average mutual agreement rate:                             {avg_agreement:.2f}%")
    print()


if __name__ == "__main__":
    import os
    import argparse

    parser = argparse.ArgumentParser(description='CondaQA Human Validity Analysis')
    parser.add_argument('--detailed-csvs', action='store_true',
                       help='Generate detailed agreement/disagreement CSV files')
    args = parser.parse_args()

    annotator_csv = os.getcwd() + "/data/human_evals_refactor/condaqa_annotator_preferences.csv"
    dataset_file = os.getcwd() + "/data/condaqa_gens.xlsx"
    og_file = os.getcwd() + "/data/full/condaqa_dev.json"
    output_csv = os.getcwd() + "/data/human_evals_refactor/condaqa_validity_analysis.csv"

    validity_df, statistics = calculate_validity_statistics(
        annotator_csv, dataset_file, og_file, output_csv,
        generate_detailed_csvs=args.detailed_csvs
    )

    print_validity_report(statistics)
    
    print(f"Detailed validity data saved to: {output_csv}")
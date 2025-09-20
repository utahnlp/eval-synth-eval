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


def calculate_preference_statistics(annotator_csv_file, dataset_file, og_file):
    dataset = read_data(dataset_file, og_file)
    annotator_data = pd.read_csv(annotator_csv_file)
    
    preference_stats = {
        'paraphrase': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0},
        'scope': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0},
        'affirmative': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0},
        'question': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0}
    }
    
    mutual_valid_stats = {
        'paraphrase': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0, 'total_mutual_valid': 0},
        'scope': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0, 'total_mutual_valid': 0},
        'affirmative': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0, 'total_mutual_valid': 0},
        'question': {'gen': 0, 'human': 0, 'tie_good': 0, 'tie_bad': 0, 'total_mutual_valid': 0}
    }
    
    total_entries = len(annotator_data)
    
    for _, ann_row in annotator_data.iterrows():
        bundle_num = ann_row['bundle_number']
        
        for index, dataset_row in dataset.iterrows():
            if dataset_row['original passage'] == ann_row['bundle_passage']:
                break
        else:
            raise ValueError(f"No matching passage found in dataset for bundle {bundle_num}. Bundle passage: '{ann_row['bundle_passage'][:100]}...'")
        
        categories = [
            ('paraphrase', 'paraphrase_annotator_preference', 'paraphrase_annotator_gen_validity', 'para_validity'),
            ('scope', 'scope_annotator_preference', 'scope_annotator_gen_validity', 'scope_validity'),
            ('affirmative', 'affirmative_annotator_preference', 'affirmative_annotator_gen_validity', 'affirm_validity'),
            ('question', 'question_annotator_preference', 'question_annotator_gen_validity', 'q_validity')
        ]
        
        for cat_name, pref_col, ann_gen_valid_col, my_valid_col in categories:
            preference = ann_row[pref_col]
            ann_gen_valid = ann_row[ann_gen_valid_col]
            my_gen_valid = dataset_row[my_valid_col]
            
            if preference == 'gen':
                preference_stats[cat_name]['gen'] += 1
                if ann_gen_valid == 'Y' and my_gen_valid == 'Y':
                    mutual_valid_stats[cat_name]['gen'] += 1
                    mutual_valid_stats[cat_name]['total_mutual_valid'] += 1
            elif preference == 'og':
                preference_stats[cat_name]['human'] += 1
                if ann_gen_valid == 'Y' and my_gen_valid == 'Y':
                    mutual_valid_stats[cat_name]['human'] += 1
                    mutual_valid_stats[cat_name]['total_mutual_valid'] += 1
            elif preference == 'tie-as-good':
                preference_stats[cat_name]['tie_good'] += 1
                if ann_gen_valid == 'Y' and my_gen_valid == 'Y':
                    mutual_valid_stats[cat_name]['tie_good'] += 1
                    mutual_valid_stats[cat_name]['total_mutual_valid'] += 1
            elif preference == 'tie-as-bad':
                preference_stats[cat_name]['tie_bad'] += 1
                if ann_gen_valid == 'Y' and my_gen_valid == 'Y':
                    mutual_valid_stats[cat_name]['tie_bad'] += 1
                    mutual_valid_stats[cat_name]['total_mutual_valid'] += 1
    
    return preference_stats, mutual_valid_stats, total_entries


def compute_percentages(stats, total):
    gen = stats['gen']
    human = stats['human']
    tie_good = stats['tie_good']
    tie_bad = stats['tie_bad']
    
    if total == 0:
        return {'gen_pct': 0, 'human_pct': 0, 'tie_good_pct': 0, 'tie_bad_pct': 0}
    
    return {
        'gen_pct': round((gen / total) * 100, 2),
        'human_pct': round((human / total) * 100, 2),
        'tie_good_pct': round((tie_good / total) * 100, 2),
        'tie_bad_pct': round((tie_bad / total) * 100, 2),
        'gen_count': gen,
        'human_count': human,
        'tie_good_count': tie_good,
        'tie_bad_count': tie_bad,
        'total': total
    }


def print_preference_report(preference_stats, mutual_valid_stats, total_entries):
    print("=" * 80)
    print("CONDAQA ANNOTATOR PREFERENCES ANALYSIS REPORT")
    print("=" * 80)
    print()
    
    categories_display = {
        'paraphrase': 'PARAPHRASE EDITS',
        'scope': 'SCOPE EDITS', 
        'affirmative': 'AFFIRMATIVE EDITS',
        'question': 'QUESTIONS'
    }
    
    for category, display_name in categories_display.items():
        stats = preference_stats[category]
        mutual_stats = mutual_valid_stats[category]
        
        print(f"{display_name}")
        print("-" * len(display_name))
        print(f"Total entries analyzed: {total_entries}")
        print()
        
        overall_pcts = compute_percentages(stats, total_entries)
        
        print("OVERALL ANNOTATOR PREFERENCES:")
        print(f"  Generated preferred:     {overall_pcts['gen_count']}/{total_entries} ({overall_pcts['gen_pct']}%)")
        print(f"  Human preferred:         {overall_pcts['human_count']}/{total_entries} ({overall_pcts['human_pct']}%)")
        print(f"  Tie (equally good):      {overall_pcts['tie_good_count']}/{total_entries} ({overall_pcts['tie_good_pct']}%)")
        print(f"  Tie (equally bad):       {overall_pcts['tie_bad_count']}/{total_entries} ({overall_pcts['tie_bad_pct']}%)")
        print()
        
        mutual_total = mutual_stats['total_mutual_valid']
        mutual_pcts = compute_percentages(mutual_stats, mutual_total)
        
        print("PREFERENCES WHERE BOTH ASSESSORS AGREE GENERATED IS VALID:")
        print(f"  Cases where both agree generated is valid: {mutual_total}/{total_entries} ({round((mutual_total/total_entries)*100, 2)}%)")
        if mutual_total > 0:
            print(f"    Generated preferred:     {mutual_pcts['gen_count']}/{mutual_total} ({mutual_pcts['gen_pct']}%)")
            print(f"    Human preferred:         {mutual_pcts['human_count']}/{mutual_total} ({mutual_pcts['human_pct']}%)")
            print(f"    Tie (equally good):      {mutual_pcts['tie_good_count']}/{mutual_total} ({mutual_pcts['tie_good_pct']}%)")
            print(f"    Tie (equally bad):       {mutual_pcts['tie_bad_count']}/{mutual_total} ({mutual_pcts['tie_bad_pct']}%)")
        else:
            print("    No cases where both assessors agreed generated is valid")
        print()
        print()
    
    print("=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print()
    
    avg_gen_pref = sum(compute_percentages(preference_stats[cat], total_entries)['gen_pct'] for cat in categories_display.keys()) / len(categories_display)
    avg_human_pref = sum(compute_percentages(preference_stats[cat], total_entries)['human_pct'] for cat in categories_display.keys()) / len(categories_display)
    avg_tie_good = sum(compute_percentages(preference_stats[cat], total_entries)['tie_good_pct'] for cat in categories_display.keys()) / len(categories_display)
    avg_tie_bad = sum(compute_percentages(preference_stats[cat], total_entries)['tie_bad_pct'] for cat in categories_display.keys()) / len(categories_display)
    
    avg_mutual_valid_rate = sum(mutual_valid_stats[cat]['total_mutual_valid'] for cat in categories_display.keys()) / (len(categories_display) * total_entries) * 100
    
    print(f"Average generated preference rate:           {avg_gen_pref:.2f}%")
    print(f"Average human preference rate:               {avg_human_pref:.2f}%")
    print(f"Average tie (equally good) rate:             {avg_tie_good:.2f}%")
    print(f"Average tie (equally bad) rate:              {avg_tie_bad:.2f}%")
    print(f"Average mutual validity agreement rate:      {avg_mutual_valid_rate:.2f}%")
    print()


if __name__ == "__main__":
    annotator_csv = os.getcwd() + "/data/human_evals_refactor/condaqa_annotator_preferences.csv"
    dataset_file = os.getcwd() + "/data/condaqa_gens.xlsx"
    og_file = os.getcwd() + "/data/full/condaqa_dev.json"
    
    preference_stats, mutual_valid_stats, total_entries = calculate_preference_statistics(annotator_csv, dataset_file, og_file)
    
    print_preference_report(preference_stats, mutual_valid_stats, total_entries)
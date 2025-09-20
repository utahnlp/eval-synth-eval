import pandas as pd
import json
import os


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


def calculate_preference_statistics(annotator_csv_file, validity_file, q_validity_file, choices_file):
    """Calculate DROP preference statistics based on annotator data and personal validity assessments"""

    annotator_data = pd.read_csv(annotator_csv_file)
    my_validity = load_personal_validity_assessments(validity_file, q_validity_file, choices_file)

    preference_stats = {
        'question': {'gen': 0, 'og': 0, 'tie_good': 0, 'tie_bad': 0},
        'compositional': {'gen': 0, 'og': 0, 'tie_good': 0, 'tie_bad': 0}
    }

    mutual_valid_stats = {
        'question': {'gen': 0, 'og': 0, 'tie_good': 0, 'tie_bad': 0, 'total_mutual_valid': 0},
        'compositional': {'gen': 0, 'og': 0, 'tie_good': 0, 'tie_bad': 0, 'total_mutual_valid': 0}
    }

    # Include ALL entries (both regular and duplicates) for preference analysis
    # This matches the original logic where both completed_bundles and duplicates are processed
    preference_data = annotator_data
    total_entries = len(preference_data)

    for _, ann_row in preference_data.iterrows():
        bundle_num = ann_row['bundle_number']
        # Extract the base bundle number (remove _dup suffix if present)
        if '_dup' in str(bundle_num):
            bundle_str = str(bundle_num).replace('_dup', '')
        else:
            bundle_str = str(bundle_num)

        # Get personal validity assessments for this bundle
        personal_assessments = my_validity.get(bundle_str, {})

        categories = [
            ('question', 'question_annotator_preference', 'question_annotator_gen_validity', 'question'),
            ('compositional', 'compositional_annotator_preference', 'compositional_annotator_gen_validity', 'compositional')
        ]

        for cat_name, pref_col, ann_gen_valid_col, my_valid_key in categories:
            preference = ann_row[pref_col]
            ann_gen_valid = ann_row[ann_gen_valid_col]
            my_gen_valid = personal_assessments.get(my_valid_key, "N")

            # Skip if we don't have preference data
            if pd.isna(preference) or preference is None:
                continue

            # Count overall preferences
            if preference == 'gen':
                preference_stats[cat_name]['gen'] += 1
                if ann_gen_valid == 'Y' and my_gen_valid == 'Y':
                    mutual_valid_stats[cat_name]['gen'] += 1
                    mutual_valid_stats[cat_name]['total_mutual_valid'] += 1
            elif preference == 'og':
                preference_stats[cat_name]['og'] += 1
                if ann_gen_valid == 'Y' and my_gen_valid == 'Y':
                    mutual_valid_stats[cat_name]['og'] += 1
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
    """Compute percentage breakdown for preference statistics"""
    gen = stats['gen']
    og = stats['og']
    tie_good = stats['tie_good']
    tie_bad = stats['tie_bad']

    if total == 0:
        return {'gen_pct': 0, 'og_pct': 0, 'tie_good_pct': 0, 'tie_bad_pct': 0}

    return {
        'gen_pct': round((gen / total) * 100, 2),
        'og_pct': round((og / total) * 100, 2),
        'tie_good_pct': round((tie_good / total) * 100, 2),
        'tie_bad_pct': round((tie_bad / total) * 100, 2),
        'gen_count': gen,
        'og_count': og,
        'tie_good_count': tie_good,
        'tie_bad_count': tie_bad,
        'total': total
    }


def print_preference_report(preference_stats, mutual_valid_stats, total_entries):
    """Print formatted preference analysis report"""
    print("=" * 80)
    print("DROP ANNOTATOR PREFERENCES ANALYSIS REPORT")
    print("=" * 80)
    print()

    categories_display = {
        'question': 'QUESTIONS',
        'compositional': 'COMPOSITIONAL EDITS'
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
        print(f"  OG preferred:            {overall_pcts['og_count']}/{total_entries} ({overall_pcts['og_pct']}%)")
        print(f"  Tie (equally good):      {overall_pcts['tie_good_count']}/{total_entries} ({overall_pcts['tie_good_pct']}%)")
        print(f"  Tie (equally bad):       {overall_pcts['tie_bad_count']}/{total_entries} ({overall_pcts['tie_bad_pct']}%)")
        print()

        mutual_total = mutual_stats['total_mutual_valid']
        mutual_pcts = compute_percentages(mutual_stats, mutual_total)

        print("PREFERENCES WHERE BOTH ASSESSORS AGREE GENERATED IS VALID:")
        print(f"  Cases where both agree generated is valid: {mutual_total}/{total_entries} ({round((mutual_total/total_entries)*100, 2)}%)")
        if mutual_total > 0:
            print(f"    Generated preferred:     {mutual_pcts['gen_count']}/{mutual_total} ({mutual_pcts['gen_pct']}%)")
            print(f"    OG preferred:            {mutual_pcts['og_count']}/{mutual_total} ({mutual_pcts['og_pct']}%)")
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
    avg_og_pref = sum(compute_percentages(preference_stats[cat], total_entries)['og_pct'] for cat in categories_display.keys()) / len(categories_display)
    avg_tie_good = sum(compute_percentages(preference_stats[cat], total_entries)['tie_good_pct'] for cat in categories_display.keys()) / len(categories_display)
    avg_tie_bad = sum(compute_percentages(preference_stats[cat], total_entries)['tie_bad_pct'] for cat in categories_display.keys()) / len(categories_display)

    avg_mutual_valid_rate = sum(mutual_valid_stats[cat]['total_mutual_valid'] for cat in categories_display.keys()) / (len(categories_display) * total_entries) * 100

    print(f"Average generated preference rate:           {avg_gen_pref:.2f}%")
    print(f"Average OG preference rate:                  {avg_og_pref:.2f}%")
    print(f"Average tie (equally good) rate:             {avg_tie_good:.2f}%")
    print(f"Average tie (equally bad) rate:              {avg_tie_bad:.2f}%")
    print(f"Average mutual validity agreement rate:      {avg_mutual_valid_rate:.2f}%")
    print()


if __name__ == "__main__":
    annotator_csv = os.getcwd() + "/data/human_evals_refactor/drop_annotator_preferences.csv"
    validity_file = os.getcwd() + "/data/human_evals/my_validity_drop.json"
    q_validity_file = os.getcwd() + "/data/human_evals/drop_questions_full_evaluated.csv"
    choices_file = os.getcwd() + "/data/human_evals/DROP-choices.json"

    preference_stats, mutual_valid_stats, total_entries = calculate_preference_statistics(
        annotator_csv, validity_file, q_validity_file, choices_file
    )

    print_preference_report(preference_stats, mutual_valid_stats, total_entries)
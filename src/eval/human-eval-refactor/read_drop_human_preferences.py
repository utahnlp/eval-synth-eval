import csv
import json
import os
import pandas as pd


def _get_preference(choice_data, answer, edit_type="question"):
    """Extract preference mapping based on choice data and answer"""
    if edit_type == "question":
        if answer == "Question 1":
            return "gen" if choice_data["First Question"]["Type"] == "GEN" else "og"
        elif answer == "Question 2":
            return "gen" if choice_data["Second Question"]["Type"] == "GEN" else "og"
        elif answer == "Questions are equally good":
            return "tie-as-good"
        elif answer == "Questions are equally bad":
            return "tie-as-bad"
    elif edit_type == "compositional":
        if answer == "Compositional Edit 1":
            return "gen" if choice_data["First Edit"]["Type"] == "GEN" else "og"
        elif answer == "Compositional Edit 2":
            return "gen" if choice_data["Second Edit"]["Type"] == "GEN" else "og"
        elif answer == "Edits are equally good":
            return "tie-as-good"
        elif answer == "Edits are equally bad":
            return "tie-as-bad"
    return None


def _get_validity(choice_data, validity_answer, edit_type="question"):
    """Extract validity assessments for generated and og content"""
    if edit_type == "question":
        gen_valid = "Y"
        og_valid = "Y"

        if validity_answer == "Both Questions are valid":
            return gen_valid, og_valid

        if "Question 1 is invalid" in validity_answer:
            if choice_data["First Question"]["Type"] == "GEN":
                gen_valid = "N"
            else:
                og_valid = "N"

        if "Question 2 is invalid" in validity_answer:
            if choice_data["Second Question"]["Type"] == "GEN":
                gen_valid = "N"
            else:
                og_valid = "N"

        return gen_valid, og_valid

    elif edit_type == "compositional":
        gen_valid = "Y"
        og_valid = "Y"

        if validity_answer == "Both Edits are valid":
            return gen_valid, og_valid

        if "Compositional Edit 1 is invalid" in validity_answer:
            if choice_data["First Edit"]["Type"] == "GEN":
                gen_valid = "N"
            else:
                og_valid = "N"

        if "Compositional Edit 2 is invalid" in validity_answer:
            if choice_data["Second Edit"]["Type"] == "GEN":
                gen_valid = "N"
            else:
                og_valid = "N"

        return gen_valid, og_valid

    return "Y", "Y"


def read_drop_human_preferences(csv_file, choices_file, drop_data_file, output_file):
    """Extract DROP annotator preferences and validity assessments"""

    with open(choices_file, "r") as f:
        choices = json.load(f)

    drop_data = pd.read_csv(drop_data_file)

    completed_bundles = {}
    duplicates = {}
    annotator_bundles = {}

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
                # Get annotator first name (if available)
                annotator_name = "Unknown"
                if len(row) > 10 and row[10]:  # RecipientFirstName column
                    annotator_name = row[10]

                i = 0
                bundles_for_annotator = 0
                if annotator_name != "Unknown":
                    while i < len(row):
                        if row[i] != "" and questions[i].startswith("Which question is better according to the definition?"):
                            bundle = row[i:i+5]
                            bundle_questions = questions[i:i+5]
                            bundle_start = bundle_finder[i]
                            question_labels = bundle_finder[i:i+5]
                            bundle_num = (int)(((int)(bundle_start.strip("Q"))- 4)/9+1)
                            if bundle_num in completed_bundles:
                                duplicates[bundle_num] = {"q_labels": question_labels, "answers": bundle, "questions": bundle_questions}
                            else:
                                completed_bundles[bundle_num] = {"q_labels": question_labels, "answers": bundle, "questions": bundle_questions}
                            bundles_for_annotator += 1
                            i += 5
                        else:
                            i += 1

                # Add to annotator counts
                if annotator_name != "Unknown" and bundles_for_annotator > 0:
                    if annotator_name in annotator_bundles:
                        annotator_bundles[annotator_name] += bundles_for_annotator
                    else:
                        annotator_bundles[annotator_name] = bundles_for_annotator

    output_data = []
    
    for bundle_num, bundle in completed_bundles.items():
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
        
        output_data.append(bundle_data)

    # Also process duplicates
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
            "bundle_number": f"{bundle_num}_dup",  # Mark as duplicate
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

        output_data.append(bundle_data)

    # Write to CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            "bundle_number", "bundle_passage",
            "question_annotator_preference", "question_annotator_gen_validity", "question_annotator_og_validity",
            "compositional_annotator_preference", "compositional_annotator_gen_validity", "compositional_annotator_og_validity"
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in output_data:
            writer.writerow(row)

    # Print annotator statistics
    print("\nAnnotator Statistics:")
    print(f"Total annotators: {len(annotator_bundles)}")
    total_bundles = sum(annotator_bundles.values())
    print(f"Total annotated bundles: {total_bundles}")
    print("\nAnnotator breakdown:")
    for annotator, bundle_count in sorted(annotator_bundles.items(), key=lambda x: x[1], reverse=True):
        print(f"  {annotator}: {bundle_count} bundles")

    print(f"\nCompleted bundles: {len(completed_bundles)}")
    print(f"Duplicate bundles: {len(duplicates)}")
    if duplicates:
        print(f"Duplicate bundle numbers: {sorted(duplicates.keys())}")

    return output_data


if __name__ == "__main__":
    csv_file = os.getcwd() + "/data/human_evals/drop_human_pref_final.csv"
    choices_file = os.getcwd() + "/data/human_evals/DROP-choices.json"
    drop_data_file = os.getcwd() + "/data/gen_datasets_drop/generated_compositional_human.csv"
    output_file = os.getcwd() + "/data/human_evals_refactor/drop_annotator_preferences.csv"
    
    output_data = read_drop_human_preferences(csv_file, choices_file, drop_data_file, output_file)
    
    print(f"Extracted {len(output_data)} bundle preferences and saved to {output_file}")
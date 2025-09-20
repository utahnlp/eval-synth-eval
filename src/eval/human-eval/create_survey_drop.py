import os
import pandas as pd
import random
import sys
from fuzzywuzzy import fuzz
import json

sys.path.append(os.getcwd())
from src.edit.utils import read_data_drop

def load_template(template_name):
    cur_dir = os.getcwd()
    template_path = os.path.join(cur_dir, "data", "human_eval_templates", template_name)
    with open(template_path, 'r', encoding='utf-8') as f:
        return f.read()

def _get_id_from_bundle(text):
    return int(text.split(" ")[-1])

def generate_questions(passage, original_question, generated_question):
    first_choice = random.randint(0, 1)
    if first_choice == 0:
        question_1 = original_question
        question_2 = generated_question
    else:
        question_1 = generated_question
        question_2 = original_question

    template = load_template("drop_questions.html")
    html_content = template.format(
        passage=passage,
        question_1=question_1,
        question_2=question_2
    )
    return html_content, question_1, question_2


def generate_compositional(passage, original_question, original_comp, generated_comp):
    first_choice = random.randint(0, 1)
    if first_choice == 0:
        edit_1 = original_comp
        edit_2 = generated_comp
    else:
        edit_1 = generated_comp
        edit_2 = original_comp

    template = load_template("drop_compositional.html")
    html_content = template.format(
        passage=passage,
        original_question=original_question,
        edit_1=edit_1,
        edit_2=edit_2
    )
    return html_content, edit_1, edit_2


def read_data(generated_file, original_file):
    compositional = pd.read_excel(generated_file, sheet_name="Generated Human Compositional")
    questions = pd.read_excel(generated_file, sheet_name="Drop Questions Full Eval")
    
    compositional.rename(
        columns={
            "Original Passage": "comp_passage",
            "Original Edit": "comp_og_edit",
            "Compositional Edit": "comp_gen_edit",
            "Original Question": "comp_og_q",
        },
        inplace=True
    )

    questions.rename(
        columns={
            "Original Passage": "qs_passage",
            "Generated Question": "qs_gen_question",
        },
        inplace=True
    )
    questions.dropna(inplace=True, subset=['qs_passage'])

    og_drop_data = read_data_drop(original_file)
    og_qs = []
    for i, row in questions.iterrows():
        passage = row["qs_passage"]
        og_q_len = len(og_qs)
        for og_row in og_drop_data:
            if fuzz.ratio(passage, og_row["passage"]) > 90:
                question_list = []
                for question in og_row["qa_pairs"]:
                    question_list.append(question["question"])
                random.shuffle(question_list)
                og_qs.append(question_list[0])
                break
        if og_q_len == len(og_qs):
            print(f"Passage not found in original data")

    questions["qs_og_question"] = og_qs
    
    # Merge questions and compositional data
    min_rows = min(len(questions), len(compositional))
    questions = questions.iloc[:min_rows]
    compositional = compositional.iloc[:min_rows]
    
    # Create a merged dataframe with all columns
    merged_data = pd.DataFrame()
    merged_data["passage"] = questions["qs_passage"]
    merged_data["og_question"] = questions["qs_og_question"]
    merged_data["gen_question"] = questions["qs_gen_question"]
    merged_data["comp_passage"] = compositional["comp_passage"]
    merged_data["comp_og_q"] = compositional["comp_og_q"]
    merged_data["comp_og_edit"] = compositional["comp_og_edit"]
    merged_data["comp_gen_edit"] = compositional["comp_gen_edit"]

    return merged_data

def main():
    generated_file = os.getcwd() + "/data/drop_dataset/drop_gen_evals_v3.xlsx"
    original_file = os.getcwd() + "/data/drop_dataset/drop_dataset_dev.json"
    survey_data = read_data(generated_file, original_file)

    print(f"Survey data has {len(survey_data)} rows and {len(survey_data.columns)} columns.")
    print(survey_data.head(5))

    survey_file = os.getcwd() + "/data/human_evals/DROP-Survey.json"
    with open(survey_file, "r") as f:
        data = json.load(f)

    bundle_qs = {}
    for bundle in data["SurveyElements"][0]["Payload"]:
        if bundle['Type'] == 'Trash':
            continue
        bundle_qs[bundle["Description"]] = []
        for block in bundle["BlockElements"]:
            if block['Type'] == 'Question':
                bundle_qs[bundle["Description"]].append(block["QuestionID"])
    for key in bundle_qs:
        if key != "Bundle 1" and key.startswith("Bundle"):
            bundle_qs[key] = sorted(bundle_qs[key], key=lambda x: int(x[3:]))

    choice_data = {}
    for bundle in bundle_qs.keys():
        if not bundle.startswith("Bundle"):
            continue
        # if bundle == "Bundle 1" or bundle == 'Trash / Unused Questions':
        #     continue
        # if bundle == 'Trash / Unused Questions':
        #     continue
        id = _get_id_from_bundle(bundle)

        if id <= survey_data.shape[0]:
            row = survey_data.iloc[id-1]
        else:
            continue
    
        original_qs_passage = row["passage"]
        gen_question = row["gen_question"]
        og_question = row["og_question"]
        comp_passage = row["comp_passage"]
        comp_og_q = row["comp_og_q"]
        comp_og_edit = row["comp_og_edit"]
        comp_gen_edit = row["comp_gen_edit"]

        questions = bundle_qs[bundle]
        choices = {}
        for i, element in enumerate(data["SurveyElements"]):
            if element["PrimaryAttribute"] == questions[1]:
                new_question, choice_1, choice_2 = generate_questions(
                    original_qs_passage,
                    og_question,
                    gen_question
                )
                data["SurveyElements"][i]["Payload"]['QuestionText'] = new_question
                if choice_1 == og_question:
                    choices["First Question"] = {'Type': "OG", 'Question': choice_1}
                    choices["Second Question"] = {'Type': "GEN", 'Question': choice_2}
                else:
                    choices["First Question"] = {'Type': "GEN", 'Question': choice_1}
                    choices["Second Question"] = {'Type': "OG", 'Question': choice_2}
            if element["PrimaryAttribute"] == questions[5]:
                new_edit, edit_1, edit_2 = generate_compositional(
                    comp_passage,
                    comp_og_q,
                    comp_og_edit,
                    comp_gen_edit
                )
                data["SurveyElements"][i]["Payload"]['QuestionText'] = new_edit
                if edit_1 == comp_og_edit:
                    choices["First Edit"] = {'Type': "OG", 'Question': edit_1}
                    choices["Second Edit"] = {'Type': "GEN", 'Question': edit_2}
                else:
                    choices["First Edit"] = {'Type': "GEN", 'Question': edit_1}
                    choices["Second Edit"] = {'Type': "OG", 'Question': edit_2}
        choice_data[bundle] = choices

    output_file = os.getcwd() + "/data/human_evals/DROP-Survey-Final.json"
    choice_output = os.getcwd() + "/data/human_evals/DROP-choices.json"

    with open(output_file, "w") as f:
        json.dump(data, f)

    with open(choice_output, "w") as writer:
        json.dump(choice_data, writer)

if __name__ == "__main__":
    main()
import json
import os
import pandas as pd
import jsonlines
import re
import random
cur_dir = os.getcwd()

def load_template(template_name):
    template_path = os.path.join(cur_dir, "data", "human_eval_templates", template_name)
    with open(template_path, 'r', encoding='utf-8') as f:
        return f.read()

def _get_id_from_bundle(text):
    return int(text.split(" ")[-1])

def generate_original_passage(original_passage, sentence, cue):
    new_sentence = sentence.replace(cue,f'''<span style="color: #008d4b ; font-weight: bold; font-style: italic;">{cue}</span>''')
    original_passage = original_passage.replace(sentence, f"<b>{new_sentence}</b>")
    return original_passage

def generate_original_passage_full(original_passage):
    template = load_template("original_passage_full.html")
    return template.format(original_passage=original_passage)

def generate_paraphrase_edits(para_edits, original_passage):
    first_choice = random.randint(0,1)
    para_edit_1 = para_edits[first_choice]
    if first_choice == 1:
        para_edit_2 = para_edits[0]
    else:
        para_edit_2 = para_edits[1]

    template = load_template("paraphrase_edits.html")
    html_content = template.format(
        original_passage=original_passage,
        para_edit_1=para_edit_1,
        para_edit_2=para_edit_2
    )
    return html_content, first_choice

def generate_scope_edits(scope_edits, original_passage):
    first_choice = random.randint(0,1)
    scope_edit_1 = scope_edits[first_choice]
    if first_choice == 1:
        scope_edit_2 = scope_edits[0]
    else:
        scope_edit_2 = scope_edits[1]

    template = load_template("scope_edits.html")
    html_content = template.format(
        original_passage=original_passage,
        scope_edit_1=scope_edit_1,
        scope_edit_2=scope_edit_2
    )
    return html_content, first_choice

def generate_affirmative_edits(aff_edits, original_passage):
    first_choice = random.randint(0,1)
    aff_edit_1 = aff_edits[first_choice]
    if first_choice == 1:
        aff_edit_2 = aff_edits[0]
    else:
        aff_edit_2 = aff_edits[1]

    template = load_template("affirmative_edits.html")
    html_content = template.format(
        original_passage=original_passage,
        aff_edit_1=aff_edit_1,
        aff_edit_2=aff_edit_2
    )
    return html_content, first_choice

def generate_question_edits(first_choice,qs, original_passage):
    q_1 = qs[first_choice]
    if first_choice == 1:
        q_2 = qs[0]
    else:
        q_2 = qs[1]

    template = load_template("question_edits.html")
    html_content = template.format(
        original_passage=original_passage,
        q_1=q_1,
        q_2=q_2
    )
    return html_content

def generate_question_answers(original_passage):
    template = load_template("question_answers.html")
    return template.format(original_passage=original_passage)

def generate_question_1(choice, questions):
    question_1 = questions[choice]
    template = load_template("question_1.html")
    return template.format(question_1=question_1)

def generate_question_2(choice, questions):
    if choice == 1:
        question_2 = questions[0]
    else:
        question_2 = questions[1]
    template = load_template("question_2.html")
    return template.format(question_2=question_2)

def replace_negation_sentence(original_passage, original_sentence, paraphrased_sentence):
    # Find the sentence with the negation cue
    pattern = re.escape(original_sentence)
    
    # Replace it with the paraphrased sentence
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

    paras = paras.drop(columns=['Negation', "Valid?", "Explanation"])
    paras["original passage"] = paras["Input Passage"]
    paras["gen_q"] = questions["Generated Question"]
    paras["gen_scope"] = scopes["Scope Edit (Run #9 Prompt)"]
    paras["gen_affirm"] = affirms["Affirmative Edit"]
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

def main():
    filename = cur_dir + "/data/human_evals/CondaQA-Survey-v6.json"
    condaqa_filename = cur_dir + "/data/condaqa_gens.xlsx"
    og_filename = cur_dir + "/data/full/condaqa_dev.json"
    output_file = cur_dir + "/data/human_evals/CondaQA-Survey-Final.json"
    choice_output = cur_dir + "/data/human_evals/choices-test.json"

    dataset = read_data(condaqa_filename, og_filename)

    with open(filename, "r") as reader:
        data = json.load(reader)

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

        if id <= dataset.shape[0]:
            row = dataset.iloc[id-1]
        else:
            continue

        original_passage = row["original passage"]
        original_sentence = row["og_sentence"]
        cue = row["og_cue"]
        para_edits = [row["og_para"], row["gen_para"]]
        scope_edits = [row["og_scope"], row["gen_scope"]]
        aff_edits = [row["og_affirm"], row["gen_affirm"]]
        qs = [row["og_q"], row["gen_q"]]

        questions = bundle_qs[bundle]
        original_passage = generate_original_passage(original_passage, original_sentence, cue)

        choices = {}
        choices["question"] = random.randint(0,1)
        for i, element in enumerate(data["SurveyElements"]):
            if element["PrimaryAttribute"] == questions[1]:
                new_passage = generate_original_passage_full(original_passage)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_passage
            if element["PrimaryAttribute"] == questions[2]:
                new_para, choices["para"] = generate_paraphrase_edits(para_edits, original_passage)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_para
            if element["PrimaryAttribute"] == questions[5]:
                new_scope, choices["scope"] = generate_scope_edits(scope_edits, original_passage)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_scope
            if element["PrimaryAttribute"] == questions[8]:
                new_affirm, choices["affirm"] = generate_affirmative_edits(aff_edits, original_passage)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_affirm
            if element["PrimaryAttribute"] == questions[11]:
                new_qs = generate_question_edits(choices["question"], qs, original_passage)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_qs
            if element["PrimaryAttribute"] == questions[14]:
                new_qs_answers = generate_question_answers(original_passage)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_qs_answers
            if element["PrimaryAttribute"] == questions[15]:
                new_q1 = generate_question_1(choices["question"], qs)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_q1
            if element["PrimaryAttribute"] == questions[16]:
                new_q2 = generate_question_2(choices["question"], qs)
                data["SurveyElements"][i]["Payload"]["QuestionText"] = new_q2

        choice_data[bundle] = choices

    with open(output_file, "w") as writer:
        json.dump(data, writer)

    with open(choice_output, "w") as writer:
        json.dump(choice_data, writer)
    
if __name__ == "__main__":
    main()

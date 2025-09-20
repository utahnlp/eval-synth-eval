import csv
import json
import os


def _get_order(data, gen_edit, og_edit, q_num):
    for i, element in enumerate(data["SurveyElements"]):
        if element["PrimaryAttribute"].startswith("QID"):
            if (int)(element["PrimaryAttribute"].replace("QID", "")) == (int)(q_num.strip("Q")) - 1:
                html_data = data["SurveyElements"][i]["Payload"]["QuestionText"]
                gen_index = html_data.find(gen_edit)
                og_index = html_data.find(og_edit)
                if gen_index == -1 or og_index == -1:
                    raise ValueError(f"Text not found in html_data: gen_edit={gen_edit}, og_edit={og_edit}")
                break
    return 0 if gen_index < og_index else 1


def _get_gen_validity(order, prefix, valid_text):
    if order == 0:
        if f"{prefix} 1 is invalid" in valid_text:
            return "N"
        else:
            return "Y"
    elif order == 1:
        if f"{prefix} 2 is invalid" in valid_text:
            return "N"
        else:
            return "Y"


def _get_og_validity(order, prefix, valid_text):
    if order == 0:
        if f"{prefix} 2 is invalid" in valid_text:
            return "N"
        else:
            return "Y"
    elif order == 1:
        if f"{prefix} 1 is invalid" in valid_text:
            return "N"
        else:
            return "Y"


def _get_gen_preference(order, prefix, pref_text):
    if order == 0:
        if f"{prefix} 1" in pref_text:
            return "gen"
        elif f"{prefix} 2" in pref_text:
            return "og"
        elif "equally good" in pref_text:
            return "tie-as-good"
        elif "equally bad" in pref_text:
            return "tie-as-bad"
    elif order == 1:
        if f"{prefix} 1" in pref_text:
            return "og"
        elif f"{prefix} 2" in pref_text:
            return "gen"
        elif "equally good" in pref_text:
            return "tie-as-good"
        elif "equally bad" in pref_text:
            return "tie-as-bad"


def read_condaqa_human_preferences(csv_file, survey_json_file, dataset, output_file):
    with open(survey_json_file, "r") as f:
        data = json.load(f)

    completed_bundles = {}

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for x, row in enumerate(reader):
            if x == 0:
                bundle_finder = row
                continue
            elif x == 1:
                questions = row
                continue
            elif x == 2 or x == 3:
                continue
            else:
                i = 0
                while i < len(row):
                    if row[i] != "" and questions[i].startswith("Which passage edit is a better paraphrase edit"):
                        bundle = row[i:i+10]
                        bundle_questions = questions[i:i+10]
                        bundle_start = bundle_finder[i]
                        question_labels = bundle_finder[i:i+10]
                        bundle_num = (int)(((int)(bundle_start.strip("Q"))-4)/18 + 1)
                        completed_bundles[bundle_num] = {"q_labels": question_labels, "answers": bundle, "questions": bundle_questions}
                        i += 10
                    else:
                        i += 1

    output_data = []
    
    for key, bundle in completed_bundles.items():
        para_label = bundle["q_labels"][0]
        scope_label = bundle["q_labels"][2]
        affirm_label = bundle["q_labels"][4]
        q_label = bundle["q_labels"][6]
        q1 = bundle["questions"][8].strip("Question 1: ").split("\t")[0]
        q2 = bundle["questions"][9].strip("Question 2: ").split("\t")[0]

        row = dataset.loc[(dataset["gen_q"] == q1) | (dataset["gen_q"] == q2)].iloc[0]
        
        para_order = _get_order(data, row["gen_para"], row["og_para"], para_label)
        scope_order = _get_order(data, row["gen_scope"], row["og_scope"], scope_label)
        affirm_order = _get_order(data, row["gen_affirm"], row["og_affirm"], affirm_label)
        q_order = _get_order(data, row["gen_q"], row["og_q"], q_label)
        bundle_passage = row["original passage"]
        paraphrase_validity = bundle["answers"][1]
        scope_validity = bundle["answers"][3]
        affirmative_validity = bundle["answers"][5]
        question_validity = bundle["answers"][7]

        paraphrase_preference = bundle["answers"][0]
        scope_preference = bundle["answers"][2]
        affirmative_preference = bundle["answers"][4]
        question_preference = bundle["answers"][6]

        bundle_data = {
            "bundle_number": key,

            "bundle_passage": bundle_passage,

            "paraphrase_annotator_preference": _get_gen_preference(para_order, "Paraphrase Edit", paraphrase_preference),
            "paraphrase_annotator_gen_validity": _get_gen_validity(para_order, "Paraphrase Edit", paraphrase_validity),
            "paraphrase_annotator_human_validity": _get_og_validity(para_order, "Paraphrase Edit", paraphrase_validity),
            
            "scope_annotator_preference": _get_gen_preference(scope_order, "Scope Edit", scope_preference),
            "scope_annotator_gen_validity": _get_gen_validity(scope_order, "Scope Edit", scope_validity),
            "scope_annotator_human_validity": _get_og_validity(scope_order, "Scope Edit", scope_validity),
            
            "affirmative_annotator_preference": _get_gen_preference(affirm_order, "Affirmative Edit", affirmative_preference),
            "affirmative_annotator_gen_validity": _get_gen_validity(affirm_order, "Affirmative Edit", affirmative_validity),
            "affirmative_annotator_human_validity": _get_og_validity(affirm_order, "Affirmative Edit", affirmative_validity),
            
            "question_annotator_preference": _get_gen_preference(q_order, "Question", question_preference),
            "question_annotator_gen_validity": _get_gen_validity(q_order, "Question", question_validity),
            "question_annotator_human_validity": _get_og_validity(q_order, "Question", question_validity),
        }
        
        output_data.append(bundle_data)

    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            "bundle_number", "bundle_passage",
            "paraphrase_annotator_preference", "paraphrase_annotator_gen_validity", "paraphrase_annotator_human_validity",
            "scope_annotator_preference", "scope_annotator_gen_validity", "scope_annotator_human_validity", 
            "affirmative_annotator_preference", "affirmative_annotator_gen_validity", "affirmative_annotator_human_validity",
            "question_annotator_preference", "question_annotator_gen_validity", "question_annotator_human_validity"
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in output_data:
            writer.writerow(row)

    return output_data


if __name__ == "__main__":
    import jsonlines
    import pandas as pd
    import re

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

    csv_file = os.getcwd() + f"/data/human_evals/human-preference-final.csv"
    og_filename = os.getcwd() + "/data/full/condaqa_dev.json"
    condaqa_filename = os.getcwd() + "/data/condaqa_gens.xlsx"
    survey_json_file = os.getcwd() + "/data/human_evals/Preference-Survey-Final.json"
    output_file = os.getcwd() + "/data/human_evals_refactor/condaqa_annotator_preferences.csv"

    dataset = read_data(condaqa_filename, og_filename)
    
    output_data = read_condaqa_human_preferences(csv_file, survey_json_file, dataset, output_file)
    
    print(f"Extracted {len(output_data)} bundle preferences and saved to {output_file}")
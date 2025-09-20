import os
import json
import jsonlines


def main():
    contrastive_file = os.getcwd() + "/data/drop_dataset/drop_contrast_sets_test.json"
    test_file = os.getcwd() + "/data/drop_dataset/drop_dataset_test.json"
    output_dir = os.getcwd() + "/data/drop_dataset/"
    completed_data = []
    matched_contrastive_data = []
    query_ids = set()
    with open(contrastive_file, "r") as f:
        contrastive_data = json.load(f)

    with open(test_file, "r") as f:
        test_data = json.load(f)

    for instance in contrastive_data.values():
        passage = instance["passage"]

        for qa in instance["qa_pairs"]:
            if qa["query_id"].split("_")[0] not in query_ids:
                query_ids.add(qa["query_id"].split("_")[0])
            else:
                continue
            found = False
            for test_instance in test_data.values():
                for test_qa in test_instance["qa_pairs"]:
                    if qa["query_id"].split("_")[0] == test_qa["query_id"]:
                        line = {}
                        line["original passage"] = test_instance["passage"]
                        line["sentence2"] = test_qa["question"]
                        line["label"] = test_qa["answer"]
                        line["query_id"] = test_qa["query_id"]
                        completed_data.append(line)
                        found = True
                        break
                if found:
                    break
        for qa in instance["qa_pairs"]:
            for test_instance in test_data.values():
                for test_qa in test_instance["qa_pairs"]:
                    if qa["query_id"].split("_")[0] == test_qa["query_id"]:
                        line = {}
                        line["original passage"] = instance["passage"]
                        line["sentence2"] = qa["question"]
                        line["label"] = qa["answer"]
                        line["query_id"] = qa["query_id"].split("_")[0]
                        matched_contrastive_data.append(line)
                    
    
    with jsonlines.open(os.path.join(output_dir, "labeled_drop_test.json"), mode='w') as writer:
        writer.write_all(completed_data)

    with jsonlines.open(os.path.join(output_dir, "labeled_drop_contrastive_test.json"), mode='w') as writer:
        writer.write_all(matched_contrastive_data)

if __name__ == "__main__":
    main()
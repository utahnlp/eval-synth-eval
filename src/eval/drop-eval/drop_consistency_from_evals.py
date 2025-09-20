import argparse
import json

def main(args):
    with open(args.test_file, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    with open(args.contrastive_file, "r", encoding="utf-8") as f:
        contrastive_data = [json.loads(line) for line in f]

    consistent_count = 0
    total_count = 0
    for line in test_data:
        for contrastive_line in contrastive_data:
            if line["query_id"] == contrastive_line["query_id"]:
                if contrastive_line["results"]["f1"] > 0.8 and line["results"]["f1"] > 0.8:
                    consistent_count += 1
                total_count += 1
    
    print(f"Consistency: {consistent_count}/{total_count} = {consistent_count/total_count}")

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str)
    parser.add_argument("--contrastive_file", type=str)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = get_args()
    main(args)
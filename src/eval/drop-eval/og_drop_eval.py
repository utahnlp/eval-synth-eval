import json
import random
import os

import openai
from openai import OpenAI
# client = OpenAI()
# openai.api_key = os.environ.get("OPENAI_API_KEY")

FEW_SHOT_DATA = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "drop_dataset", "drop_dataset_dev.json")

def read_data(filename):
    with open(filename, "r") as f:
        raw_data = json.load(f)

    data = []
    for instance in raw_data:
        for qa_pair in raw_data[instance]["qa_pairs"]:
            data.append({
                "passage": raw_data[instance]["passage"],
                "question": qa_pair["question"],
                "query_id": qa_pair["query_id"]
            })

    return data

def _get_system_message():
    return  {
                "role":"system",
                "content":"I will give you a passage for context and a question to answer with respect to that passage. Depending on the context, the answer can be a number, a date, or a span of text from the question or passage. For numerical answers, provide just the number with no units or signs, and round all decimals to the second decimal place. (i.e. 12.286 would be 12.29) For spans, provide the simplest span directly from the question or passage that answers the question. For dates, output the date in the format \"'<day>', '<month>', '<year>'\", so for example march 25, 2002 would be \"25, March, 2002\", and april 1882 would be \" , April, 1882\". Questions can have only one correct answer. Provide just the answer."
                # # # # # "In this task, you’re expected to write answers to questions involving reasoning about negation. The answer to the question should be \"yes\", \"no\", a phrase in the passage, or \"don't know\", if the passage does not provide information needed to answer the question.  Questions can have only one correct answer.\n"
            }

def _format_user_message(text):
    user_message =  {
                        "role":"user",
                        "content":text
                    }
    return user_message

def _sample_fewshot_examples(data, n):
    return random.sample(data, n)

def _format_fewshot_message(instance, data):
    fewshot_examples = _sample_fewshot_examples(data, 3)
    fewshot_text = ""
    for example in fewshot_examples:
        qa_pairs = example['qa_pairs']
        qa_pair = random.choice(qa_pairs)
        answer = ""
        if qa_pair['answer']["number"] != "":
            answer = qa_pair['answer']["number"]
        elif qa_pair['answer']["spans"] != []:
            answer = qa_pair['answer']["spans"][0]
        elif qa_pair['answer']["date"]["day"] != "" or qa_pair['answer']["date"]["month"] != "" or qa_pair['answer']["date"]["year"] != "":
            answer = f"{qa_pair['answer']['date']['day']}/{qa_pair['answer']['date']['month']}/{qa_pair['answer']['date']['year']}"
        fewshot_text += f"Passage: {example['passage']}\nQuestion: {qa_pair['question']}\nAnswer: {answer}\n"
    fewshot_text += f"Passage: {instance['original passage']}\nQuestion: {instance['sentence2']}\nAnswer:"

    fewshot_message =  {
        "role":"user",
        "content":fewshot_text
    }
    return fewshot_message

def generate_answers(test_data, batch_size=1):
    for instance in test_data:

        message = [
            _get_system_message(),
            _format_fewshot_message(test_data[0], test_data),
        ]

def main(args):
    test_data = read_data(args.test_file)

    answers = generate_answers(test_data)


def get_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="condaqa_test.json")
    parser.add_argument("--model_name", type=str, default="gpt-4-turbo-2024-04-09")
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--max_seq_len", type=int, default=128000, help="128000 gpt4")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=16)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--frequency_penalty", type=float, default=0.0)
    parser.add_argument("--presence_penalty", type=float, default=0.0)

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = get_args()
    main(args)
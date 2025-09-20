import sys
import os
os.getcwd()
sys.path.append(os.getcwd() + "/src/eval/")
from models import load_model
import argparse
import jsonlines
import random
from lm_harness_utils import get_metrics
import tqdm

import openai
from openai import OpenAI
from huggingface_hub import login

FEW_SHOT_DATA = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "drop_dataset", "drop_dataset_dev.json") 

def read_data(filename):
    data = []

    with jsonlines.open(filename) as reader:
        for obj in reader:
            data.append(obj)
    return data

def _get_system_message():
    return  {
                "role":"system",
                "content":"I will give you a passage for context and a question to answer with respect to that passage. Depending on the context, the answer can be a number, a date, or a span of text from the question or passage. For numerical answers, provide just the number with no units or signs, and round all decimals to the second decimal place. (i.e. 12.286 would be 12.29) For spans, provide the simplest span directly from the question or passage that answers the question. For dates, output the date in the format \"'<day>', '<month>', '<year>'\", so for example march 25, 2002 would be \"25, March, 2002\", and april 1882 would be \" , April, 1882\". Questions can have only one correct answer. Provide just the answer."
                # # # # # "In this task, you’re expected to write answers to questions involving reasoning about negation. The answer to the question should be \"yes\", \"no\", a phrase in the passage, or \"don't know\", if the passage does not provide information needed to answer the question.  Questions can have only one correct answer.\n"
            }

def parse_answer(answer):
    if answer["number"] != "":
        return (str(answer["number"]),)
    if answer["spans"] != []:
        return tuple(answer["spans"])
    return (
        " ".join(
            [answer["date"]["day"], answer["date"]["month"], answer["date"]["year"]]
        ).strip(),
    )

def _format_user_message(text):
    user_message =  {
                        "role":"user",
                        "content": text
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

def _format_assistant_message(text):
    return  {
                "role":"assistant",
                "content":text
            }

def query_openai(messages):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    client = OpenAI(api_key=api_key)
    if args.model_name.startswith("gpt-4"):
        return query_gpt4(messages, client, args)
    elif args.model_name.startswith("o1") or args.model_name.startswith("o3"):
        return query_o1(messages, client, args)
    else:
        raise ValueError("OpenAI Model name not recognized/supported")
    
def query_gpt4(messages, client, args):
    #print("ERROR, YOU HAVE CALLED TO THE API")
    #1 / 0
    
    response = client.chat.completions.create(
                                            model=args.model_name,
                                            messages=messages,
                                            temperature=0,
                                            max_tokens=50,
                                            top_p=1.0,
                                            frequency_penalty=0.0,
                                            presence_penalty=0.0
                                            )
    #return response['choices'][0]['message']['content']
    return response.choices[0].message.content

def query_o1(messages, client, args):
    response = client.chat.completions.create (
                                            model=args.model_name,
                                            messages=messages,
                                            )
    return response.choices[0].message.content

def query_deepseek(messages):
    client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.ai")
    response = client.chat.completions.create (
        model = args.model_name,
        messages = messages
    )
    return response.choices[0].message.content
    
def process_results(preds, golds):
    max_em = 0
    max_f1 = 0

    for gold_answer in golds:
        exact_match, f1_score = get_metrics(preds, gold_answer)
        if gold_answer[0].strip():
            max_em = max(max_em, exact_match)
            max_f1 = max(max_f1, f1_score)
    return {"em": max_em, "f1": max_f1}

def run_eval(test_data, args):
    if args.model_type == "huggingface":
        model = load_model(args.model_name)
    
    answer_file = []
    output_data = []
    for instance in tqdm.tqdm(test_data):
        line_data = {}
        user_message = f"The context passage in which you should answer the question is: {instance['original passage']}, and the question is: {instance['sentence2']}"
        messages = [
                _get_system_message(),
                _format_user_message(user_message)
            ]
        if args.model_type == "huggingface":
            response = model(messages)
        elif args.model_type == "openai":
            response = query_openai(messages)
        elif args.model_type == "deepseek":
            response = query_deepseek(messages)
        messages.append(_format_assistant_message(response))

        gold_response = parse_answer(instance["label"])
        answer_instance = instance.copy()
        answer_instance["model_response"] = response
        answer_instance["gold_response"] = [answer for answer in gold_response]
        line_data["model_responses"] = response
        line_data["gold_responses"] = gold_response
        results = process_results(response, gold_response)
        line_data["results"] = results
        answer_instance["results"] = results
        line_data["messages"] = messages
        answer_file.append(answer_instance)
        with open(os.path.join(args.output_dir, "answers.json"), "w", encoding="utf-8") as f:
            jsonlines.Writer(f).write_all(answer_file)
        output_data.append(line_data)

    return output_data, answer_file
        
def main(args):
    test_data = read_data(args.test_file)

    if args.s != 0:
        test_data = test_data[args.s:]

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    if args.hk is not None:
        login(token=args.hk)

    eval_data, answer_data = run_eval(test_data, args)

    with open(os.path.join(args.output_dir, "answers.json"), "w", encoding="utf-8") as f:
        jsonlines.Writer(f).write_all(answer_data)

    with open(os.path.join(args.output_dir, "results.txt"), "w", encoding="utf-8") as f:
        for i, line in enumerate(eval_data):
            model_responses = line["model_responses"]
            gold_responses = line["gold_responses"]
            f.write(f"Results for bundle {i}/{len(eval_data)}\n\n")
            f.write(f"Model responses: {model_responses}\n\n")
            f.write(f"Gold responses: {gold_responses}\n\n")

            for message in line["messages"]:
                f.write(f"{message['role']}: {message['content']}\n")

    original_f1 = sum(line["results"]["f1"] for line in eval_data) / len(eval_data)
    original_em = sum(line["results"]["em"] for line in eval_data) / len(eval_data)

    with jsonlines.open(os.path.join(args.output_dir, "aggregate.json"), "w") as writer:
        writer.write({"f1" : original_f1, "em" : original_em})

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str)
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--model_type", type=str, choices=["openai", "huggingface", "deepseek"])
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--s", type=int, default=0)
    parser.add_argument("--hk", type=str, default=None)

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = get_args()
    main(args)
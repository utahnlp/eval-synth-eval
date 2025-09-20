from tqdm import tqdm
from warnings import warn
import pandas as pd
import os

# Set transformers cache to a configurable location
# Users can override by setting TRANSFORMERS_CACHE environment variable
if "TRANSFORMERS_CACHE" not in os.environ:
    os.environ["TRANSFORMERS_CACHE"] = os.path.expanduser("~/.cache/huggingface")

def get_edited_sentence(instance):

    def get_edited_sentence_from_pre_post(instance):
        original_passage = instance['original passage']
        original_sentence = instance['original sentence']
        edited_passage = instance['sentence1']
        sentence = edited_passage
        pre_post = original_passage.split(original_sentence)
        pre, post = pre_post
        if pre != '':
            #assert pre in sentence
            if not (pre in sentence):#,
                return 2
            before_after = sentence.split(pre)
            before, after = before_after
            sentence = after
        if post != '':
            #assert post in sentence
            if not (post in sentence): #,
                return 4
            before_after = sentence.split(post)
            before, after = before_after
            sentence = before
        edited_sentence = sentence
        return edited_sentence
    def get_edited_sentence_from_numbered_sentence(instance):
        original_passage = instance['original passage']
        original_sentence = instance['original sentence']
        edited_passage = instance['sentence1']

        for og_sentence, edit_sentence in zip(original_passage.split('.'), edited_passage.split('.')):
            if og_sentence.strip() == original_sentence.strip().strip('.').strip():
                return edit_sentence.strip() + '.'
        return 6

    if 'PassageEditID' in instance.keys() and instance['PassageEditID'] == 0:
        return instance['original sentence']
    edited_sentence = get_edited_sentence_from_pre_post(instance)
    if type(edited_sentence) == int:
        edited_sentence = get_edited_sentence_from_numbered_sentence(instance)
    if type(edited_sentence) == int:
        return None
    return edited_sentence



def read_data   (
                    filename,
                    num_samples=None,
                    require_edited_sentence=True,
                    include=(lambda instance : True),
                    randomize=False,
                    columns=['original sentence', 'original cue', 'original passage']
                ):
    import jsonlines
    data = []
    with jsonlines.open(filename) as reader:
        count = 0
        included_count = 0
        for instance in reader:
            if require_edited_sentence and 'edited sentence' not in instance:
                edited_sentence = get_edited_sentence(instance)
                if edited_sentence is None:
                    continue
                else:
                    instance["edited sentence"] = edited_sentence
            if include(instance):
                if columns is not None:
                    instance = {column:instance[column] for column in columns}
                if not any(instance == i for i in data[::-1]):
                    data.append(instance)
                    included_count += 1
            count += 1
    if randomize:
        from random import shuffle
        shuffle(data)
    print(f"Number of instances: {count}")
    print(f"Number of included instances: {included_count}")
    print(f"Read {len(data)} instances from {filename}")
    return data[slice(num_samples)]

def read_data_drop(
        filename,
        num_samples=None,
        columns=['passage', 'qa_pairs'],
        type = 'all',
        randomize=False
):
    import json
    data = []
    with open(filename, 'r') as reader:
        content = json.load(reader)

    for key, instance in content.items():
        if columns is not None:
            instance = {column:instance[column] for column in columns}
        if type == 'all':
            data.append(instance)
        elif type == 'history' and key.startswith('history'):
            data.append(instance)
        elif type == 'nfl' and key.startswith('nfl'):
            data.append(instance)
        elif type == 'war' and key.startswith('war'):
            data.append(instance)
    if randomize:
        from random import shuffle
        shuffle(data)
    return data[slice(num_samples)]

def read_data_drop_generated(
    filename,
    sheet='Drop Questions Full Eval',
    num_samples=None,
    columns=['Original Passage', 'Generated Question']
):
    sheet = pd.read_excel(filename, sheet_name=sheet)

    valid_rows = sheet[sheet['Validity'] == 'Y']

    data = []
    for _, row in valid_rows.iterrows():
        if columns is not None:
            instance = {column:row[column] for column in columns}
            data.append(instance)

    return data[slice(num_samples)]

import pandas as pd
import numpy as np

def stratified_random_sample(df: pd.DataFrame, column: str, n: int) -> pd.DataFrame:
    # Group by the specified column
    groups = df.groupby(column)

    # Calculate how many samples to take from each group
    group_size = max(1, n // len(groups))  # Ensure at least one sample from each group

    # Randomly sample from each group and combine into a final DataFrame
    sampled_dfs = [group.sample(group_size, random_state=42, replace=False) if len(group) >= group_size
                   else group
                   for _, group in groups]

    # Combine all the sampled groups
    sampled_df = pd.concat(sampled_dfs)

    # If we don't reach the desired sample size, we randomly sample the remaining rows
    if len(sampled_df) < n:
        remaining = n - len(sampled_df)
        extra_samples = df[~df.index.isin(sampled_df.index)].sample(remaining)
        sampled_df = pd.concat([sampled_df, extra_samples])

    return sampled_df


def read_drop_human_generated(
    filename,
    num_samples=None,
    columns=['Original Passage', 'Original Question', 'Compositional Question']
):
    sheet = pd.read_excel(filename, sheet_name='Drop Human Compositional Edits')

    sampled_data = stratified_random_sample(sheet, 'Original Passage', num_samples)

    data = []
    for _, row in sampled_data.iterrows():
        if columns is not None:
            instance = {column:row[column] for column in columns}
            data.append(instance)

    return data


def get_condaqa_as_mrpc(filename):
    import pandas as pd
    from datasets import Dataset

    columns = ["sentence1", "sentence2", "label"]
    df = pd.DataFrame(columns=columns)

    for instance in read_data(filename, require_edited_sentence=True):
        new_instance =  {
                            "sentence1":instance['original sentence'],
                            "sentence2":instance['edited sentence'],
                            "label": (1 if instance['PassageEditID'] == 1 else 0)
                        }
        df = pd.concat([df, pd.DataFrame([new_instance])], ignore_index=True)
    return Dataset.from_pandas(df)

# Message and Conversation classes for managing model interactions
USER = "user"
ASSISTANT = "assistant"
SYSTEM = "system"

class Message(dict):
    def __init__(self, role, content):
        assert role in {USER, ASSISTANT, SYSTEM}
        self['role'] = role ; self['content'] = content

class Conversation(list):
    def __init__(
                    self,
                    query = (lambda x : [warn("This conversation has not been attached to a model!"), ''][-1]),
                    messages=[],
                    branches=[],
                    parent=None,
                    force_branch_at_query=False,
                ):
        self.reset(query, messages, branches, parent, force_branch_at_query)
    def reset(
                    self,
                    query = (lambda x : [warn("This conversation has not been attached to a model!"), ''][-1]),
                    messages=[],
                    branches=[],
                    parent=None,
                    force_branch_at_query=False,
                ):
        super().__init__(messages)
        self._query = query
        self.branches:list[Conversation] = branches
        self.parent = parent
        self.force_branch_at_query = force_branch_at_query

    def append(self, message):
        if not isinstance(message, Message):
            raise TypeError("Conversation should only be used to contain Message instances!")
        super().append(message)


    def query(self, user_message:str, postprocess=None, n=None, *args, **kwargs):
        return_result = list()
        for conversation in self.iter_leafs():
            postprocess = postprocess if postprocess is not None else (lambda response:response)
            conversation.append(Message(USER, user_message))
            #print(); print(conversation.messages); print()
            if n is None:
                model_message = postprocess(conversation._query(conversation.messages, *args, **kwargs))
                conversation.append(Message(ASSISTANT, model_message))
                return_result.append(model_message)
            else:
                model_messages = conversation._query(conversation.messages, n=n, *args, **kwargs)
                model_messages = [postprocess(model_message) for model_message in model_messages]
                branches = [conversation.branch() for _ in range(n)]
                for b, r in zip(branches, model_messages):
                    b.append(Message(ASSISTANT, r))
                return_result.append(model_messages)
        return return_result if len(return_result) != 1 else return_result[0]
    def branch(self, model=None, *starting_message_args, **starting_message_kwargs):
        new_branch = Conversation(query = (self._query if model is None else model), messages=[], branches=[], parent=self)
        self.branches.append(new_branch)
        if starting_message_args or starting_message_kwargs:
            new_branch.query(*starting_message_args, **starting_message_kwargs)
        return new_branch

    def iter_leafs(self):
        if len(self.branches) == 0:
            yield self
        else:
            for branch in self.branches:
                yield from branch.iter_leafs()

    def __add__(self, other):
        return Conversation(query = self._query, messages = list(self)+list(other), branches=[], parent=None)

    @property
    def messages(self):
        return (Conversation(query = self._query, messages=[], branches=[], parent=None) if self.parent is None else self.parent.messages) + self


    def __str__(self):
        def str_recursive(messages:Conversation, indent=0):
            chunks = []
            current_level = '\n'.join   (
                                            " "*indent+f"{message['role']}: {message['content']}"
                                            for message in messages
                                        )
            chunks.append(current_level)
            if len(messages.branches) > 0:
                for branch in messages.branches:
                    chunks.extend(str_recursive(branch, indent+1))
            else:
                chunks.append(' '*indent + "(end)")

            return chunks

        parent_message = '' if self.parent is None else "(current branch only)\n"
        return parent_message + '\n'.join([turn for turn in str_recursive(self) if len(turn) > 0]) + '\n'
    def __repr__(self):
        return self.__str__()

    def copy(self):
        return Conversation(query = self._query, messages = self, branches = self.branches.copy(), parent = self.parent)

    def interactive(self):
        conversation = self
        while True:
            user_text = input()
            if user_text == r"\exit":
                break
            elif user_text == r"\messages":
                print(conversation.messages)
            elif user_text == r"\print":
                print(self)
            elif user_text == r"\printall":
                print_conversation = conversation
                while print_conversation.parent is not None:
                    print_conversation = print_conversation.parent
                print(print_conversation)
            elif user_text.startswith(r"\branch"):
                next_branch = conversation
                branch_args = user_text.split(' ')[1:]
                if branch_args == []:
                    next_branch = next_branch.branch()
                elif len(branch_args) == 1:
                    for branch_step in branch_args[0].split('/'):
                        if branch_step == '..':
                            if next_branch.parent is not None:
                                next_branch = next_branch.parent
                            else:
                                warn("invalid branch directions! (parent branch not found)")
                        elif branch_step == 'new':
                            next_branch = next_branch.branch()
                        elif branch_step.isnumeric():
                            branch_number = int(branch_step)
                            if 0 <= branch_number < len(next_branch.branches):
                                next_branch = next_branch.branches[branch_number]
                            else:
                                warn(f"invalid branch directions! (child branch {branch_number} not found)")
                        else:
                            warn("invalid branch directions!")

                else:
                    warn(r"\branch takes only one argument in Conversation interactive mode!")
                conversation = next_branch
            else:
                if self.force_branch_at_query and len(self) > 0:
                    conversation = conversation.branch()
                print(conversation.query(user_message=user_text))


class Pipeline:
    def __init__(self,  model, workflow):
        self.model = model
        self.workflow = workflow

    def __call__(self, instance):
        conversation = Conversation(self.model, messages=[], branches=[])
        return self.workflow(conversation, instance), conversation


def run(data, pipeline, gold_key = (lambda instance: None), report_generator = (lambda instances, golds, outputs, conversations : "Test Complete"), per_instance_callback=None):
        instances = data
        golds = []
        outputs = []
        conversations = []
        for i, instance in enumerate((instances)):
            print(f"Processing instance {i}")
            gold = gold_key(instance)
            golds.append(gold)

            output, conversation = pipeline(instance)
            outputs.append(output)
            conversations.append(conversation)
            # # # # #
            if per_instance_callback is not None:
                per_instance_callback(instance, gold, output, conversation)


        return report_generator(instances, golds, outputs, conversations)

def flatten_list(L):
    def list_flatten_iterator(L):
        if not isinstance(L, list):
            yield L
        else:
            for i in L:
                yield from list_flatten_iterator(i)
    return list(list_flatten_iterator(L))
import re
from typing import List, Dict, Tuple
from tqdm import tqdm
from chatgpt import run_prompt, long_model_name
import json
from collections import defaultdict

TASK_DESCRIPTION = "The task is to classify whether the sentences contain instances of the caused-motion construction. The caused-motion construction is a construction where an agent causes an object to move. This motion has to be literal, not metaphorical. Each sentence that you will be given includes a subject, a verb, a direct object, and a prepositional phrase. In the caused motion instances, the verb causes the motion of the direct object, in the direction specified by the prepositional phrase. The action does not need to actually happen, it could be only mentioned or hypothetical or occur in the past or future."
   
SYSTEM_PROMPT = None
                
NUM_SHOTS = 50
NUM_CLASSIFICATION_EXAMPLES = 1
MODEL = "o3_mini"
SHOT_STRATEGY = "all_grouped"

model = long_model_name(MODEL)

def choose_shots(shots):
    chosen_shots = []
    verbs_and_labels_covered = defaultdict(lambda: defaultdict(dict))
    if SHOT_STRATEGY == "all_grouped":
        # divide shots by label, then alternate between labels
        shots_by_label = {False: [shot for shot in shots if shot['label'] == False], True: [shot for shot in shots if shot['label'] == True]}
        return (shots_by_label[True],  shots_by_label[False])
    
    elif SHOT_STRATEGY == "all_alternating":
        # divide shots by label, then alternate between labels
        shots_by_label = {False: [shot for shot in shots if shot['label'] == False], True: [shot for shot in shots if shot['label'] == True]}
        for i in range(NUM_SHOTS // 2):
            chosen_shots.append(shots_by_label[True].pop())
            chosen_shots.append(shots_by_label[False].pop())
        return chosen_shots
        
    
    for shot in shots:
        if len(chosen_shots) >= NUM_SHOTS:
            break
        if SHOT_STRATEGY == "first of each verb and class":
            if not verbs_and_labels_covered[shot['verb']][shot['label']]:
                chosen_shots.append(shot)
                verbs_and_labels_covered[shot['verb']][shot['label']] = True
        elif SHOT_STRATEGY == "all":
            chosen_shots.append(shot)
        else:
            raise NotImplementedError(f"Shot strategy {SHOT_STRATEGY} not implemented")
    return chosen_shots

def generate_prompt(shots, validation_set, option='sentences'):
    pos_shots, neg_shots = choose_shots(shots)
    shot_string_pos = "\nPositive examples:\n" + "\n".join([f"{{\"sentence\": \"{shot['sentence']}\", \"verb\": \"{shot['verb']}\", \"direct object\": \"{shot['direct_object']}\", \"preposition\": \"{shot['preposition']}\", \"prepositional object\": \"{shot['prepositional_object']}\", \"reason\": {shot['reason']}, \"label\": {shot['label']}}}" for shot in pos_shots])
    shot_string_neg = "\nNegative examples:\n" + "\n".join([f"{{\"sentence\": \"{shot['sentence']}\", \"verb\": \"{shot['verb']}\", \"direct object\": \"{shot['direct_object']}\", \"preposition\": \"{shot['preposition']}\", \"prepositional object\": \"{shot['prepositional_object']}\", \"reason\": {shot['reason']}, \"label\": {shot['label']}}}" for shot in neg_shots])
    validation_prompt = "\n".join([f"{{\"id\": {datum['id']}, \"sentence\": \"{datum['sentence']}\", \"verb\": \"{datum['verb']}\", \"direct object\": \"{datum['direct_object']}\", \"preposition\": \"{datum['preposition']}\", \"prepositional object\": \"{datum['prepositional_object']}\"}}" for datum in validation_set])
    instruction = f"{TASK_DESCRIPTION}\n\nHere are {NUM_SHOTS} examples with ground truth labels and reasons for the labels to help you:\n {shot_string_pos}{shot_string_neg} \nClassify the following sentences:\n{validation_prompt}"
    return instruction


# Step 2: Define the classification functions
def complete_prompts(prompt: str, num_examples_to_classify) -> Tuple[List[Dict], float]:
    instructions = f"Respond with a jsonl codeblock (wrapped in three backticks) using double quotes. Before you give the label, justify your decision with a reason. \n" + \
                "Each object should include an \"id\", \"sentence\", \"reason\", and finally a \"label\" field with either \"true\" or \"false\".\n" + \
                f"Label all {num_examples_to_classify} instances."
    prompt_with_instructions = f"{prompt}\n\n{instructions}"

    return prompt_with_instructions


def classify_validation_set(prompt_list, validation_set, ignore_cache=False):

    search_exp = r"({[\s\S]*?})"
    classified_data = []
    total_cost = 0
    actual_total_cost = 0
    matches_dict = {}
    invalid_json_count = 0
    for prompt in tqdm(prompt_list):
        response, cost, actual_cost = run_prompt(prompt, SYSTEM_PROMPT, model, ignore_cache=ignore_cache)

        total_cost += cost
        actual_total_cost += actual_cost
        matches = re.findall(search_exp, response)

        prompt_id = int(prompt.split("\n")[-5].split(" ")[1][:-1])
        
        for match in matches:
            try:
                row = json.loads(match)
            except:
                print("ERROR", match)
                invalid_json_count += 1
                continue
            
            match_id = int(row['id'])

            if row['label'] == True or row['label'] == 'true':
                matches_dict[match_id] = True
            elif row['label'] == False or row['label'] == 'false':
                matches_dict[match_id] = False
            else:
                print("ERROR", row)
                
            if prompt_id != match_id:
                print("ERROR", prompt_id, row['id'])
                

    classified_data = []
    for datum in validation_set:
        if datum['id'] in matches_dict:
            datum['prediction'] = matches_dict[datum['id']]
            classified_data.append(datum)
    return classified_data, total_cost, actual_total_cost


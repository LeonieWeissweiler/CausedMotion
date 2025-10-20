import re
from typing import List, Dict, Tuple
from tqdm import tqdm
from chatgpt import run_prompt, long_model_name
import json

TASK_DESCRIPTION = "The task is to classify whether the sentences contain instances of the caused-motion construction. The caused-motion construction is a construction where an agent causes an object to move. This motion has to be literal, not metaphorical. Each sentence that you will be given includes a subject, a verb, a direct object, and a prepositional phrase. In the caused motion instances, the verb causes the motion of the direct object, in the direction specified by the prepositional phrase. The action does not need to actually happen, it could be only mentioned or hypothetical or occur in the past or future."
   
SYSTEM_PROMPT = None
                
NUM_SHOTS = 0
NUM_CLASSIFICATION_EXAMPLES = 50
MODEL = "4o_mini"

model = long_model_name(MODEL)

def generate_prompt(shots, validation_set, option='sentences'):
    validation_prompt = "\n".join([f"{{\"id\": {datum['id']}, \"verb\": \"{datum['verb']}\", \"direct object\": \"{datum['direct_object']}\", \"preposition\": \"{datum['preposition']}\", \"prepositional object\": \"{datum['prepositional_object']}\"}}" for datum in validation_set])
    instruction = f"{TASK_DESCRIPTION}\n\nClassify the following sentences:\n{validation_prompt}"

    return instruction


# Step 2: Define the classification functions
def complete_prompts(prompt: str, num_examples_to_classify) -> Tuple[List[Dict], float]:
    instructions = f"Respond with a jsonl codeblock (wrapped in three backticks) using double quotes. Before you give the label, justify your decision with a reason. \n" + \
                "Each object should include an \"id\", \"verb\", \"direct object\", \"preposition\", \"prepositional object\", \"reason\", and finally a \"label\" field with either \"true\" or \"false\".\n" + \
                f"Label all {num_examples_to_classify} instances."
    prompt_with_instructions = f"{prompt}\n\n{instructions}"

    return prompt_with_instructions


def classify_validation_set(prompt_list, validation_set, ignore_cache=False):

    search_exp = r"({.*?})\n"
    classified_data = []
    total_cost = 0
    actual_total_cost = 0
    matches_dict = {}
    for prompt in tqdm(prompt_list):
        response, cost, actual_cost = run_prompt(prompt, SYSTEM_PROMPT, model, ignore_cache=ignore_cache)

        total_cost += cost
        actual_total_cost += actual_cost   
        matches = re.findall(search_exp, response)
        
        for match in matches:
            try:
                row = json.loads(match)
            except:
                print("ERROR", match)
                continue

            if row['label'] == True or row['label'] == 'true':
                matches_dict[row['id']] = True
            elif row['label'] == False or row['label'] == 'false':
                matches_dict[row['id']] = False


    classified_data = []
    for datum in validation_set:
        if datum['id'] in matches_dict:
            datum['prediction'] = matches_dict[datum['id']]
            classified_data.append(datum)

    return classified_data, total_cost, actual_total_cost


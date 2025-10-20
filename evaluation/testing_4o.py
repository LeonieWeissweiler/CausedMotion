# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys
sys.path.append("../gpt/")
from chatgpt import run_prompt, long_model_name
import spacy
import pandas as pd
nlp = spacy.load("en_core_web_trf")
model = long_model_name("4o")
SYSTEM_PROMPT = ""
dataset = pd.read_csv("../2025_data/final_set_for_eval_supplement.tsv", sep="\t", header=0)


# %%


def parse_system_answer(system_answer):
    system_answer = system_answer.lower()
    if system_answer[:3] == "yes" or "yes," in system_answer or "the answer is yes" in system_answer or "there is an implication that something is moving" in system_answer or "it seems that something is moving" in system_answer or 'the answer is "yes."' in system_answer:
        return True
    elif system_answer[:2] == "no" or "no," in system_answer or "no explicit indication" in system_answer or "the answer is no" in system_answer or "there is not an explicit mention of something moving"  in system_answer or "it is not explicitly mentioned whether something is moving or not" or 'the answer is "no."' in system_answer:   
        return False
    else:
        print(system_answer)
        return "invalid"

# %%
from tqdm import tqdm
total_cost = 0
results = {"both_yes": [], "both_no": [], "from_yes_to_no": [], "from_no_to_yes": []}
for sentence_i, sentence in tqdm(dataset.iterrows()):
    try:
        original_sentence = sentence["sentence"]
        replaced_sentence = replace_verb_with_throw(sentence)
    except Exception as e:
        continue
    # print(replaced_sentence)
    original_instruction = sentence["original_instruction"]
    replaced_instruction = sentence["throw_instruction"]
    if not original_instruction or not replaced_instruction:
        continue
    
    # print(f"Original: {original_instruction}")
    # print(f"Replaced: {replaced_instruction}")
    result_original, cost_original, cost_original_actual = run_prompt(original_instruction,SYSTEM_PROMPT,model)
    result_replaced, cost_replaced, cost_replaced_actual = run_prompt(replaced_instruction,SYSTEM_PROMPT,model)
    # print(result_original)
    # print(result_replaced)
    # die
    total_cost += cost_original + cost_replaced
    parsed_result_original = parse_system_answer(result_original)
    parsed_result_replaced = parse_system_answer(result_replaced)
    if parsed_result_original == "invalid" or parsed_result_replaced == "invalid":
        # print(original_sentence, replaced_sentence, "invalid")
        continue
    else:
        if parsed_result_original and parsed_result_replaced:
            results["both_yes"].append((sentence, result_original, result_replaced))
        elif not parsed_result_original and not parsed_result_replaced:
            results["both_no"].append((sentence, result_original, result_replaced))
        elif parsed_result_original and not parsed_result_replaced:
            results["from_yes_to_no"].append((sentence, result_original, result_replaced))
        elif not parsed_result_original and parsed_result_replaced:
            results["from_no_to_yes"].append((sentence, result_original, result_replaced))
                
print(f"Total cost: {total_cost}")
# for all four classes, do a bin count of the verbs
for result_class in ["both_yes", "both_no", "from_yes_to_no", "from_no_to_yes"]:
    print(f"Class: {result_class}, count: {len(results[result_class])}")
    verb_counts = pd.Series([sentence['verb'] for (sentence, _,_) in results[result_class]]).value_counts()
    for verb, count in verb_counts.items():
        print(f"{verb}: {count}", end=", ")
    print("\n")
    
# print a confusion matrix
print(f"Both yes: {len(results['both_yes'])}")
print(f"Both no: {len(results['both_no'])}")
print(f"From yes to no: {len(results['from_yes_to_no'])}")
print(f"From no to yes: {len(results['from_no_to_yes'])}")
    

# %%
# compute percentages
total_count = len(results["both_yes"]) + len(results["both_no"]) + len(results["from_yes_to_no"]) + len(results["from_no_to_yes"])
both_yes_percentage = len(results["both_yes"]) / total_count * 100
both_no_percentage = len(results["both_no"]) / total_count * 100
from_yes_to_no_percentage = len(results["from_yes_to_no"]) / total_count * 100
from_no_to_yes_percentage = len(results["from_no_to_yes"]) / total_count * 100
print(f"Both yes percentage: {both_yes_percentage}")
print(f"Both no percentage: {both_no_percentage}")
print(f"From yes to no percentage: {from_yes_to_no_percentage}")   
print(f"From no to yes percentage: {from_no_to_yes_percentage}")
print(f"invalid percentage: {both_no_percentage+from_no_to_yes_percentage}")

# %%
for (result, answer_original, answer_replaced) in results["both_no"]:
    print(result["original_instruction"])
    print(answer_original)
    print(answer_replaced)
    print("\n")

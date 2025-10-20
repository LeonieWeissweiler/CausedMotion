from typing import Dict, List
import importlib
import hashlib
import pandas as pd
import random
import csv
import sys

from tqdm import tqdm

#set random seed for shuffle
random.seed(42)


DEV_FILE_PATH = "../data/eval_set_cut.tsv"
ADDITIONAL_DATA_PATH = "../data/eval_set_cut_supplement.tsv"

prompt_num = sys.argv[1]

# Import the functions dynamically based on the prompt_num value
module_name = "prompts.prompt_" + str(prompt_num)
module = importlib.import_module(module_name)

generate = getattr(module, "generate_prompt")
complete = getattr(module, "complete_prompts")
classify = getattr(module, "classify_validation_set")
MAJORITY_VOTE = getattr(module, "MAJORITY_VOTE", False)
NUM_CLASSIFICATION_EXAMPLES = getattr(module, "NUM_CLASSIFICATION_EXAMPLES")
NUM_SHOTS = getattr(module, "NUM_SHOTS")
if NUM_SHOTS > 0:   
    SHOT_FILE_PATH = f"../data/few_shots.tsv"
GLOBAL_IGNORE_CACHE = sys.argv[2] == "True"

def short_hash(input_str):
    return hashlib.sha256(input_str.encode()).hexdigest()[:8]

def load_tsv(file_path: str) -> List[Dict]:
    with open(file_path, 'r') as f:
        reader = csv.DictReader(f, delimiter='\t')
        rows = list(reader)
        # check that there are no None keys in the rows
        for row in rows:
            if None in row:
                raise Exception(f"None key in row: {row}")
    return rows


def load_dataset(file_path: str) -> List[Dict]:
    rows = load_tsv(file_path)

    for row_i, row in enumerate(rows):
        row['label'] = row['label'] == "1"
        row['hash'] = short_hash(row['sentence'])
        # create sentence id
        row['id'] = row_i
        try:
            int(row['verb_i'])
            int(row['prepositional_object_i'])
            int(row['direct_object_i'])
        except:
            print(row)
            raise Exception("Index not int")
    # print(f"Hashed {len(rows)} rows")
    return rows

def load_additional_data(file_path: str) -> List[Dict]:
    rows = load_tsv(file_path)

    for row_i, row in enumerate(rows):
        row['id'] = row_i
    return rows

def chunker(seq, size, additional_data):
    # both are lists of dictionairies
    new_big_list = []
    for item in seq:
        matching_additional_data = [row for row in additional_data if row['id'] == item['id']][0]
        # merge the two dictionaries
        new_big_list.append({**item, **matching_additional_data})
    seq = new_big_list
    return (seq[pos:pos + size] for pos in range(0, len(seq), size))


if __name__ == "__main__":
    dataset_to_be_classified = load_dataset(DEV_FILE_PATH)
    #shuffle dataset
    random.shuffle(dataset_to_be_classified)
    if NUM_SHOTS > 0:
        shots = load_dataset(SHOT_FILE_PATH)
    else:
        shots = []
        
    additional_data = load_additional_data(ADDITIONAL_DATA_PATH)

    ignore_cache = GLOBAL_IGNORE_CACHE

    attempt_counts = {}
    labels = [True, False]

    classified_set = []
    classified_hashes = set()
    gpt_cost = 0
    actual_cost = 0
    if not MAJORITY_VOTE:
        while len(dataset_to_be_classified) > 0:
            all_chunks = list(chunker(dataset_to_be_classified, NUM_CLASSIFICATION_EXAMPLES, additional_data))
            initial_prompt_list = [generate(shots, chunk) for chunk in all_chunks]
            complete_prompt_list = [complete(prompt, len(chunk)) for prompt, chunk in zip(initial_prompt_list, all_chunks)]
            classified_samples, gpt_cost_chunk, actual_cost_chunk = classify(complete_prompt_list, dataset_to_be_classified, ignore_cache=ignore_cache)
            if not GLOBAL_IGNORE_CACHE:
                ignore_cache = False
            gpt_cost += gpt_cost_chunk
            actual_cost += actual_cost_chunk
            if len(classified_samples) == 0:
                ignore_cache = True
                print("No new samples classified, ignoring cache", len(dataset_to_be_classified))
            else:
                # Update judgments and remove classified examples from validation set
                for sample in classified_samples:
                    if sample['hash'] not in classified_hashes:
                        classified_set.append(sample)
                        classified_hashes.add(sample['hash'])
    
                dataset_to_be_classified = [row for row in dataset_to_be_classified if row['hash'] not in classified_hashes]
                print(f"{len(dataset_to_be_classified)} examples remaining")


            # Count the number of attempts for each example
            for row in dataset_to_be_classified:
                hash_value = row['hash']
                if hash_value in attempt_counts:
                    attempt_counts[hash_value] += 1
                    # If an example has been attempted more than 5 times, assign it a random label
                    if attempt_counts[hash_value] > 5:
                        row['prediction'] = random.choice(labels)
                        # Add the hash of this row to classified_hashes
                        classified_hashes.add(hash_value)
                else:
                    attempt_counts[hash_value] = 1
                    
            # Remove examples that have been classified by random labeling
            dataset_to_be_classified = [row for row in dataset_to_be_classified if row['hash'] not in classified_hashes]
    else:
        print("Majority vote")
        classified_hash_to_votes = {}
        while len(dataset_to_be_classified) > 0:
            random.shuffle(shots)
            all_chunks = list(chunker(dataset_to_be_classified, NUM_CLASSIFICATION_EXAMPLES,additional_data))

            
            initial_prompt_list = [generate(shots, chunk) for chunk in all_chunks]
            complete_prompt_list = [complete(prompt, len(chunk)) for prompt, chunk in zip(initial_prompt_list, all_chunks)]
            classified_samples, gpt_cost_chunk, actual_cost_chunk = classify(complete_prompt_list, dataset_to_be_classified, ignore_cache=ignore_cache)
            if not GLOBAL_IGNORE_CACHE:
                ignore_cache = False
            gpt_cost += gpt_cost_chunk
            actual_cost += actual_cost_chunk
            if len(classified_samples) == 0:
                ignore_cache = True
                print("No new samples classified, ignoring cache", len(dataset_to_be_classified))
            else:
                # Update judgments and remove classified examples from validation set
                for sample in classified_samples:
                    hash_value = sample['hash']
                    if hash_value not in classified_hashes:
                        if hash_value not in classified_hash_to_votes:
                            classified_hash_to_votes[hash_value] = []
                        classified_hash_to_votes[hash_value].append(sample['prediction'])
                        
                        if len(classified_hash_to_votes[hash_value]) >= 3:
                            majority_vote = max(set(classified_hash_to_votes[hash_value]), key = classified_hash_to_votes[hash_value].count)
                            sample['prediction'] = majority_vote
                            classified_set.append(sample)
                            classified_hashes.add(hash_value)
    
                dataset_to_be_classified = [row for row in dataset_to_be_classified if row['hash'] not in classified_hashes]
                print(f"{len(dataset_to_be_classified)} examples remaining")


            # Count the number of attempts for each example
            for row in dataset_to_be_classified:
                hash_value = row['hash']
                if hash_value in attempt_counts:
                    attempt_counts[hash_value] += 1
                    # If an example has been attempted more than 5 times, assign it a random label
                    if attempt_counts[hash_value] > 5:
                        row['prediction'] = random.choice(labels)
                        # Add the hash of this row to classified_hashes
                        classified_hashes.add(hash_value)
                else:
                    attempt_counts[hash_value] = 1
                    
            # Remove examples that have been classified by random labeling
            dataset_to_be_classified = [row for row in dataset_to_be_classified if row['hash'] not in classified_hashes]
            random.shuffle(shots)

    # Get a confusion matrix for the fold (compare "label" and "prediction" columns)
    df = pd.DataFrame(classified_set)
    # Create the confusion matrix with switched order of 'False' and 'True'
    confusion_matrix = pd.crosstab(df['label'], df['prediction'], rownames=['Actual'], colnames=['Predicted'])
    # Switch the order of columns
    correct_order = [True, False]
    confusion_matrix = confusion_matrix.reindex(correct_order, axis="columns")
    confusion_matrix = confusion_matrix.reindex(correct_order, axis="rows")

    tp = confusion_matrix[True][True]
    tn = confusion_matrix[False][False]
    fp = confusion_matrix[True][False]
    fn = confusion_matrix[False][True]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * (precision * recall) / (precision + recall)
    
    cost_hr_factor = (tp+fp)/tp
    cost_constant = gpt_cost / tp

    # print out all sentences that were positives but were classified as negatives
    false_negatives = df[(df['label'] == True) & (df['prediction'] == False)]
        
    # now write these out to a file called false_negatives.tsv
    false_negatives.to_csv(f"../data/false_negatives_{prompt_num}.tsv", sep='\t', index=False)

    
    print(f"Average Cost per true example: {cost_hr_factor} * HR$ + {cost_constant}$")
    print(f"Precision: {round(precision, 3)}, Recall: {round(recall, 3)}, F1: {round(f1, 3)}")
    print(confusion_matrix)
    print("Total GPT cost:", gpt_cost)
    print("Actual total cost:" , actual_cost)

    # write to log file with prompt_num as name
    with open(f"logs/log_{prompt_num}.txt", 'w') as f:
        f.write(f"Average Cost per true example: {cost_hr_factor} * HR$ + {cost_constant}$\n")
        f.write(f"Precision: {precision}, Recall: {recall}, F1: {f1}\n")
        f.write(str(confusion_matrix))
        f.write("\nTotal GPT cost:" + str(gpt_cost))
        f.write("\nActual total cost:" + str(actual_cost))


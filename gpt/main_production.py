from typing import Dict, List
import importlib
import hashlib
import pandas as pd
import random
import csv
import sys
import os
from functools import wraps
import math

CACHE_DIR = "cache"

from tqdm import tqdm

#set random seed for shuffle
random.seed(42)



# NEEDED_SENTENCES = int(sys.argv[2])

prompt_num = sys.argv[1]
input_lower_bound = sys.argv[2]
input_upper_bound = sys.argv[3]

IN_FILE_PATH = f"../data/production_candidates_{input_lower_bound}_{input_upper_bound}.tsv"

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
    log_file = f"logs/log_{prompt_num}.txt"
        
    rows = load_tsv(file_path)

    for row_i, row in enumerate(rows):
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
    
    # rows = rows[:sentences_with_buffer]
    # print(f"Hashed {len(rows)} rows")

    return rows

def chunker(seq, size):
    return (seq[pos:pos + size] for pos in range(0, len(seq), size))


if __name__ == "__main__":
    dataset_to_be_classified = load_dataset(IN_FILE_PATH)
    #shuffle dataset
    # raise Exception
    random.shuffle(dataset_to_be_classified)
    if NUM_SHOTS > 0:
        shots = load_dataset(SHOT_FILE_PATH)
    else:
        shots = []

    ignore_cache = False

    attempt_counts = {}
    labels = [True, False]

    classified_set = []
    classified_hashes = set()
    gpt_cost = 0
    actual_cost = 0
    if not MAJORITY_VOTE:
        while len(dataset_to_be_classified) > 0:
            all_chunks = list(chunker(dataset_to_be_classified, NUM_CLASSIFICATION_EXAMPLES))
            initial_prompt_list = [generate(shots, chunk) for chunk in all_chunks]
            complete_prompt_list = [complete(prompt, len(chunk)) for prompt, chunk in zip(initial_prompt_list, all_chunks)]
            classified_samples, gpt_cost_chunk, actual_cost_chunk = classify(complete_prompt_list, dataset_to_be_classified, ignore_cache=ignore_cache)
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
            all_chunks = list(chunker(dataset_to_be_classified, NUM_CLASSIFICATION_EXAMPLES))
            initial_prompt_list = [generate(shots, chunk) for chunk in all_chunks]
            complete_prompt_list = [complete(prompt, len(chunk)) for prompt, chunk in zip(initial_prompt_list, all_chunks)]
            classified_samples, gpt_cost_chunk, actual_cost_chunk = classify(complete_prompt_list, dataset_to_be_classified, ignore_cache=ignore_cache)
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
            
            random.shuffle(dataset_to_be_classified)

    df = pd.DataFrame(classified_set)
    # add an annotation column to the dataframe and leave the values empty
    df['annotation'] = ""
    #write to two separate files, one with prediction True and one with predictioN False
    # remove the has and id columns
    df = df.drop(columns=['hash', 'id'])
    df_true = df[df['prediction'] == True]
    df_false = df[df['prediction'] == False]
    df_true = df_true.drop(columns=['prediction'])
    df_false = df_false.drop(columns=['prediction'])
    # reorder columns to annotation verb	direct_object	preposition	prepositional_object	sentence	verb_i	direct_object_i	preposition_i	prepositional_object_i
    # annotation column empty
    df_true = df_true[['annotation', 'verb', 'direct_object', 'preposition', 'prepositional_object', 'sentence', 'verb_i', 'direct_object_i', 'preposition_i', 'prepositional_object_i']]
    df_false = df_false[['annotation', 'verb', 'direct_object', 'preposition', 'prepositional_object', 'sentence', 'verb_i', 'direct_object_i', 'preposition_i', 'prepositional_object_i']]
    # df_true.to_csv(f"../data/production/production_data_{input_lower_bound}_{input_upper_bound}_{prompt_num}_extra_true.tsv", sep='\t', index=False, header=True)
    # df_false.to_csv(f"../data/production/production_data_{input_lower_bound}_{input_upper_bound}_{prompt_num}_extra_false.tsv", sep='\t', index=False, header=True)
    
    print("Total GPT cost:", gpt_cost)
    print("Total actual cost:", actual_cost)



import os
import pandas as pd
from tqdm import tqdm
from filter_ud_again_trf import process_dataframe
import warnings
import spacy
import sys
warnings.filterwarnings("ignore", category=FutureWarning)
folder_path = "/mounts/data/proj/weissweiler/cmc/ud_filtered_very_new/verbs_"  # Replace with your folder path
years = list(range(2006, 2017))




start_files = int(sys.argv[1])
end_files = int(sys.argv[2])
num_direct_objects = 10
spacy.prefer_gpu()

output_file = f"2025_data/eval_set_candidates_gpu_{start_files}_{end_files}.txt"  # Specify the output file name
ratios_file = "2025_data/verbs_with_obj_ratios.json" 

# read in ratios
import json
with open(ratios_file, "r") as f:
    ratios = json.load(f)
    
sorted_ratios = sorted(ratios.items(), key=lambda x: x[1], reverse=False)

for verb, size in tqdm(sorted_ratios[start_files:end_files]):
    file_output = []
    dfs = []

    for year in years:
        year_folder = folder_path + f"{year}/"
        # check if real verb
        file = f"{verb}.tsv"
        if file in os.listdir(year_folder):
            full_filename = os.path.join(year_folder, file)
            df_before_extra_dep_filter = pd.read_csv(
                full_filename,
                sep="\t",
                keep_default_na=False,
                dtype=str
            )
            # Append the DataFrame to the list
            dfs.append(df_before_extra_dep_filter)

    if dfs:  # Ensure the list is not empty
        combined_df = pd.concat(dfs, ignore_index=True)
        
        deduplicated_df = combined_df.drop_duplicates(subset=["sentence"], keep="first")

        # Process the concatenated DataFrame
        processed_df = process_dataframe(deduplicated_df, verb)

        # Example: Save or use the processed DataFrame
        file_output.append(f"{file}\n")
    
        # Group by preposition
        preposition_groups = processed_df.groupby("preposition")
        sorted_groups = preposition_groups.size().sort_values(ascending=False)
        
        # Iterate over the sorted groups
        for preposition, frequency in sorted_groups.items():
            
            group_df = preposition_groups.get_group(preposition)  # Get the DataFrame for this group
            
            # Group by direct_object and sort by frequency
            prep_object_groups = group_df.groupby("prepositional_object")
            sorted_prep_objects = prep_object_groups.size().sort_values(ascending=False)
            
            file_output.append(f"\t{preposition}\n")
            
            # For each direct_object, get the most frequent 4-tuple
            for prep_object, _ in list(sorted_prep_objects.items())[:num_direct_objects]:
                prep_object_group_df = prep_object_groups.get_group(prep_object)
                
                # Group by (verb, direct_object, preposition, prepositional_object)
                combo_groups = prep_object_group_df.groupby(["verb", "direct_object", "preposition", "prepositional_object"])
                
                # Get group sizes and sort by frequency in descending order
                sorted_combos = combo_groups.size().sort_values(ascending=False)
                
                file_output.append(f"\t\t{prep_object}\n")
                
                # Get the most frequent 4-tuple (combination)
                most_frequent_combo = sorted_combos.head(1)  # Get the most frequent combo
                
                for combo, combo_frequency in most_frequent_combo.items():
                    file_output.append(f"\t\t\t{' '.join(combo)}\n")
                    
                    # Access the group DataFrame if needed
                    combo_df = combo_groups.get_group(combo)
                    combo_df = combo_df.assign(sentence_length=combo_df["sentence"].str.len())
                    shortest_sentences = combo_df.sort_values("sentence_length")["sentence"].head(2).tolist()
                    
                    # Write the shortest example sentences
                    for i, sentence in enumerate(shortest_sentences, start=1):
                        file_output.append(f"\t\t\t\t{sentence}\n")

        with open(output_file, "a", encoding="utf-8") as f:                       
            for line in file_output:
                    f.write(line)
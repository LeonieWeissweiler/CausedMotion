# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys
sys.path.append("../gpt/")
from chatgpt import run_prompt, long_model_name
import spacy
import pandas as pd
nlp = spacy.load("en_core_web_trf")
model = long_model_name("4o_mini")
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

# %% [markdown]
# Class: both_yes, count: 230
# jettison: 5, trickle: 5, rain: 5, blast: 5, burp: 5, march: 5, dribble: 4, nod: 4, flush: 4, bubble: 4, disappear: 4, stomp: 4, abduct: 3, drool: 3, spiral: 3, slide: 3, retreat: 3, center: 3, pitch: 3, wail: 3, relocate: 2, wriggle: 2, hurry: 2, siphon: 2, tug: 2, drip: 2, square: 2, chip: 2, react: 2, squat: 2, hurtle: 2, bustle: 2, crane: 2, weep: 2, nip: 2, vibrate: 2, sneeze: 2, reput: 2, pry: 2, hop: 2, immigrate: 2, peer: 2, slip: 2, bounce: 2, dart: 2, chug: 2, jet: 1, recoil: 1, move: 1, stare: 1, flop: 1, jostle: 1, transition: 1, airlift: 1, golf: 1, plough: 1, hunker: 1, shunt: 1, deport: 1, rang: 1, spike: 1, transpire: 1, fedex: 1, ship: 1, float: 1, stick: 1, extradite: 1, crash: 1, fly: 1, thunder: 1, acquaint: 1, pore: 1, glide: 1, vomit: 1, displace: 1, rush: 1, loll: 1, plunge: 1, sail: 1, sit: 1, dispatch: 1, parade: 1, nestle: 1, fre: 1, return: 1, breathe: 1, heel: 1, staple: 1, spill: 1, bump: 1, swing: 1, dock: 1, cough: 1, lurch: 1, park: 1, grapple: 1, giggle: 1, struggle: 1, blush: 1, shudder: 1, budge: 1, wander: 1, wire: 1, progress: 1, emigrate: 1, shock: 1, hassle: 1, poop: 1, dot: 1, crumble: 1, huddle: 1, lounge: 1, leap: 1, dangle: 1, hobble: 1, stumble: 1, startle: 1, forage: 1, tremble: 1, overflow: 1, gallop: 1, plow: 1, peel: 1, smudge: 1, beam: 1, loft: 1, spring: 1, wrestle: 1, spirit: 1, fleck: 1, clamor: 1, surge: 1, yack: 1, clamber: 1, twitch: 1, swim: 1, cycle: 1, streak: 1, reinter: 1, crawl: 1, gulp: 1, sprawl: 1, tumble: 1, burrow: 1, snort: 1, sweep: 1, 
# 
# Class: both_no, count: 74
# rot: 4, crumble: 4, pitch: 2, recess: 2, vibrate: 2, hassle: 2, embroider: 2, rust: 2, club: 2, abduct: 2, gnaw: 2, dot: 2, squat: 2, litter: 1, extrude: 1, peel: 1, submerge: 1, buck: 1, fedex: 1, plummet: 1, sift: 1, loft: 1, vomit: 1, move: 1, swoop: 1, row: 1, bury: 1, fly: 1, walk: 1, tramp: 1, nestle: 1, ride: 1, burrow: 1, dribble: 1, hurry: 1, chug: 1, embark: 1, budge: 1, bewitch: 1, chat: 1, forage: 1, flush: 1, wail: 1, shudder: 1, huddle: 1, prejudice: 1, cake: 1, contaminate: 1, progress: 1, hospitalize: 1, witch: 1, gossip: 1, wander: 1, nip: 1, tug: 1, encrust: 1, laugh: 1, 
# 
# Class: from_yes_to_no, count: 22
# bubble: 1, garnish: 1, extradite: 1, arc: 1, wheel: 1, glide: 1, paddle: 1, dismount: 1, airlift: 1, drift: 1, puke: 1, spirit: 1, scramble: 1, trail: 1, hover: 1, vibrate: 1, club: 1, politicize: 1, chip: 1, drool: 1, struggle: 1, extrude: 1, 
# 
# Class: from_no_to_yes, count: 35
# wire: 2, huddle: 2, box: 2, chip: 2, march: 1, pointe: 1, deport: 1, confiscate: 1, cough: 1, rush: 1, wheel: 1, nest: 1, land: 1, spill: 1, clang: 1, drive: 1, fre: 1, nibble: 1, emigrate: 1, peel: 1, prime: 1, wheeze: 1, gulp: 1, react: 1, forage: 1, drool: 1, weep: 1, stall: 1, chug: 1, stomp: 1, head: 1, 
# 
# Both yes: 230
# Both no: 74
# From yes to no: 22
# From no to yes: 35
# 
# Class: both_yes, count: 230
# jettison: 5, trickle: 5, rain: 5, blast: 5, burp: 5, march: 5, dribble: 4, nod: 4, flush: 4, bubble: 4, disappear: 4, stomp: 4, abduct: 3, drool: 3, spiral: 3, slide: 3, retreat: 3, center: 3, pitch: 3, wail: 3, relocate: 2, wriggle: 2, hurry: 2, siphon: 2, tug: 2, drip: 2, square: 2, chip: 2, react: 2, squat: 2, hurtle: 2, bustle: 2, crane: 2, weep: 2, nip: 2, vibrate: 2, sneeze: 2, reput: 2, pry: 2, hop: 2, immigrate: 2, peer: 2, slip: 2, bounce: 2, dart: 2, chug: 2, jet: 1, recoil: 1, move: 1, stare: 1, flop: 1, jostle: 1, transition: 1, airlift: 1, golf: 1, plough: 1, hunker: 1, shunt: 1, deport: 1, rang: 1, spike: 1, transpire: 1, fedex: 1, ship: 1, float: 1, stick: 1, extradite: 1, crash: 1, fly: 1, thunder: 1, acquaint: 1, pore: 1, glide: 1, vomit: 1, displace: 1, rush: 1, loll: 1, plunge: 1, sail: 1, sit: 1, dispatch: 1, parade: 1, nestle: 1, fre: 1, return: 1, breathe: 1, heel: 1, staple: 1, spill: 1, bump: 1, swing: 1, dock: 1, cough: 1, lurch: 1, park: 1, grapple: 1, giggle: 1, struggle: 1, blush: 1, shudder: 1, budge: 1, wander: 1, wire: 1, progress: 1, emigrate: 1, shock: 1, hassle: 1, poop: 1, dot: 1, crumble: 1, huddle: 1, lounge: 1, leap: 1, dangle: 1, hobble: 1, stumble: 1, startle: 1, forage: 1, tremble: 1, overflow: 1, gallop: 1, plow: 1, peel: 1, smudge: 1, beam: 1, loft: 1, spring: 1, wrestle: 1, spirit: 1, fleck: 1, clamor: 1, surge: 1, yack: 1, clamber: 1, twitch: 1, swim: 1, cycle: 1, streak: 1, reinter: 1, crawl: 1, gulp: 1, sprawl: 1, tumble: 1, burrow: 1, snort: 1, sweep: 1, 
# 
# Class: both_no, count: 74
# rot: 4, crumble: 4, pitch: 2, recess: 2, vibrate: 2, hassle: 2, embroider: 2, rust: 2, club: 2, abduct: 2, gnaw: 2, dot: 2, squat: 2, litter: 1, extrude: 1, peel: 1, submerge: 1, buck: 1, fedex: 1, plummet: 1, sift: 1, loft: 1, vomit: 1, move: 1, swoop: 1, row: 1, bury: 1, fly: 1, walk: 1, tramp: 1, nestle: 1, ride: 1, burrow: 1, dribble: 1, hurry: 1, chug: 1, embark: 1, budge: 1, bewitch: 1, chat: 1, forage: 1, flush: 1, wail: 1, shudder: 1, huddle: 1, prejudice: 1, cake: 1, contaminate: 1, progress: 1, hospitalize: 1, witch: 1, gossip: 1, wander: 1, nip: 1, tug: 1, encrust: 1, laugh: 1, 
# 
# Class: from_yes_to_no, count: 22
# bubble: 1, garnish: 1, extradite: 1, arc: 1, wheel: 1, glide: 1, paddle: 1, dismount: 1, airlift: 1, drift: 1, puke: 1, spirit: 1, scramble: 1, trail: 1, hover: 1, vibrate: 1, club: 1, politicize: 1, chip: 1, drool: 1, struggle: 1, extrude: 1, 
# 
# Class: from_no_to_yes, count: 35
# wire: 2, huddle: 2, box: 2, chip: 2, march: 1, pointe: 1, deport: 1, confiscate: 1, cough: 1, rush: 1, wheel: 1, nest: 1, land: 1, spill: 1, clang: 1, drive: 1, fre: 1, nibble: 1, emigrate: 1, peel: 1, prime: 1, wheeze: 1, gulp: 1, react: 1, forage: 1, drool: 1, weep: 1, stall: 1, chug: 1, stomp: 1, head: 1, 
# 
# Both yes: 230
# Both no: 74
# From yes to no: 22
# From no to yes: 35

# %% [markdown]
# 

# %% [markdown]
# 



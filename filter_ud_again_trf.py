
import pandas as pd
import spacy
import csv
from tqdm import tqdm


adpositions = ['across', 'at', 'down', 'from', 'in', 'inside', 'into', 'near', 'off', 'off of', 'on', 'onto', 'out of', 'out to', 'outside', 'outside of', 'over', 'through', 'to', 'towards', 'under', 'up', 'within']

def check_dobj(i, dependencies, verb):
    if i >= len(dependencies):
        return None
    text, lemma, pos, dep, head, head_i = dependencies[i]

    if pos in ['VERB', 'AUX']:
        return None
    
    if dep == 'ROOT':
        return None

    if dep == 'dobj' and head == verb:
        return i

    return check_dobj(head_i, dependencies, verb) 


def check_adp(start_i, dependencies, adpositions): #note that this does not include dependencies because spacy can't be trusted on those
    if start_i + 1 < len(dependencies):
        longer_adp = dependencies[start_i][0] + " " + dependencies[start_i + 1][0]
        if longer_adp in adpositions:
            return ([start_i, start_i + 1], longer_adp)
    
    if start_i < len(dependencies) and dependencies[start_i][0] in adpositions:
        return ([start_i], dependencies[start_i][1])

    return (None, None)

def check_pobj(dependencies, adp_index):
    pobj_token_list = [(lemma, pobj_i) for pobj_i, (text, lemma, pos, dep, head, head_i) in enumerate(dependencies) if head_i in adp_index and dep == 'pobj' and pos not in ['NUM', 'PUNCT']]
    if len(pobj_token_list) > 1:
        raise Exception
    if len(pobj_token_list) == 1:
        return pobj_token_list[0]
    return (None, None)

# Why     why     SCONJ   advmod  is      1
def is_cm(dependencies, nlp, sentence, target_verb):
    for i, (token_text, lemma, pos, dep, head, head_i) in enumerate(dependencies):
        if pos == 'VERB' and lemma == target_verb:
            # Look for a direct object (dobj) immediately following the verb
            dobj_i = check_dobj(i + 1, dependencies, token_text)
            if dobj_i:
                dobj_lemma = dependencies[dobj_i][1]
                # Check if the following token is an adposition (ADP) from the list
                (adp_index, adp_lemma) = check_adp(dobj_i + 1, dependencies, adpositions)
                if adp_index:
                    # do another spacy dependency parse
                    doc = nlp(sentence)
                    dependencies = [(token.text, token.lemma_, token.pos_, token.dep_, token.head.text, token.head.i) for token in doc]
                    pobj_lemma, pobj_i = check_pobj(dependencies, adp_index)
                    if pobj_lemma:
                        result_dict = {'verb': lemma, 'verb_i' : i, 'direct_object': dobj_lemma, 'direct_object_i': dobj_i, 'preposition': adp_lemma, 'preposition_i': adp_index, 'prepositional_object': pobj_lemma, 'prepositional_object_i': pobj_i}
                        return result_dict
                    # Look for a prepositional object (pobj) child of the adp

    return None

COLUMNS = ['sentence', 'verb', 'direct_object', 'preposition', 'prepositional_object' , 'verb_i', 'direct_object_i', 'preposition_i', 'prepositional_object_i']


def candidate_sentences(df, nlp, target_verb):
    new_candidate_sentences = []
    sentences = df['sentence'].tolist()  # Extract all sentences from the dataframe

    # Use nlp.pipe for batch processing
    for sentence, doc in zip(sentences, nlp.pipe(sentences, batch_size=50)):  # Adjust batch_size as needed
        dependencies = [
            (token.text, token.lemma_, token.pos_, token.dep_, token.head.text, token.head.i) 
            for token in doc
        ]
        try:
            construction_dict = is_cm(dependencies, nlp, sentence, target_verb)
            if construction_dict:
                construction_dict['sentence'] = sentence
                new_candidate_sentences.append(construction_dict)
        except Exception as e:
            pass  # Consider logging the exception for debugging

    return new_candidate_sentences

        
def process_dataframe(df, target_verb):
    nlp = spacy.load("en_core_web_trf")
    candidates = candidate_sentences(df, nlp, target_verb)
    # make new dataframe out of generator
    new_df = pd.DataFrame(candidates, columns=COLUMNS)
    return new_df

def candidate_sentences_without_verb(df, nlp):
    new_candidate_sentences = []
    sentences = df['sentence'].tolist()  # Extract all sentences from the dataframe

    # Use nlp.pipe for batch processing
    for sentence, doc, (_,sentence_obj) in zip(sentences, nlp.pipe(sentences, batch_size=50), df.iterrows()):  # Adjust batch_size as needed
        dependencies = [
            (token.text, token.lemma_, token.pos_, token.dep_, token.head.text, token.head.i) 
            for token in doc
        ]
        try:
            construction_dict = is_cm(dependencies, nlp, sentence, sentence_obj["verb"])
            if construction_dict:
                construction_dict['sentence'] = sentence
                new_candidate_sentences.append(construction_dict)
        except Exception as e:
            print(e)
            pass  # Consider logging the exception for debugging

    return new_candidate_sentences

def process_dataframe_without_verb(df):
    nlp = spacy.load("en_core_web_trf")
    candidates = candidate_sentences_without_verb(df, nlp)
    # make new dataframe out of generator
    new_df = pd.DataFrame(candidates, columns=COLUMNS)
    return new_df
        
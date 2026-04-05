import requests
import os
import json
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity   # cosine simalrity 2 dimensional vector leta hai isliye numpy use kiya hai
import numpy as np
import joblib

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model" : "bge-m3",
        "input" : text_list
    })

    # print(r.json())
    embedding = r.json()['embeddings']
    return embedding


new_jsons = os.listdir("./new_jsons/")  #list all the new_jsons
my_dicts = []
chunk_id = 0

for json_file in new_jsons:
    with open(f"./new_jsons/{json_file}","r",encoding='utf-8') as f:
        content = json.load(f)
    print(f"creating embedding for {json_file}")
    embeddings = create_embeddings([c['text'] for c in content['chunks']]) 
    for i,chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embeddings'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk)
        # print(chunk)
    

# print(my_dicts)
df = pd.DataFrame.from_records(my_dicts)
# saving the dataFrame
joblib.dump(df,'embeddings.joblib')
# print(df)
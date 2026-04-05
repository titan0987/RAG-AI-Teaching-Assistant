import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests
from google import genai
from api_keys import Gemini_api_key

# The client gets the API key from the environment variable `GEMINI_API_KEY`.
client = genai.Client(api_key=Gemini_api_key)

df = joblib.load('embeddings.joblib')

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model" : "bge-m3",
        "input" : text_list
    })

    # print(r.json())
    embedding = r.json()['embeddings']
    return embedding


def inference_ollama(prompt):
     print("Thinking.........")
     r = requests.post("http://localhost:11434/api/generate", json={
        "model" : "llama3.2",
        # "model" : "deepseek-r1:latest",
        "prompt" : prompt,
        "stream" : False
    })
     
     response = r.json()['response']
     return response


def inference_gemini_api(prompt):
    print("Thinking.........")
    response = client.models.generate_content(
    model="gemini-3.1-flash-lite-preview", contents=prompt,
    config={
        "temperature": 0.1,  # Lower temperature = faster, more direct answers
        "max_output_tokens": 150 # Limits output length to keep it snappy
    }
    )
    return response.text

incoming_query = input("Ask a question: ")
question_embedding = create_embeddings([incoming_query])[0]  # [0] used for get only list of embedding not list of list of embeddings
# print(question_embedding)


# find simlarity on question embedding and other embeddings
# print(np.vstack(df["embeddings"].values))
# print(np.vstack(df["embeddings"]).shape)              # np.vstack 2 dimentional me convert krta hai
similarity = cosine_similarity(np.vstack(df["embeddings"]), [question_embedding]).flatten()
# print(similarity)   
top_results = 5                # jo highest similarity wala embeding hai vo array me last me hai
max_indx = similarity.argsort()[::-1][0:top_results]      # (3) collecting top 3 matching embeddings and -1 reverse the array- max to min
# print(max_indx)

new_df = df.loc[max_indx]
# print(new_df[['title','number','text']])


prompt = f''' I am teaching web development in my Sigma Web Development Course. Here are video subtitle chunks      containing video title, video number, the text at that time, start time in seconds, end time in seconds:

    {new_df[['title','number','text','start','end']].to_json(orient='records')}
--------------------------------------------------------------------------------------------------------------------
    "{incoming_query}"
    user asked this question related to video chunks, you have to answere in human way(don't mention above formates it's just for you) where and how much content is taught in which video and at what timestamp and guide the user to go that particular video. If user asks unrelated questions tell him that you can only answer question related to the course 
'''

with open("prompt.txt","w") as f:
    f.write(prompt)

# response = inference_ollama(prompt)
# print(response)

response = inference_gemini_api(prompt)
print(response)

# with open("respose.txt","w") as f:
#     f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item['title'],item['number'],item['text'], item['start'], item['end'])
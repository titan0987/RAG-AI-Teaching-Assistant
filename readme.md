# How to use this RAG AI Teaching Assitant
## Step 1 - Collect Your Data
Move your videos file to the videos folder

## Step 2 - Convert to mp3
Convert all video files to mp3 by running video_to_mp3.py

## Step 3 - Convert mp3 to json
Convert all mp3 files to json by running mp3_to_json.py

## Step 4 - Convert the json files to Vectors
use the preprocess_json.py to convert json files to a DataFrame with embeddings and save it as a joblib pickle

## Step 5 - Prompt generation and feeding to LLM
read the joblib file and load it into the memory. Then create a relevent prompt and feed it to the LLM by running process_incoming.py

# For Improve speed and code Inhancement
## Step 1 - Speed up embedding and Create better prompt data for AI
run merge_chunks.py, which merge small chunks (1-5 sec) to large chunks(1-20 sec)


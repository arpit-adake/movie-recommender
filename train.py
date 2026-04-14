import pickle
import pandas as pd
from sentence_transformers import SentenceTransformer
from typing import Final

# Configuration
DATA_INPUT: Final = 'movies.csv'
DICT_OUTPUT: Final = 'movie_dict.pkl'
EMBED_OUTPUT: Final = 'embeddings.pkl'
MODEL_NAME: Final = 'all-MiniLM-L6-v2'

def build_engine():
    try:
        df = pd.read_csv(DATA_INPUT)
        
        # Ensure we only keep rows with valid descriptions to maintain index alignment
        df = df.dropna(subset=['overview']).reset_index(drop=True)
        
        print(f"Loading {MODEL_NAME}...")
        model = SentenceTransformer(MODEL_NAME)
        
        print(f"Encoding {len(df)} movies...")
        embeddings = model.encode(df['overview'].tolist(), show_progress_bar=True)
        
        with open(DICT_OUTPUT, 'wb') as f:
            pickle.dump(df.to_dict(), f)
            
        with open(EMBED_OUTPUT, 'wb') as f:
            pickle.dump(embeddings, f)
            
        print("Build successful. Artifacts saved.")
        
    except FileNotFoundError:
        print(f"Error: {DATA_INPUT} not found.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    build_engine()
import torch
import sqlite3
import numpy as np
import io
from tqdm import tqdm
from torch.utils.data import DataLoader

# Import your existing components
from tokenizer import PokerTokenizer
from train import PokerAutoencoder, PokerHandDataset, collate_fn

# ==========================================
# CONFIGURATION
# ==========================================
DB_PATH = 'poker_raw.db'
CHECKPOINT_PATH = 'checkpoints/autoencoder_epoch_10.pt' # Ensure this matches your best model
BATCH_SIZE = 64
MAX_SEQ_LEN = 100

# Model Config (Must match training)
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
NUM_LAYERS = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_embeddings_table(db_path):
    """Creates a table to store the vectors if it doesn't exist."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS hand_embeddings (
            hand_id INTEGER PRIMARY KEY,
            vector BLOB,
            FOREIGN KEY(hand_id) REFERENCES hands(hand_id)
        )
    ''')
    conn.commit()
    conn.close()

def save_embeddings_batch(db_path, hand_ids, vectors):
    """
    Saves a batch of vectors to the DB.
    vectors: numpy array of shape (Batch, Hidden_Dim)
    """
    conn = sqlite3.connect(db_path)
    # WAL mode for better concurrency speed
    conn.execute("PRAGMA journal_mode=WAL;")
    cursor = conn.cursor()
    
    data = []
    for hid, vec in zip(hand_ids, vectors):
        # Convert numpy array to binary blob
        blob = vec.astype(np.float32).tobytes()
        data.append((hid, blob))
        
    cursor.executemany('''
        INSERT OR REPLACE INTO hand_embeddings (hand_id, vector)
        VALUES (?, ?)
    ''', data)
    
    conn.commit()
    conn.close()

# We need a custom dataset that returns (hand_id, tokens)
# so we know which vector belongs to which hand.
class LabeledPokerDataset(PokerHandDataset):
    def __init__(self, db_path, tokenizer, max_len=100):
        # We override __init__ to store hand_ids alongside tokens
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.data = [] # List of (hand_id, token_tensor)
        
        print("Loading hands for embedding generation...")
        self._load_with_ids(db_path)

    def _load_with_ids(self, db_path):
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Select hand_id explicitly
        query = """
            SELECT hand_id, action_string 
            FROM actions 
            ORDER BY hand_id, action_number
        """
        cursor.execute(query)
        
        current_hand_id = None
        current_actions = []
        
        for row in tqdm(cursor, desc="Fetching rows"):
            hand_id, action_str = row
            
            if hand_id != current_hand_id:
                if current_hand_id is not None and current_actions:
                    self._process_and_store(current_hand_id, current_actions)
                current_hand_id = hand_id
                current_actions = []
            
            current_actions.append(action_str)
            
        if current_actions:
            self._process_and_store(current_hand_id, current_actions)
        conn.close()

    def _process_and_store(self, hand_id, actions_list):
        tokens = self.tokenizer.tokenize_hand(actions_list)
        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]
        
        if len(tokens) > 2: # Keep even short hands, they are valid data points
            tensor = torch.tensor(tokens, dtype=torch.long)
            self.data.append((hand_id, tensor))

    def __getitem__(self, idx):
        return self.data[idx]

def labeled_collate_fn(batch):
    # Batch is list of tuples: [(hid, tensor), (hid, tensor)...]
    hand_ids = [item[0] for item in batch]
    tensors = [item[1] for item in batch]
    
    padded = collate_fn(tensors) # Use the existing padding function
    return hand_ids, padded

def main():
    # 1. Setup DB Table
    create_embeddings_table(DB_PATH)
    
    # 2. Load Model
    tokenizer = PokerTokenizer()
    vocab_size = len(tokenizer.vocab) + 100
    
    model = PokerAutoencoder(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS).to(device)
    
    print(f"Loading weights from {CHECKPOINT_PATH}")
    if torch.cuda.is_available():
        checkpoint = torch.load(CHECKPOINT_PATH)
    else:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=torch.device('cpu'))
        
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 3. Prepare Data
    dataset = LabeledPokerDataset(DB_PATH, tokenizer, max_len=MAX_SEQ_LEN)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=labeled_collate_fn)
    
    # 4. Generate & Save
    print("Generating embeddings...")
    
    with torch.no_grad():
        for hand_ids, batch_tokens in tqdm(loader, desc="Encoding Batches"):
            batch_tokens = batch_tokens.to(device)
            
            # Extract the vector (Hidden State)
            # The model class has a helper for this: get_hand_vector(x)
            vectors = model.get_hand_vector(batch_tokens)
            
            # Move to CPU numpy
            vectors_np = vectors.cpu().numpy()
            
            # Save to DB
            save_embeddings_batch(DB_PATH, hand_ids, vectors_np)

    print("Done! Embeddings saved to 'hand_embeddings' table.")

if __name__ == "__main__":
    main()
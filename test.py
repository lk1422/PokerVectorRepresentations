import torch
import sqlite3
import random
from tokenizer import PokerTokenizer
from train import PokerAutoencoder  # Importing the model class definition

# ==========================================
# CONFIGURATION
# ==========================================
CHECKPOINT_PATH = 'checkpoints/autoencoder_epoch_10.pt' # Change to your file
DB_PATH = 'poker_raw.db'

# Must match training config
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
NUM_LAYERS = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_random_hands_from_db(db_path, num_hands=5):
    """Fetches a few random complete hands from the DB."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 1. Get random hand IDs
    cursor.execute("SELECT hand_id FROM hands ORDER BY RANDOM() LIMIT ?", (num_hands,))
    hand_ids = [row[0] for row in cursor.fetchall()]
    
    hands_actions = []
    
    for hid in hand_ids:
        # 2. Get actions for each hand
        print(hid)
        cursor.execute("""
            SELECT action_string 
            FROM actions 
            WHERE hand_id = ? 
            ORDER BY action_number
        """, (hid,))
        actions = [row[0] for row in cursor.fetchall()]
        hands_actions.append(actions)
        
    conn.close()
    return hands_actions

def main():
    print(f"Loading checkpoint: {CHECKPOINT_PATH}")
    
    # 1. Setup
    tokenizer = PokerTokenizer()
    vocab_size = len(tokenizer.vocab) + 100
    
    # 2. Init Model & Load Weights
    model = PokerAutoencoder(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS).to(device)
    
    if torch.cuda.is_available():
        checkpoint = torch.load(CHECKPOINT_PATH)
    else:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=torch.device('cpu'))
        
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded (Epoch {checkpoint['epoch']}, Loss: {checkpoint.get('loss', 'N/A'):.4f})")

    # 3. Fetch Real Data
    print("\nFetching random hands from DB...")
    raw_hands = get_random_hands_from_db(DB_PATH, num_hands=5)
    
    # 4. Run Inference
    print("\n" + "="*60)
    print("RECONSTRUCTION TEST")
    print("="*60)
    
    with torch.no_grad():
        for i, actions in enumerate(raw_hands):
            # Tokenize
            tokens = tokenizer.tokenize_hand(actions)
            # Truncate to match training max_len usually 100
            tokens = tokens[:100] 
            
            input_tensor = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)
            
            # Forward
            # Input: [A, B, C] -> Output prediction for [B, C, D]
            inputs = input_tensor[:, :-1]
            targets = input_tensor[:, 1:]
            
            logits = model(inputs)
            predictions = torch.argmax(logits, dim=-1)
            
            # Decode
            def decode(ids):
                return " -> ".join([tokenizer.id_to_token.get(idx, '?') for idx in ids if idx != 0])

            orig_txt = decode(inputs[0].cpu().numpy())
            pred_txt = decode(predictions[0].cpu().numpy())
            
            print(f"\nHand #{i+1}")
            print(f"Original:      {orig_txt}")
            print(f"Reconstructed: {pred_txt}")
            print("-" * 60)

if __name__ == "__main__":
    main()

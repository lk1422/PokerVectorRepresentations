import torch
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from player_model import PlayerTransformer  # Ensure player_modeling.py is in the same folder

# ==========================================
# CONFIGURATION
# ==========================================
DB_PATH = "poker_raw.db"
MODEL_PATH = "player_transformer_epoch_150.pt" 
HAND_DIM = 64
HANDS_TO_SAMPLE = 50 
NUM_PLAYERS_TO_PLOT = 50 

# HYPERPARAMETERS (MUST MATCH TRAINING EXACTLY)
MODEL_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 3  # <--- This was the cause of the error (Default is 2, Training used 3)

def get_top_players(db_path, limit=50):
    """Fetches the top N players by hand count."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(f'''
        SELECT player_name, COUNT(hand_id) as cnt 
        FROM player_hand_map 
        GROUP BY player_name 
        ORDER BY cnt DESC 
        LIMIT {limit}
    ''')
    players = [row[0] for row in cursor.fetchall()]
    conn.close()
    return players

def fetch_player_hands(db_path, player_name, limit=50):
    """Fetches raw hand vectors for a specific player."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get Hand IDs
    cursor.execute('''
        SELECT hand_id FROM player_hand_map WHERE player_name = ? LIMIT ?
    ''', (player_name, limit))
    hand_ids = [r[0] for r in cursor.fetchall()]
    
    if not hand_ids:
        conn.close()
        return None

    # Get Vectors
    placeholders = ','.join('?' * len(hand_ids))
    cursor.execute(f"SELECT vector FROM hand_embeddings WHERE hand_id IN ({placeholders})", hand_ids)
    rows = cursor.fetchall()
    conn.close()
    
    vectors = []
    for r in rows:
        # Added .copy() to prevent the "non-writable tensor" warning
        vec = np.frombuffer(r[0], dtype=np.float32).copy()
        vectors.append(torch.from_numpy(vec))
        
    if len(vectors) < 1:
        return None
        
    # Pad if we don't have enough hands
    while len(vectors) < limit:
        vectors.append(torch.zeros(HAND_DIM))
        
    return torch.stack(vectors)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Model with CORRECT Architecture
    print(f"Loading model from {MODEL_PATH}...")
    
    # FIX: Explicitly pass the hyperparameters used in training
    model = PlayerTransformer(
        input_dim=HAND_DIM,
        model_dim=MODEL_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS, # Crucial Fix
        output_dim=64
    ).to(device)
    
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"\nCRITICAL ERROR LOADING MODEL: {e}")
        print("Ensure 'player_modeling.py' class definition matches the checkpoint architecture.")
        return

    model.eval()

    # 2. Get Data
    print(f"Fetching top {NUM_PLAYERS_TO_PLOT} players...")
    players = get_top_players(DB_PATH, limit=NUM_PLAYERS_TO_PLOT)
    
    player_vectors = []
    valid_player_names = []

    print("Generating embeddings...")
    with torch.no_grad():
        for p in players:
            hands_tensor = fetch_player_hands(DB_PATH, p, limit=HANDS_TO_SAMPLE)
            if hands_tensor is None:
                continue
            
            # Add batch dimension (1, 50, 64)
            hands_tensor = hands_tensor.unsqueeze(0).to(device)
            
            # Inference
            embedding = model(hands_tensor)
            
            # Move to CPU numpy
            player_vectors.append(embedding.cpu().numpy()[0])
            valid_player_names.append(p)

    if not player_vectors:
        print("No valid player vectors found.")
        return

    X = np.array(player_vectors)

    # 3. Dimensionality Reduction (t-SNE)
    print(f"Running t-SNE on {len(X)} players...")
    # Adjust perplexity for small datasets
    perplex = min(30, len(X) - 1)
    tsne = TSNE(n_components=2, perplexity=perplex, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X)

    # 4. Plot
    print("Plotting...")
    plt.figure(figsize=(14, 10))
    plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c='blue', alpha=0.6, edgecolors='k')

    # Annotate points with player names
    for i, name in enumerate(valid_player_names):
        plt.annotate(name, (X_embedded[i, 0], X_embedded[i, 1]), fontsize=9, alpha=0.8, xytext=(5, 2), textcoords='offset points')

    plt.title(f"Poker Player Style Embeddings (t-SNE) - Epoch 100\nNum Layers: {NUM_LAYERS}, Hands/Sample: {HANDS_TO_SAMPLE}")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.grid(True, alpha=0.3)
    
    output_file = "player_embeddings_map.png"
    plt.savefig(output_file)
    print(f"Done! Saved plot to {output_file}")
    plt.show()

if __name__ == "__main__":
    main()
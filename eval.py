import torch
import sqlite3
import numpy as np
import scipy.stats
from scipy.spatial.distance import cosine
from player_model import PlayerTransformer
import torch.nn.functional as F

# ==========================================
# CONFIGURATION
# ==========================================
DB_PATH = "poker_raw.db"
MODEL_PATH = "player_transformer_epoch_200.pt"
HAND_DIM = 64
HANDS_TO_SAMPLE = 50 
NUM_PLAYERS_TO_EVAL = 50  # Comparing 30x30 pairs (435 comparisons)

# HYPERPARAMETERS (MUST MATCH TRAINING)
MODEL_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 3 

# ==========================================
# 1. STRATEGIC PARSING (The Ground Truth)
# ==========================================
class StrategyProfiler:
    """
    Parses raw PHH strings to extract strategy distributions.
    We approximate 'Critical States' with two broad categories:
    1. Preflop First Action (VPIP/Fold decisions)
    2. Postflop Aggression (Check/Call vs Bet/Raise vs Fold)
    """
    def __init__(self):
        self.epsilon = 1e-6 # To prevent log(0) in KL Divergence

    def get_player_stats(self, db_path, player_name, limit=200):
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 1. Get Hand IDs and the player's seat index for those hands
        # We need seat_index to know if the player is 'p1', 'p2', etc.
        try:
            cursor.execute('''
                SELECT hand_id, seat_index 
                FROM player_hand_map 
                WHERE player_name = ?
                LIMIT ?
            ''', (player_name, limit))
            player_hands = cursor.fetchall() # List of (hand_id, seat_index)
        except sqlite3.Error as e:
            print(f"DB Error fetching map: {e}")
            conn.close()
            return None
            
        if not player_hands:
            conn.close()
            return None
            
        hand_ids = [h[0] for h in player_hands]
        # Map hand_id -> seat_index (e.g., {101: 3} means in hand 101, player is p3)
        hand_seat_map = {h[0]: h[1] for h in player_hands}
        
        # 2. Get Actions for these hands
        # We fetch all action rows for these hands, ordered by sequence
        if not hand_ids:
            conn.close()
            return None

        placeholders = ','.join('?' * len(hand_ids))
        try:
            cursor.execute(f'''
                SELECT hand_id, action_string 
                FROM actions 
                WHERE hand_id IN ({placeholders})
                ORDER BY hand_id, action_number
            ''', hand_ids)
            action_rows = cursor.fetchall()
        except sqlite3.Error as e:
            print(f"DB Error fetching actions: {e}")
            conn.close()
            return None
            
        conn.close()

        # 3. Group actions by hand to reconstruct history
        hand_histories = {}
        for hid, astr in action_rows:
            if hid not in hand_histories:
                hand_histories[hid] = []
            hand_histories[hid].append(astr)

        # 4. Parse Actions
        # State 1: Preflop (Fold, Call, Raise)
        pf_counts = {'f': 0, 'c': 0, 'r': 0}
        # State 2: Postflop (Check/Call, Bet/Raise, Fold)
        post_counts = {'passive': 0, 'aggressive': 0, 'fold': 0}

        for hid, action_list in hand_histories.items():
            # Join list into one string for easier tokenizing, or just iterate list
            # PHH string example: "p1 cbr 10" or "d db ..."
            
            # Determine who our player is in this hand string
            seat_idx = hand_seat_map.get(hid)
            if seat_idx is None: continue
            
            # Construct the identifier. PHH usually uses p1, p2. 
            # Assuming seat_index in DB corresponds to this.
            player_token = f"p{seat_idx}" 
            
            is_postflop = False
            
            # Helper to process a single action line e.g. "p1 cbr 10"
            full_hand_string = " ".join(action_list)
            tokens = full_hand_string.split()
            
            i = 0
            while i < len(tokens):
                t = tokens[i]
                
                # Street Change Detection
                if t == 'd' and i+1 < len(tokens) and tokens[i+1] == 'db':
                    is_postflop = True
                    i += 1 # skip 'db'
                
                # Player Action Detection
                elif t == player_token:
                    # The NEXT token is the action
                    if i + 1 < len(tokens):
                        act = tokens[i+1]
                        
                        # --- FOLD ---
                        if act == 'f' or act == 'fold':
                            if not is_postflop: pf_counts['f'] += 1
                            else: post_counts['fold'] += 1
                        
                        # --- CHECK / CALL ---
                        elif act in ['c', 'cc', 'call', 'k', 'check']:
                            if not is_postflop: pf_counts['c'] += 1
                            else: post_counts['passive'] += 1

                        # --- BET / RAISE ---
                        # 'cbr' usually followed by amount, 'b10', etc.
                        elif 'b' in act or 'r' in act or act == 'cbr' or 'allin' in act:
                            if not is_postflop: pf_counts['r'] += 1
                            else: post_counts['aggressive'] += 1
                        
                        # Advance past the action
                        i += 1
                
                i += 1

        # Normalize to distributions
        pf_total = sum(pf_counts.values()) + self.epsilon
        post_total = sum(post_counts.values()) + self.epsilon

        dist_preflop = np.array([pf_counts['f'], pf_counts['c'], pf_counts['r']]) / pf_total
        dist_postflop = np.array([post_counts['fold'], post_counts['passive'], post_counts['aggressive']]) / post_total

        return dist_preflop, dist_postflop

def symmetric_kl_divergence(p, q):
    """
    Computes Symmetric KL Divergence (Jensen-Shannon approximation).
    D(P, Q) = 0.5 * KL(P||Q) + 0.5 * KL(Q||P)
    """
    # Clip to avoid log(0)
    p = np.clip(p, 1e-9, 1.0)
    q = np.clip(q, 1e-9, 1.0)
    
    # Renormalize
    p /= p.sum()
    q /= q.sum()
    
    kl_pq = np.sum(p * np.log(p / q))
    kl_qp = np.sum(q * np.log(q / p))
    return 0.5 * (kl_pq + kl_qp)

# ==========================================
# 2. MODEL EMBEDDINGS
# ==========================================
def get_player_embedding(model, device, db_path, player_name):
    # Reuse the fetch logic from visualization
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT e.vector FROM hand_embeddings e
        JOIN player_hand_map m ON e.hand_id = m.hand_id
        WHERE m.player_name = ?
        LIMIT ?
    ''', (player_name, HANDS_TO_SAMPLE))
    rows = cursor.fetchall()
    conn.close()
    
    if len(rows) < HANDS_TO_SAMPLE: return None
    
    vectors = []
    for r in rows:
        vec = np.frombuffer(r[0], dtype=np.float32).copy()
        vectors.append(torch.from_numpy(vec))
    
    input_tensor = torch.stack(vectors).unsqueeze(0).to(device) # (1, 50, 64)
    
    with torch.no_grad():
        embedding = model(input_tensor)
    
    return embedding.cpu().numpy()[0]

# ==========================================
# 3. MAIN EVALUATION LOOP
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Poker Model Strategic Evaluation ---")
    
    # 1. Load Model
    model = PlayerTransformer(
        input_dim=HAND_DIM, model_dim=MODEL_DIM, 
        num_heads=NUM_HEADS, num_layers=NUM_LAYERS, output_dim=64
    ).to(device)
    
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        print(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    model.eval()
    
    # 2. Get Top Players
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(f'''
        SELECT player_name, COUNT(*) as c FROM player_hand_map 
        GROUP BY player_name ORDER BY c DESC LIMIT {NUM_PLAYERS_TO_EVAL}
    ''')
    players = [r[0] for r in cursor.fetchall()]
    conn.close()
    
    # 3. Compute Data for all players
    print(f"Computing profiles for {len(players)} players...")
    profiler = StrategyProfiler()
    
    embeddings = {}
    strategies = {} # Stores (preflop_dist, postflop_dist)
    
    valid_players = []
    
    for p in players:
        # Get Vector
        emb = get_player_embedding(model, device, DB_PATH, p)
        if emb is None: continue
        
        # Get Strategy Stats
        stats = profiler.get_player_stats(DB_PATH, p)
        if stats is None: continue
        
        embeddings[p] = emb
        strategies[p] = stats
        valid_players.append(p)
        
    print(f"Successfully profiled {len(valid_players)} players.")
    
    # 4. Pairwise Comparisons
    ground_truth_distances = []
    vector_distances = []
    
    print("Running pairwise comparisons...")
    for i in range(len(valid_players)):
        for j in range(i + 1, len(valid_players)):
            p1 = valid_players[i]
            p2 = valid_players[j]
            
            # A. Calculate Vector Distance (Cosine Distance)
            v_dist = cosine(embeddings[p1], embeddings[p2])
            
            # B. Calculate Strategic Distance (Average KL Divergence)
            kl_pre = symmetric_kl_divergence(strategies[p1][0], strategies[p2][0])
            kl_post = symmetric_kl_divergence(strategies[p1][1], strategies[p2][1])
            strat_dist = (kl_pre + kl_post) / 2.0
            
            vector_distances.append(v_dist)
            ground_truth_distances.append(strat_dist)
            
    # 5. Spearman Correlation
    print("\n--- RESULTS ---")
    if len(vector_distances) < 10:
        print("Not enough comparisons to calculate correlation.")
        return

    corr, p_value = scipy.stats.spearmanr(ground_truth_distances, vector_distances)
    
    print(f"Pairs Compared: {len(vector_distances)}")
    print(f"Spearman Rank Correlation: {corr:.4f}")
    print(f"P-Value: {p_value:.4e}")
    
    if corr > 0.3:
        print("\nSUCCESS: Moderate to Strong positive correlation.")
        print("The vector space accurately reflects strategic differences.")
    elif corr > 0.1:
        print("\nPARTIAL SUCCESS: Weak positive correlation.")
        print("The model captures some strategy, but might be noisy.")
    else:
        print("\nFAILURE: No correlation found.")
        print("The embeddings do not map to these specific strategic metrics.")

if __name__ == "__main__":
    main()
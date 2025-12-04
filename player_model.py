import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sqlite3
import numpy as np
import random
import struct
import json

    # Hyperparams
HAND_DIM = 64        # Dimension of vector from Stage 1 (Check your Autoencoder output)
HANDS_PER_SAMPLE = 50 # INCREASED: 50 hands gives much better context than 20
EMBEDDING_DIM = 64   # Size of final Player Vector

# ==========================================
# 1. THE DATASET (SQL + Sampling Logic)
# ==========================================
class PlayerTripletDataset(Dataset):
    def __init__(self, db_path, min_hands=100, hands_per_sample=10, hand_dim=64):
        """
        Args:
            db_path: Path to sqlite database
            min_hands: Minimum hands a player needs to be included
            hands_per_sample: Number of hands to feed into the Transformer (Sequence Length)
            hand_dim: Dimension of the vectors from Stage 1 (Autoencoder)
        """
        self.db_path = db_path
        self.hands_per_sample = hands_per_sample
        self.hand_dim = hand_dim
        
        # Connect to DB to build the index of valid players
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()
        
        print("Indexing players with sufficient history...")
        # Get list of valid players
        self.cursor.execute(f'''
            SELECT player_name, COUNT(hand_id) as hand_cnt 
            FROM player_hand_map 
            GROUP BY player_name 
            HAVING hand_cnt > {min_hands}
        ''')
        self.valid_players = [row[0] for row in self.cursor.fetchall()]
        print(f"Found {len(self.valid_players)} valid players.")
        
        # Pre-fetch hand IDs for each player to speed up __getitem__
        # Dictionary: {player_name: [hand_id1, hand_id2, ...]}
        self.player_hand_index = {}
        
        print("Building player hand index (this might take a moment)...")
        # We need to join with hand_embeddings to ensure we only index hands that actually have vectors
        # (In case some hands failed encoding in Stage 1)
        query = '''
            SELECT m.player_name, m.hand_id 
            FROM player_hand_map m
            JOIN hand_embeddings e ON m.hand_id = e.hand_id
        '''
        self.cursor.execute(query)
        
        raw_data = self.cursor.fetchall()
        for p_name, h_id in raw_data:
            if p_name in self.valid_players: # Only store if valid
                if p_name not in self.player_hand_index:
                    self.player_hand_index[p_name] = []
                self.player_hand_index[p_name].append(h_id)
        
        # Filter again to ensure the index actually populated > min_hands (due to the join)
        self.valid_players = [p for p in self.valid_players if len(self.player_hand_index.get(p, [])) > min_hands]
        
        self.conn.close()

    def _fetch_vectors(self, hand_ids):
        """Helper to fetch binary blobs and convert to Tensor."""
        if not hand_ids:
            return torch.zeros(self.hands_per_sample, self.hand_dim)

        # Re-open connection per thread/worker safety
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        placeholders = ','.join('?' * len(hand_ids))
        cursor.execute(f"SELECT vector FROM hand_embeddings WHERE hand_id IN ({placeholders})", hand_ids)
        rows = cursor.fetchall()
        conn.close()
        
        vectors = []
        for r in rows:
            # Deserialize BLOB -> Numpy -> Tensor
            # FIX: Added .copy() to make the array writable and satisfy PyTorch
            vec = np.frombuffer(r[0], dtype=np.float32).copy()
            vectors.append(torch.from_numpy(vec))
            
        if not vectors:
             return torch.zeros(self.hands_per_sample, self.hand_dim)

        # Stack into (Seq_Len, Hidden_Dim)
        return torch.stack(vectors)

    def __len__(self):
        return len(self.valid_players)

    def __getitem__(self, idx):
        """
        Returns:
            anchor_stack: (Hands_Per_Sample, Hand_Dim)
            positive_stack: (Hands_Per_Sample, Hand_Dim)
            negative_stack: (Hands_Per_Sample, Hand_Dim)
        """
        # 1. Select Anchor Player
        anchor_player = self.valid_players[idx]
        anchor_hands = self.player_hand_index[anchor_player]
        
        # 2. Select Negative Player (Random different player)
        neg_player = anchor_player
        while neg_player == anchor_player:
            neg_player = random.choice(self.valid_players)
        neg_hands = self.player_hand_index[neg_player]
        
        # 3. Sample Hand IDs
        # We need 2 sets for Anchor (Anchor set + Positive set) and 1 set for Negative
        # Ensure we have enough hands to sample without replacement if possible
        
        # Anchor Samples (2 * K)
        if len(anchor_hands) >= 2 * self.hands_per_sample:
            anchor_sample_ids = random.sample(anchor_hands, 2 * self.hands_per_sample)
        else:
            # Replacement if not enough (edge case, though min_hands check handles most)
            anchor_sample_ids = random.choices(anchor_hands, k=2 * self.hands_per_sample)
            
        anchor_ids = anchor_sample_ids[:self.hands_per_sample]
        positive_ids = anchor_sample_ids[self.hands_per_sample:]
        
        # Negative Samples (1 * K)
        if len(neg_hands) >= self.hands_per_sample:
            negative_ids = random.sample(neg_hands, self.hands_per_sample)
        else:
            negative_ids = random.choices(neg_hands, k=self.hands_per_sample)
            
        # 4. Fetch Vectors
        anchor_vecs = self._fetch_vectors(anchor_ids)
        positive_vecs = self._fetch_vectors(positive_ids)
        negative_vecs = self._fetch_vectors(negative_ids)
        
        return anchor_vecs, positive_vecs, negative_vecs

# ==========================================
# 2. THE MODEL (Transformer Encoder)
# ==========================================
class PlayerTransformer(nn.Module):
    def __init__(self, input_dim=64, model_dim=128, num_heads=4, num_layers=2, output_dim=64):
        super(PlayerTransformer, self).__init__()
        
        # Project Hand Vector to Model Dimension
        self.embedding_projection = nn.Linear(input_dim, model_dim)
        
        # Learnable "CLS" token to aggregate the set
        # Shape: (1, 1, model_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, model_dim))
        
        # Transformer Encoder Layer
        # batch_first=True expects (Batch, Seq, Feature)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=num_heads, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Final Projection to Player Vector Size
        self.head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Linear(model_dim, output_dim)
        )
        
    def forward(self, x):
        """
        x shape: (Batch_Size, Num_Hands, Hand_Dim)
        """
        batch_size = x.size(0)
        
        # 1. Project input (Batch, Seq, Hand_Dim) -> (Batch, Seq, Model_Dim)
        x = self.embedding_projection(x)
        
        # 2. Prepend CLS token
        # Expand CLS to match batch size: (Batch, 1, Model_Dim)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) # (Batch, Seq+1, Model_Dim)
        
        # 3. Pass through Transformer
        # Note: We do NOT use positional encodings because a player's style 
        # is a "Set" of hands, not a specific ordered sequence.
        x = self.transformer_encoder(x)
        
        # 4. Extract CLS token output (index 0)
        cls_output = x[:, 0, :]
        
        # 5. Final Projection
        player_vector = self.head(cls_output)
        
        # Normalize for Triplet Loss (cosine similarity logic)
        player_vector = nn.functional.normalize(player_vector, p=2, dim=1)
        
        return player_vector

# ==========================================
# 3. TRAINING LOOP
# ==========================================
def train_player_model(db_path, num_epochs=20, batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    
    # 1. Setup Data
    dataset = PlayerTripletDataset(
        db_path, 
        min_hands=100, 
        hands_per_sample=HANDS_PER_SAMPLE, 
        hand_dim=HAND_DIM
    )
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # 2. Setup Model
    model = PlayerTransformer(
        input_dim=HAND_DIM,
        model_dim=128,
        num_heads=4,
        num_layers=3,
        output_dim=EMBEDDING_DIM
    ).to(device)
    
    # 3. Setup Loss & Optimizer
    criterion = nn.TripletMarginLoss(margin=1.0, p=2)
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    # ADDED: Scheduler to break plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    # Track metrics
    history = {
        'epoch_loss': [],
        'batch_loss': []
    }

    # 4. Loop
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        
        for batch_idx, (anchor_hands, pos_hands, neg_hands) in enumerate(dataloader):
            anchor_hands = anchor_hands.to(device)
            pos_hands = pos_hands.to(device)
            neg_hands = neg_hands.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass for all 3 (Shared Weights)
            anchor_vec = model(anchor_hands)
            pos_vec = model(pos_hands)
            neg_vec = model(neg_hands)
            
            loss = criterion(anchor_vec, pos_vec, neg_vec)
            
            loss.backward()
            optimizer.step()
            
            loss_val = loss.item()
            total_loss += loss_val
            history['batch_loss'].append(loss_val)
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Step [{batch_idx}/{len(dataloader)}] Loss: {loss_val:.4f}")
                
        avg_loss = total_loss / len(dataloader)
        history['epoch_loss'].append(avg_loss)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
        
        # Step the scheduler
        scheduler.step(avg_loss)
        
        # Save complete checkpoint (Model + Optimizer + History)
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'history': history
        }
        torch.save(checkpoint, f"player_transformer_epoch_{epoch+1}.pt")
        
        # Save separate JSON for easy plotting
        with open("training_history.json", "w") as f:
            json.dump(history, f)
        print("Saved training_history.json")

if __name__ == "__main__":
    DB_PATH = "poker_raw.db" # Update path if needed
    train_player_model(DB_PATH, num_epochs=1000)
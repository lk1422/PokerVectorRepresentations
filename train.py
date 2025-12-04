import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import sqlite3
import json
import os
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import random

# Import your tokenizer
from tokenizer import PokerTokenizer

# ==========================================
# 1. CONFIGURATION
# ==========================================
DB_PATH = 'poker_raw.db'
CHECKPOINT_DIR = './checkpoints'
BATCH_SIZE = 32
EMBEDDING_DIM = 64
HIDDEN_DIM = 64    # Size of the "Hand Vector"
NUM_LAYERS = 1      
LEARNING_RATE = 0.001
EPOCHS = 10
MAX_SEQ_LEN = 100
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
# Test split is remainder (0.1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. DATASET CLASS
# ==========================================
class PokerHandDataset(Dataset):
    def __init__(self, db_path, tokenizer, max_len=100):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.data = []
        
        print("Loading hands from database...")
        self._load_from_db(db_path)
        print(f"Loaded {len(self.data)} valid hands.")

    def _load_from_db(self, db_path):
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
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
                    self._process_and_store(current_actions)
                current_hand_id = hand_id
                current_actions = []
            
            current_actions.append(action_str)
            
        if current_actions:
            self._process_and_store(current_actions)
        conn.close()

    def _process_and_store(self, actions_list):
        tokens = self.tokenizer.tokenize_hand(actions_list, starting_pot=0)
        
        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]
            
        if len(tokens) > 5:
            self.data.append(tokens)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.long)

def collate_fn(batch):
    padded_batch = pad_sequence(batch, batch_first=True, padding_value=0)
    return padded_batch

# ==========================================
# 3. ENCODER-DECODER MODEL
# ==========================================
class PokerAutoencoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers):
        super(PokerAutoencoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # --- ENCODER ---
        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # --- DECODER ---
        self.decoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        
        # Encoder -> Context Vector (hidden state)
        _, (hidden, cell) = self.encoder(embedded)
        
        # Decoder
        # Using Teacher Forcing (feeding actual embedded input sequence)
        # initialized with the Encoder's hidden state.
        dec_output, _ = self.decoder(embedded, (hidden, cell))
        
        logits = self.fc(dec_output)
        return logits

    def get_hand_vector(self, x):
        embedded = self.embedding(x)
        _, (hidden, cell) = self.encoder(embedded)
        return hidden[-1]

# ==========================================
# 4. UTILS (Sanity Check & Saving)
# ==========================================
def save_checkpoint(model, optimizer, epoch, loss, history, path):
    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)
        
    filename = f"{path}/autoencoder_epoch_{epoch}.pt"
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'history': history
    }, filename)
    print(f"Model saved to {filename}")

def sanity_check(model, dataset, tokenizer, device, num_samples=3):
    """
    Picks random hands, runs them through the model, and prints 
    the Input vs Reconstruction side-by-side.
    """
    model.eval()
    print("\n" + "="*60)
    print("SANITY CHECK: RECONSTRUCTION")
    print("="*60)
    
    indices = random.sample(range(len(dataset)), num_samples)
    
    with torch.no_grad():
        for i in indices:
            input_tensor = dataset[i].unsqueeze(0).to(device)
            
            inputs = input_tensor[:, :-1]
            targets = input_tensor[:, 1:]
            
            logits = model(inputs)
            predictions = torch.argmax(logits, dim=-1)
            
            def decode(ids):
                tokens = [tokenizer.id_to_token.get(idx, '?') for idx in ids if idx != 0]
                return " -> ".join(tokens)

            orig_seq = inputs[0].cpu().numpy()
            target_seq = targets[0].cpu().numpy()
            pred_seq = predictions[0].cpu().numpy()
            
            print(f"Sample Index: {i}")
            print(f"Original:      {decode(orig_seq)}")
            print(f"Target (Next): {decode(target_seq)}")
            print(f"Reconstructed: {decode(pred_seq)}")
            print("-" * 60)

def evaluate(model, data_loader, criterion):
    """
    Returns average loss and accuracy (ignoring padding).
    """
    model.eval()
    total_loss = 0
    correct_tokens = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            
            logits = model(inputs)
            
            # 1. Loss Calculation
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            total_loss += loss.item()
            
            # 2. Accuracy Calculation
            preds = torch.argmax(logits, dim=-1) # [Batch, Seq_Len]
            
            # Mask: True where target is NOT padding (0)
            mask = targets != 0
            
            # Count correct predictions only where mask is True
            correct = (preds == targets) & mask
            
            correct_tokens += correct.sum().item()
            total_tokens += mask.sum().item()
            
    avg_loss = total_loss / len(data_loader)
    
    # Avoid division by zero
    accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0.0
            
    return avg_loss, accuracy

# ==========================================
# 5. MAIN LOOP
# ==========================================
def main():
    tokenizer = PokerTokenizer()
    vocab_size = len(tokenizer.vocab) + 100
    
    print("Initializing Dataset...")
    full_dataset = PokerHandDataset(DB_PATH, tokenizer, max_len=MAX_SEQ_LEN)
    
    total_size = len(full_dataset)
    train_size = int(TRAIN_SPLIT * total_size)
    val_size = int(VAL_SPLIT * total_size)
    test_size = total_size - train_size - val_size
    
    train_data, val_data, test_data = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    print(f"Split: Train({len(train_data)}), Val({len(val_data)}), Test({len(test_data)})")
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    model = PokerAutoencoder(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    print("\nStarting Training...")
    print("-" * 30)
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        
        for batch in progress_bar:
            batch = batch.to(device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validate (Loss + Accuracy)
        avg_val_loss, val_acc = evaluate(model, val_loader, criterion)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch} Results:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss:   {avg_val_loss:.4f}")
        print(f"  Val Acc:    {val_acc:.2%}")
        
        if epoch % 2 == 0 or epoch == EPOCHS:
            save_checkpoint(model, optimizer, epoch, avg_val_loss, history, CHECKPOINT_DIR)

    print("\nTraining Complete.")
    print("-" * 30)
    
    # Final Test Evaluation
    print("Running Final Evaluation on Test Set...")
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"Final Test Loss:     {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_acc:.2%}")
    
    # Sanity Check
    sanity_check(model, test_data, tokenizer, device, num_samples=3)

if __name__ == "__main__":
    main()
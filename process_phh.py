import sqlite3
import tomllib as toml
import json
from pathlib import Path

DB_NAME    = 'poker_raw.db'
TARGET_DIR = './handhq' 

def process_phh_file(file_path, conn):
    """Parses a single .phhs file (which may contain multiple hands) and inserts into DB."""
    try:
        with open(file_path, "rb") as f:
            full_file_data = toml.load(f)
    except Exception as e:
        print(f"Skipping {file_path}: Could not parse TOML ({e})")
        return

    cursor = conn.cursor()

    for local_id, data in full_file_data.items():
        
        # 1. Skip non-NT variants
        if data.get("variant") != "NT":
            continue

        external_hand_no = str(data.get("hand", local_id))
        
        # Check if hand already exists
        existing = cursor.execute(
            "SELECT 1 FROM hands WHERE external_hand_no = ? AND source_file = ?", 
            (external_hand_no, str(file_path))
        ).fetchone()
        
        if existing:
            continue

        # -- INSERT HAND --
        try:
            cursor.execute('''
                INSERT INTO hands (
                    phh_id, external_hand_no, variant, 
                    year, month, day, time, time_zone,
                    venue, table_name,
                    currency_symbol, min_bet, ante_trimming_status,
                    antes_raw, blinds_or_straddles_raw, players, source_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                local_id,
                external_hand_no,
                data.get("variant"),
                data.get("year"),
                data.get("month"),
                data.get("day"),
                str(data.get("time")),
                data.get("time_zone_abbreviation", "UTC"),
                data.get("venue"),
                data.get("table"),
                data.get("currency_symbol", "$"),
                data.get("min_bet"),
                1 if data.get("ante_trimming_status") else 0,
                json.dumps(data.get("antes", [])),
                json.dumps(data.get("blinds_or_straddles", data.get("blinds", []))),
                json.dumps(data.get("players", [])), # <--- ADDED: Dump players list to JSON
                str(file_path)
            ))
            
            hand_db_id = cursor.lastrowid

            # -- INSERT PLAYERS (RELATIONAL MAP) --
            p_names = data.get("players", [])
            p_stacks = data.get("starting_stacks", data.get("stacks", [0] * len(p_names)))
            p_winnings = data.get("winnings", [0] * len(p_names))
            p_seats = data.get("seats", [0] * len(p_names))

            for idx, (name, stack, win, seat) in enumerate(zip(p_names, p_stacks, p_winnings, p_seats)):
                cursor.execute('''
                    INSERT INTO player_hand_map (
                        hand_id, player_name, seat_number, seat_index, 
                        starting_stack, winnings
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (hand_db_id, name, seat, idx, stack, win))

            # -- INSERT ACTIONS --
            actions = data.get("actions", [])
            for idx, action_str in enumerate(actions):
                cursor.execute('''
                    INSERT INTO actions (hand_id, action_number, action_string)
                    VALUES (?, ?, ?)
                ''', (hand_db_id, idx, action_str))
            
        except Exception as e:
            print(f"Error inserting hand {external_hand_no} in {file_path}: {e}")

def process_directory():
    conn = sqlite3.connect(DB_NAME)
    root_path = Path(TARGET_DIR)
    
    if not root_path.exists():
        print(f"Directory '{TARGET_DIR}' not found.")
        return

    print(f"Scanning '{TARGET_DIR}' for .phhs files...")
    phh_files = list(root_path.rglob("*.phhs"))
    print(f"Found {len(phh_files)} files. Processing...")

    count = 0
    for file_path in phh_files:
        process_phh_file(file_path, conn)
        count += 1
        if count % 10 == 0:
            print(f"Processed {count} files...")
            conn.commit()

    conn.commit()
    conn.close()
    print("Done.")

if __name__ == "__main__":
    process_directory()
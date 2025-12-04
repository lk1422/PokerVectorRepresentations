import sqlite3

def create_db():
    db_name = "poker_raw.db"
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    # ==========================================
    # 1. SCHEMA DEFINITION
    # ==========================================

    # TABLE 1: HANDS (Game Metadata & Config)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS hands (
            hand_id INTEGER PRIMARY KEY AUTOINCREMENT,
            phh_id TEXT,             
            external_hand_no TEXT,   
            variant TEXT,
            
            -- Time & Venue
            year INTEGER,
            month INTEGER,
            day INTEGER,
            time TEXT,
            time_zone TEXT,
            venue TEXT,
            table_name TEXT,

            -- Currency & Limits
            currency_symbol TEXT,
            min_bet REAL,
            ante_trimming_status INTEGER, 

            -- Storing arrays as JSON strings
            antes_raw TEXT,             
            blinds_or_straddles_raw TEXT,
            players TEXT,               -- <--- ADDED: JSON List of player IDs/Names
            
            source_file TEXT
        )
    ''')

    # TABLE 2: ACTIONS (Sequence of events)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS actions (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT,
            hand_id INTEGER,
            action_number INTEGER,
            action_string TEXT,
            
            FOREIGN KEY(hand_id) REFERENCES hands(hand_id)
        )
    ''')

    # TABLE 3: PLAYER_HAND_MAP (Players specific to this hand)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS player_hand_map (
            map_id INTEGER PRIMARY KEY AUTOINCREMENT,
            hand_id INTEGER,
            player_name TEXT,
            seat_number INTEGER,     
            seat_index INTEGER,       
            starting_stack REAL,     
            winnings REAL,            
            
            FOREIGN KEY(hand_id) REFERENCES hands(hand_id)
        )
    ''')
    
    conn.commit()
    conn.close()
    print("Database schema updated.")

if __name__ == "__main__":
    create_db()
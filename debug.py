import sqlite3
import numpy as np
from eval import StrategyProfiler

DB_PATH = "poker_raw.db"

def main():
    print("--- DEBUGGING STRATEGY PROFILER ---")
    profiler = StrategyProfiler()
    
    # Get top 5 players
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT player_name, COUNT(*) as c FROM player_hand_map 
        GROUP BY player_name ORDER BY c DESC LIMIT 5
    ''')
    players = [r[0] for r in cursor.fetchall()]
    conn.close()
    
    print(f"{'PLAYER':<15} | {'PREFLOP (Fold/Call/Raise)':<30} | {'POSTFLOP (Fold/CheckCall/BetRaise)':<35}")
    print("-" * 90)
    
    for p in players:
        stats = profiler.get_player_stats(DB_PATH, p, limit=100)
        if stats is None:
            print(f"{p:<15} | {'NO DATA':<30} | {'NO DATA'}")
            continue
            
        pre, post = stats
        
        # Format strings
        pre_str = f"{pre[0]:.2f} / {pre[1]:.2f} / {pre[2]:.2f}"
        post_str = f"{post[0]:.2f} / {post[1]:.2f} / {post[2]:.2f}"
        
        print(f"{p:<15} | {pre_str:<30} | {post_str:<35}")

    print("\nINTERPRETATION GUIDE:")
    print("1. If all stats are 0.00 or 1.00 -> The parsing logic in eval.py is broken.")
    print("2. If all players look EXACTLY the same -> Your dataset lacks variety.")
    print("3. If players look distinct here -> The model is learning hidden features (bet sizing, timing, etc).")

if __name__ == "__main__":
    main()

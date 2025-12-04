import re

class PokerTokenizer:
    def __init__(self):
        # 1. Define the Vocabulary
        self.vocab = {
            "[PAD]": 0,         # Padding for batching
            "[UNK]": 1,         # Unknown action
            "[START]": 2,       # Start of hand
            
            # Game States
            "STAGE_PREFLOP": 3,
            "STAGE_FLOP": 4,
            "STAGE_TURN": 5,
            "STAGE_RIVER": 6,
            "STAGE_SHOWDOWN": 7,

            # Card Events
            "DEAL_HOLE": 8,     # Dealing cards to players
            "DEAL_BOARD": 9,    # Flop/Turn/River cards appearing
            "CARD_UNKNOWN": 10, # For '?' or hidden cards

            # Passive Actions
            "ACT_FOLD": 11,
            "ACT_CHECK": 12,
            "ACT_CALL": 13,
            
            # Aggressive Actions
            "ACT_BET_SMALL": 14,   # < 40% pot
            "ACT_BET_MED": 15,     # 40% - 75% pot
            "ACT_BET_LARGE": 16,   # 75% - 120% pot
            "ACT_BET_OVER": 17,    # > 120% pot (Overbet)
            "ACT_RAISE": 18,       # Generic Raise
            "ACT_ALLIN": 19,       # All-in move
            
            # Meta
            "POST_BLIND": 20,
            "POST_ANTE": 21,
            "RETURN_UNCONTESTED": 22, 
            
            # End of Hand
            "SHOW_HAND": 23,
            "MUCK_HAND": 24,
            "WIN_POT": 25,
            
            # Structural
            "ROUND_OVER": 26,

            # New PHH Actions
            "ACT_BRING_IN": 27,   # 'pb'
            "ACT_STAND_PAT": 28,  # 'sd' with no cards
            "ACT_DISCARD": 29     # 'sd' with cards
        }

        # 2. Add 52 Cards to Vocabulary
        self.ranks = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
        self.suits = ['h', 'd', 'c', 's'] # Hearts, Diamonds, Clubs, Spades
        
        next_id = 30
        for r in self.ranks:
            for s in self.suits:
                card_token = r + s
                self.vocab[card_token] = next_id
                next_id += 1
        
        # Reverse mapping for decoding
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        
    def _get_bet_bucket(self, amount, current_pot, is_allin=False):
        """Categorizes bet sizes relative to the pot."""
        if is_allin: return "ACT_ALLIN"
        if current_pot == 0: return "ACT_BET_SMALL" # Edge case
        
        ratio = amount / current_pot
        
        if ratio < 0.40: return "ACT_BET_SMALL"
        if ratio < 0.75: return "ACT_BET_MED"
        if ratio < 1.20: return "ACT_BET_LARGE"
        if ratio >= 10.0: return "ACT_ALLIN" 
        return "ACT_BET_OVER"
    
    def _is_card(self, token):
        """Helper to check if a token string represents a valid card."""
        return bool(re.match(r"^[2-9TJQKA][cdhs]$", token) or token == '??' or '?' in token)

    def tokenize_hand(self, actions, starting_pot=0):
        """
        Parses poker actions into a list of Integer IDs according to PHH spec.
        """
        # --- Pre-processing: Combine list and strip comments ---
        if isinstance(actions, list):
            # Join list elements with space
            full_text = " ".join(actions)
        else:
            full_text = actions
        
        # Strip comments: Remove anything after '#'
        # Regex: Find '#' and remove it and everything following it, but keep newlines/spaces intact for splitting
        clean_text = re.sub(r'#.*', '', full_text)
        
        # Split into raw tokens
        raw_actions = clean_text.strip().split()
        
        tokens = [self.vocab["[START]"]]
        
        # Pot tracking
        pot = starting_pot if starting_pot > 0 else 1.5 
        current_street_max_bet = 0 
        
        i = 0
        while i < len(raw_actions):
            action = raw_actions[i]
            
            # --- DEALER ACTIONS (VI-C1, VI-C2) ---
            if action == 'd':
                if i + 1 < len(raw_actions):
                    next_part = raw_actions[i+1]
                    
                    if next_part == 'db':
                        # VI-C1: d db card(s) (Board Dealing)
                        if len(tokens) > 1: 
                            tokens.append(self.vocab["ROUND_OVER"])
                        
                        tokens.append(self.vocab["DEAL_BOARD"])
                        current_street_max_bet = 0 # Reset betting for new street
                        i += 2
                        
                        # Consume all following card tokens
                        while i < len(raw_actions):
                            # Check for combined cards e.g. "7c6sQs"
                            card_chunk = raw_actions[i]
                            if len(card_chunk) > 3 and not self._is_card(card_chunk):
                                # Likely "7c6sQs" format
                                parsed_cards = [card_chunk[j:j+2] for j in range(0, len(card_chunk), 2)]
                                for card in parsed_cards:
                                    tokens.append(self.vocab.get(card, self.vocab["[UNK]"]))
                                i += 1
                                break # Assuming db only has one chunk of cards usually
                            elif self._is_card(card_chunk):
                                tokens.append(self.vocab.get(card_chunk, self.vocab["[UNK]"]))
                                i += 1
                            else:
                                break # Not a card, stop consuming
                        continue
                            
                    elif next_part == 'dh':
                        # VI-C2: d dh pn card(s) (Hole Dealing)
                        tokens.append(self.vocab["DEAL_HOLE"])
                        i += 2
                        # Skip player token "pn" if present immediately
                        if i < len(raw_actions) and raw_actions[i].startswith('p'):
                            i += 1
                        continue

            # --- PLAYER ACTIONS ---
            
            # VI-C7: cbr amount (Complete, Bet, Raise)
            elif action == 'cbr':
                if i + 1 < len(raw_actions):
                    try:
                        amount = float(raw_actions[i+1])
                        # Look for optional 'allin' text flag in original input if implied
                        is_allin = False 
                        # (Simple heuristic for allin based on large size handled in bucket)

                        if amount == 0:
                            tokens.append(self.vocab["ACT_CHECK"])
                        elif amount <= current_street_max_bet:
                            tokens.append(self.vocab["ACT_CALL"])
                            pot += amount
                        else:
                            # Bet or Raise
                            if current_street_max_bet == 0:
                                bucket = self._get_bet_bucket(amount, pot, is_allin)
                                tokens.append(self.vocab[bucket])
                            else:
                                tokens.append(self.vocab["ACT_RAISE"])
                            
                            current_street_max_bet = amount
                            pot += amount
                        
                        i += 2 
                        continue
                    except ValueError:
                        pass

            # VI-C6: cc (Check or Call)
            elif action == 'cc' or action == 'c' or action == 'call':
                call_cost = max(current_street_max_bet, 0)
                
                # Handling "limp" case logic from previous iterations just in case
                if call_cost == 0 and len(tokens) < 15 and "DEAL_BOARD" not in [self.id_to_token.get(t) for t in tokens]:
                     call_cost = 1.0

                if call_cost == 0:
                    tokens.append(self.vocab["ACT_CHECK"])
                else:
                    tokens.append(self.vocab["ACT_CALL"])
                    pot += call_cost
                
            # VI-C5: f (Fold)
            elif action == 'f' or action == 'fold':
                tokens.append(self.vocab["ACT_FOLD"])

            # VI-C4: pb (Bring-in)
            elif action == 'pb':
                tokens.append(self.vocab["ACT_BRING_IN"])
                # Note: 'pb' implies a forced bet amount, but PHH grammar doesn't provide it inline.
                # We assume pot logic handles it elsewhere or we ignore exact pot calc for this token.

            # VI-C3: sd [card(s)] (Stand Pat or Discard)
            elif action == 'sd':
                # Check for arguments (cards)
                has_cards = False
                temp_i = i + 1
                while temp_i < len(raw_actions) and self._is_card(raw_actions[temp_i]):
                    has_cards = True
                    temp_i += 1
                
                if has_cards:
                    tokens.append(self.vocab["ACT_DISCARD"])
                    # Consume cards will happen in general card loop or we consume here
                    # Let's let the main loop pick up the cards in next iterations?
                    # No, better to consume to keep structure clear
                    i += 1
                    while i < len(raw_actions) and self._is_card(raw_actions[i]):
                        tokens.append(self.vocab.get(raw_actions[i], self.vocab["[UNK]"]))
                        i += 1
                    continue
                else:
                    tokens.append(self.vocab["ACT_STAND_PAT"])
            
            # VI-C8: sm [card(s)] (Show or Muck)
            elif action == 'sm':
                # Check for arguments (cards)
                has_cards = False
                temp_i = i + 1
                while temp_i < len(raw_actions) and self._is_card(raw_actions[temp_i]):
                    has_cards = True
                    temp_i += 1
                
                if has_cards:
                    tokens.append(self.vocab["SHOW_HAND"])
                    i += 1
                    while i < len(raw_actions) and self._is_card(raw_actions[i]):
                        tokens.append(self.vocab.get(raw_actions[i], self.vocab["[UNK]"]))
                        i += 1
                    continue
                else:
                    tokens.append(self.vocab["MUCK_HAND"])

            # Explicit check 'k' or 'check' (legacy support)
            elif action.startswith('k') or action == 'check':
                tokens.append(self.vocab["ACT_CHECK"])
                
            # Legacy 'b' support (b100)
            elif action.startswith('b') and len(action) > 1 and action[1].isdigit():
                try:
                    amount = float(action[1:])
                    bucket = self._get_bet_bucket(amount, pot)
                    tokens.append(self.vocab[bucket])
                    pot += amount
                    current_street_max_bet = amount
                except:
                    pass

            # Loose Cards (Catch-all for cards not consumed by actions)
            elif self._is_card(action):
                tokens.append(self.vocab.get(action, self.vocab["[UNK]"]))
                
            # Unknown Cards
            elif '?' in action:
                tokens.append(self.vocab["CARD_UNKNOWN"])

            i += 1
            
        return tokens

if __name__ == "__main__":
    tokenizer = PokerTokenizer()
    # Test based on Spec
    test_cases = [
        "d dh p1 Ah Ks",        # Deal Hole
        "p1 pb",                # Bring-in
        "p2 cbr 10",            # Bet/Raise
        "p3 cc",                # Call (if facing bet)
        "d db 7c6sQs",          # Deal Board
        "p1 cc",                # Check (if facing 0)
        "p1 sd",                # Stand Pat
        "p2 sd Ah",             # Discard Ah
        "p3 sm Ah Ks",          # Show Hand
        "p4 sm"                 # Muck Hand
    ]
    
    print("Testing PHH Spec compliance...")
    tokens = tokenizer.tokenize_hand(test_cases)
    readable = [tokenizer.id_to_token[t] for t in tokens]
    print(f"Result: {readable}")
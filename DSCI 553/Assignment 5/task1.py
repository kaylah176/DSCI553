""" 
Bloom Filtering - Goal: Estimate whether the user_id in the data stream has shown before
Find proper hash functions and the number of hash functions in the Bloom Filtering algorithm 
- 8 hash functions of the form ((a·x + b) % 999983) % 69997 with varied (a, b) pairs 
- FPR calculation: processes users one by one within each batch, updating previous_users and the bit array as it goes; FPR = FP / (FP + TN) for truly new users only 
- With ~3000 total users and m = 69997, the expected FPR stays well below 0.5 throughout all 30 batches 
- myhashs (s) returns a list of 8 hash values as required by the grader 
"""
import sys 
import binascii
from blackbox import BlackBox 

## Global constants ---------------------------
BIT_ARRAY_SIZE = 69997
PRIME = 999983 # prime larger than BIT_ARRAY_SIZE for good distribution 

# (a, b) pairs for eight independent hash functions f(x) = ((a*x + b) % PRIME) % m
HASH_PARAMS = [
    (3, 7), (7, 11), (11, 13), (13, 17), 
    (17, 19), (19, 23), (23, 29), (29, 31), 
]

# Hash function ------------------------------
def myhashs(s): 
    """
    Convert a user_id string to a list of hash values. 
    Returns a list of length = len(HASH_PARAMS), one value per hash function. 
    """
    
    x = int(binascii.hexlify(s.encode('utf8')), 16)
    return [((a * x + b) % PRIME) % BIT_ARRAY_SIZE for a, b in HASH_PARAMS]

# Main task logic ---------------------------
def run(input_filename, stream_size, num_of_asks, output_filename): 
    bx = BlackBox()
    
    bit_array = [0] * BIT_ARRAY_SIZE # global bloom-filter bit array
    previous_users = set()
    results = []
    
    for batch_idx in range(num_of_asks):
        stream_users = bx.ask(input_filename, stream_size)
        
        fp = 0 # false positives (filter says YES, but user is actually new) 
        tn = 0 # true negatives (filter says NO, and user is actually new) 
        
        for user in stream_users: 
            hash_vals = myhashs(user) 
            predicted_seen = all(bit_array[h] == 1 for h in hash_vals)
            actually_new = user not in previous_users 
            
            if actually_new:
                # Edge case: duplicate within same batch - once added to 
                # previous_users, later occurrences in this batch are treated 
                # as 'seen' (TP) which is correct; they are NOT double counted 
                if predicted_seen: 
                    fp += 1 # bloom filter lied -> false positive 
                    
                else: 
                    tn += 1 # bloom filter correct -> true negative 
                    
                # Update filter and ground-truth set for future look-ups 
                previous_users.add(user)
                for h in hash_vals:
                    bit_array[h] = 1
        # Edge Case:         
        # If user was already seen: TP (correct positive) - skip for FPR 
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0 
        results.append((batch_idx, fpr)) 
    
    # Write output CSV 
    with open(output_filename, 'w') as f: 
        f.write("Time, FPR\n") 
        for time, fpr in results: 
            f.write(f"{time},{fpr}\n") 
            
if __name__ == "__main__":
    input_filename  = sys.argv[1]
    stream_size     = int(sys.argv[2])
    num_of_asks     = int(sys.argv[3])
    output_filename = sys.argv[4]
    run(input_filename, stream_size, num_of_asks, output_filename)
    

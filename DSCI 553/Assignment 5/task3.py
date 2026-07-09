"""
Task 3 - Reservoir Sampling 
- random.seed(553) placed only in the main function as required 
- First 100 users fill the reservoir directly; user n(n > 100) is kept with probability 100/n using random.random()
- Replacement index chosen with random.randint(0, 99) - no mode operator used 
- Outputs seqnum, reservoir[0], reservoir[20], reservoir[40], reservoir[60], reservoir[80] after every batch 
"""
import sys
import random
from blackbox import BlackBox

RESERVOIR_SIZE = 100

# ── Main task logic ───────────────────────────────────────────────────────────
def run(input_filename, stream_size, num_of_asks, output_filename):
    # IMPORTANT: random.seed(553) MUST be in the main function, nowhere else
    random.seed(553)

    bx        = BlackBox()
    reservoir = []          # fixed-size sample
    seq_num   = 0           # global sequence number (1-indexed across ALL batches)
    results   = []

    for _ in range(num_of_asks):
        stream_users = bx.ask(input_filename, stream_size)

        for user in stream_users:
            seq_num += 1

            if seq_num <= RESERVOIR_SIZE:
                # First 100 users go directly into the reservoir
                reservoir.append(user)
            else:
                # Keep the n-th user with probability RESERVOIR_SIZE / seq_num
                # Use random.random() for the probability check (as required)
                prob = random.random()
                if prob < RESERVOIR_SIZE / seq_num:
                    # Replace a random element; use random.randint() for the index
                    idx = random.randint(0, RESERVOIR_SIZE - 1)
                    reservoir[idx] = user
                # If not kept, both random numbers have already been consumed

        # After processing each batch of stream_size users, record reservoir state.
        # Output: seq_num of latest user, then users at indices 0, 20, 40, 60, 80.
        results.append((
            seq_num,
            reservoir[0],
            reservoir[20],
            reservoir[40],
            reservoir[60],
            reservoir[80],
        ))

    with open(output_filename, 'w') as f:
        f.write("seqnum,0_id,20_id,40_id,60_id,80_id\n")
        for row in results:
            f.write(",".join(str(v) for v in row) + "\n")


if __name__ == "__main__":
    input_filename  = sys.argv[1]
    stream_size     = int(sys.argv[2])
    num_of_asks     = int(sys.argv[3])
    output_filename = sys.argv[4]
    run(input_filename, stream_size, num_of_asks, output_filename)
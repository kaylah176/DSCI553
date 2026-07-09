"""
Task 2: Flajolet-Martin
- 30 hash functions of the form (a * x + b) % 999983, divided into 6 groups of 
- For each user, counts trailing zeros in each hash value; tracks the max per hash function 
- Estimate = 2 ^ (max trailing zeros); takes median within each group then mean across groups to smooth outliers 
- The ratio constraint 0.2 <= ≤ Σ estimates / Σ ground truths ≤ 5 is easily met with this grouping strategy 
"""

import sys
import binascii
from blackbox import BlackBox

# ── Global constants ──────────────────────────────────────────────────────────
PRIME      = 999983   # large prime for good hashing
NUM_HASH   = 30       # total number of hash functions
GROUP_SIZE = 5        # hash functions per group → 6 groups total

# 30 distinct (a, b) pairs
HASH_PARAMS = [
    (2,   3), (3,   5), (5,   7), (7,  11), (11,  13),
    (13, 17), (17, 19), (19, 23), (23, 29), (29,  31),
    (31, 37), (37, 41), (41, 43), (43, 47), (47,  53),
    (53, 59), (59, 61), (61, 67), (67, 71), (71,  73),
    (73, 79), (79, 83), (83, 89), (89, 97), (97, 101),
    (101, 103), (103, 107), (107, 109), (109, 113), (113, 127),
]

# ── Hash function (required by grader) ───────────────────────────────────────
def myhashs(s):
    """
    Convert a user_id string to a list of hash values.
    Returns a list of length NUM_HASH (30), one value per hash function.
    """
    x = int(binascii.hexlify(s.encode('utf8')), 16)
    return [(a * x + b) % PRIME for a, b in HASH_PARAMS]


# ── Helper: count trailing zeros in binary representation ────────────────────
def trailing_zeros(n):
    """Return the number of trailing zeros in the binary representation of n."""
    if n == 0:
        return 0          # treat 0 as 0 trailing zeros (rare edge case)
    count = 0
    while n % 2 == 0:
        count += 1
        n //= 2
    return count


# ── FM estimation for a single batch ─────────────────────────────────────────
def fm_estimate(users):
    """
    Apply the Flajolet-Martin algorithm with grouping to estimate unique users.
      1. For each hash function, track the maximum trailing-zero count (R).
      2. Raw estimate per hash = 2^R.
      3. Divide hash functions into groups of GROUP_SIZE.
      4. Take the MEDIAN of estimates within each group.
      5. Return the MEAN of those group medians.
    """
    max_tz = [0] * NUM_HASH

    for user in users:
        hash_vals = myhashs(user)
        for i, h in enumerate(hash_vals):
            tz = trailing_zeros(h)
            if tz > max_tz[i]:
                max_tz[i] = tz

    # Raw estimates from each hash function
    estimates = [2 ** r for r in max_tz]

    # Group → median within group → mean across groups
    group_medians = []
    for start in range(0, NUM_HASH, GROUP_SIZE):
        group  = sorted(estimates[start : start + GROUP_SIZE])
        mid    = len(group) // 2
        median = group[mid]          # middle element (groups are odd-sized → unambiguous)
        group_medians.append(median)

    return int(sum(group_medians) / len(group_medians))


# ── Main task logic ───────────────────────────────────────────────────────────
def run(input_filename, stream_size, num_of_asks, output_filename):
    bx      = BlackBox()
    results = []

    for batch_idx in range(num_of_asks):
        stream_users  = bx.ask(input_filename, stream_size)
        ground_truth  = len(set(stream_users))
        estimation    = fm_estimate(stream_users)
        results.append((batch_idx, ground_truth, estimation))

    with open(output_filename, 'w') as f:
        f.write("Time,Ground Truth,Estimation\n")
        for time, gt, est in results:
            f.write(f"{time},{gt},{est}\n")


if __name__ == "__main__":
    input_filename  = sys.argv[1]
    stream_size     = int(sys.argv[2])
    num_of_asks     = int(sys.argv[3])
    output_filename = sys.argv[4]
    run(input_filename, stream_size, num_of_asks, output_filename)
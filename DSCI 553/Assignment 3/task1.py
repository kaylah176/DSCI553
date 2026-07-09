"""
Task 1: Jaccard-based LSH
Goal: Focus on whether or not a user has reviesed a business with binary ratings "0 or 1" ratings. Need to identify similar businesses whose similarity >= 0.5.
Spark Usage in this file: sc.textFile, groupByKey, flatMap, distinct, parallelize
"""

import sys
import csv
import time
import random
from itertools import combinations
from collections import defaultdict
from pyspark import SparkContext, SparkConf

# Choosing optimal values to impute into the hash function
NUM_HASH_FUNCTIONS = 100   # n  (signature length)
NUM_BANDS          = 50    # b  (number of bands)
ROWS_PER_BAND      = 2     # r  (rows per band)  b * r = n
JACCARD_THRESHOLD  = 0.5
LARGE_PRIME        = 233333333

# Remember: b * r must equal n
if NUM_BANDS * ROWS_PER_BAND != NUM_HASH_FUNCTIONS:
    raise ValueError("b * r must equal n")


# Hash function 
# Possible Hash Function can include: 
## f(x)= (ax + b) % m or f(x) = ((ax + b) % p) % m
## p = primary number and m = number of bins

## Generate_hash_params: Return a list of (a, b) pairs for n hash functions
def generate_hash_params(n, seed=42):
    rng = random.Random(seed)
    return [(rng.randint(1, LARGE_PRIME - 1), rng.randint(0, LARGE_PRIME - 1))
            for _ in range(n)]

# Compute MinHash signature for a single business given its user row indices
def minhash_signature(user_rows, hash_params, m):
    sig = [float("inf")] * len(hash_params)
    for row in user_rows:
        for i, (a, b) in enumerate(hash_params):
            h = ((a * row + b) % LARGE_PRIME) % m
            if h < sig[i]:
                sig[i] = h
    return sig


# Jaccard Similarity 
def jaccard_similarity(set_a, set_b):
    a, b = set(set_a), set(set_b)
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


# Main
def main():
    input_file  = sys.argv[1]
    output_file = sys.argv[2] 

    conf = SparkConf().setAppName("JaccardLSH")
    sc   = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")

    t0 = time.time()

    # 1. Load CSV 
    raw = sc.textFile(input_file)
    header = raw.first()
    rows   = raw.filter(lambda line: line != header) \
                .map(lambda line: line.strip().split(","))

    # (user_id, business_id) pairs
    user_business = rows.map(lambda r: (r[0], r[1]))   # (user_id, business_id)

    # 2. Build user index
    users      = user_business.map(lambda x: x[0]).distinct().sortBy(lambda x: x)
    user_index = users.zipWithIndex()                   # (user_id, int_index)
    user_map   = dict(user_index.collect())             # broadcast-friendly dict
    num_users  = len(user_map)

    user_map_bc = sc.broadcast(user_map)

    # 3. Business -> set of user row indices 
    # (business_id, user_row_index)
    biz_user_idx = user_business.map(
        lambda x: (x[1], user_map_bc.value[x[0]])
    )
    # (business_id, [row_indices])
    business_sets = biz_user_idx.groupByKey().mapValues(list)

    # 4. MinHash signatures 
    hash_params    = generate_hash_params(NUM_HASH_FUNCTIONS)
    hash_params_bc = sc.broadcast(hash_params)
    num_users_bc   = sc.broadcast(num_users)

    # (business_id, signature)
    signatures = business_sets.mapValues(
        lambda rows: minhash_signature(rows, hash_params_bc.value, num_users_bc.value)
    )

    # Collect signatures as dict for LSH banding
    sig_dict = dict(signatures.collect())   # { bid -> [h0..h99] }

    # 5. LSH banding
    # Build (band_key, business_id) pairs then group by band_key
    band_data = []
    for bid, sig in sig_dict.items():
        for band_idx in range(NUM_BANDS):
            start    = band_idx * ROWS_PER_BAND
            end      = start + ROWS_PER_BAND
            band_key = (band_idx, tuple(sig[start:end]))
            band_data.append((band_key, bid))

    band_rdd = sc.parallelize(band_data)

    # Group businesses that share a bucket in any band
    candidates = (
        band_rdd
        .groupByKey()
        .flatMap(lambda x: combinations(sorted(set(x[1])), 2))
        .distinct()
    )

    # 6. Exact Jaccard filter 
    biz_sets_dict  = {bid: set(rows) for bid, rows in business_sets.collect()}
    biz_sets_bc    = sc.broadcast(biz_sets_dict)

    results = (
        candidates
        .map(lambda pair: (
            pair[0], pair[1],
            jaccard_similarity(
                biz_sets_bc.value[pair[0]],
                biz_sets_bc.value[pair[1]]
            )
        ))
        .filter(lambda x: x[2] >= JACCARD_THRESHOLD)
        .collect()
    )

    # 7. Write output CSV 
    # Ensure bid1 < bid2 lexicographically, then sort
    ordered = []
    for (b1, b2, sim) in results:
        if b1 > b2:
            b1, b2 = b2, b1
        ordered.append((b1, b2, sim))
    ordered.sort(key=lambda x: (x[0], x[1]))

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["business_id_1", "business_id_2", "similarity"])
        for (b1, b2, sim) in ordered:
            writer.writerow([b1, b2, round(sim, 6)])


    print("Pairs with Jaccard >= " + str(JACCARD_THRESHOLD) + ": " + str(len(ordered)))
    print("Output written to: " + output_file)
    print("Total time: " + str(round(time.time() - t0, 2)) + "s")

    sc.stop()


if __name__ == "__main__":
    main()
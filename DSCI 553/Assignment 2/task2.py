#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import time
import csv
from itertools import groupby

from pyspark import SparkContext



# Argument parsing (autograder-friendly)

def _is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except Exception:
        return False


def _parse_args(argv):
    
    args = argv[1:]
    if len(args) < 4:
        print("ERROR: Not enough arguments. Got:", argv, file=sys.stderr)
        sys.exit(1)

    ints = [a for a in args if _is_int(a)]
    non_ints = [a for a in args if not _is_int(a)]

    if len(ints) < 2 or len(non_ints) < 2:
        print("ERROR: Could not parse arguments. Got:", argv, file=sys.stderr)
        sys.exit(1)

    # If case is present, it will be an int too; we ignore it.
    # We assume the last two integers encountered correspond to k and support.
    filter_k = int(ints[-2])
    support = int(ints[-1])

    # We assume the last two non-int args are input_csv and output_path (in that order).
    input_csv = non_ints[-2]
    output_path = non_ints[-1]

    return input_csv, output_path, filter_k, support



# CSV parsing helpers

def parse_csv_line(line):
    
    return next(csv.reader([line]))



# Preprocessing helpers

def build_date_customer_and_product(row, idx_date, idx_customer, idx_product):
    
    transaction_dt = row[idx_date].strip()
    customer_id = row[idx_customer].strip()

    prod_raw = row[idx_product].strip()

    # Common spreadsheet artifact: "123.0"
    if prod_raw.endswith(".0"):
        prod_raw = prod_raw[:-2]

    # Normalize as integer-like string (assignment treats PRODUCT_ID as int)
    try:
        prod_norm = str(int(prod_raw))
    except Exception:
        prod_norm = prod_raw  # fallback

    date_customer = f"{transaction_dt}-{customer_id}"
    return (date_customer, prod_norm)



# SON / Apriori

def apriori_local(baskets, support_local):
    
    if not baskets:
        return []

    # 1-item counts
    item_count = {}
    for b in baskets:
        for it in b:
            item_count[it] = item_count.get(it, 0) + 1

    freq_k = sorted([(it,) for it, c in item_count.items() if c >= support_local])
    if not freq_k:
        return []

    all_freq = list(freq_k)
    prev_freq = set(freq_k)
    k = 2

    while prev_freq:
        prev_list = sorted(prev_freq)
        cand_set = set()

        # Join step
        L = len(prev_list)
        for i in range(L):
            for j in range(i + 1, L):
                a, b = prev_list[i], prev_list[j]
                if a[:-1] == b[:-1]:
                    merged = tuple(sorted(set(a).union(b)))
                    if len(merged) == k:
                        cand_set.add(merged)
                else:
                    break

        if not cand_set:
            break

        # Count candidates
        cand_count = {c: 0 for c in cand_set}
        cand_list = list(cand_set)

        for basket in baskets:
            for c in cand_list:
                if all(x in basket for x in c):
                    cand_count[c] += 1

        freq_k = sorted([c for c, ct in cand_count.items() if ct >= support_local])
        if not freq_k:
            break

        all_freq.extend(freq_k)
        prev_freq = set(freq_k)
        k += 1

    return all_freq


def son_pass1_map_partitions(iterator, total_baskets, support):
    
    part = [set(b) for b in iterator]
    n_part = len(part)
    if n_part == 0:
        return iter([])

    support_local = support * (n_part / total_baskets)
    if support_local < 1:
        support_local = 1

    cands = apriori_local(part, support_local)
    return iter(set(cands))


def son_pass2_count_candidates(basket, candidates):
    
    bset = set(basket)
    out = []
    for c in candidates:
        if all(x in bset for x in c):
            out.append((c, 1))
    return out



# Output formatting 

def format_itemsets_task1_style(itemsets):
    
    itemsets = sorted(itemsets, key=lambda x: (len(x), x))
    blocks = []
    for size, group in groupby(itemsets, key=lambda x: len(x)):
        group_list = list(group)
        parts = []
        for itset in group_list:
            if size == 1:
                parts.append(f"('{itset[0]}')")
            else:
                inner = ", ".join([f"'{x}'" for x in itset])
                parts.append(f"({inner})")
        blocks.append(",".join(parts))
    return "\n\n".join(blocks)



# Main

def main():
    input_csv_path, output_path, filter_k, support = _parse_args(sys.argv)

    sc = SparkContext.getOrCreate()

    t0 = time.time()

    
    raw = sc.textFile(input_csv_path)
    header = raw.first()
    data = raw.filter(lambda x: x != header)

    
    IDX_DATE = 0
    IDX_CUSTOMER = 1
    IDX_PRODUCT = 5

    
    pairs = (data
             .map(parse_csv_line)
             .map(lambda row: build_date_customer_and_product(row, IDX_DATE, IDX_CUSTOMER, IDX_PRODUCT)))

    # Build baskets (case 1): DATE-CUSTOMER_ID -> unique products
    baskets_kv = pairs.groupByKey().mapValues(lambda items: sorted(set(items)))

    # Filter baskets with size > k
    filtered_baskets = baskets_kv.filter(lambda kv: len(kv[1]) > filter_k).map(lambda kv: kv[1])

    # Count baskets once for SON scaling
    total_baskets = filtered_baskets.count()

    # Edge case: nothing after filtering
    if total_baskets == 0:
        with open(output_path, "w") as f:
            f.write("Candidates:\n\nFrequent Itemsets:\n")
        t1 = time.time()
        print(f"Duration: {t1 - t0:.2f} seconds")
        return

    # SON Pass 1: local candidates
    candidates = (filtered_baskets
                  .mapPartitions(lambda it: son_pass1_map_partitions(it, total_baskets, support))
                  .distinct()
                  .collect())
    candidates = sorted(candidates, key=lambda x: (len(x), x))

    # ---- SON Pass 2: global count
    cand_bc = sc.broadcast(candidates)

    freq_itemsets = (filtered_baskets
                     .flatMap(lambda b: son_pass2_count_candidates(b, cand_bc.value))
                     .reduceByKey(lambda a, b: a + b)
                     .filter(lambda kv: kv[1] >= support)
                     .map(lambda kv: kv[0])
                     .collect())
    freq_itemsets = sorted(freq_itemsets, key=lambda x: (len(x), x))

    # ---- Write output
    out_candidates = format_itemsets_task1_style(candidates)
    out_frequents = format_itemsets_task1_style(freq_itemsets)

    with open(output_path, "w") as f:
        f.write("Candidates:\n")
        f.write(out_candidates)
        f.write("\n\nFrequent Itemsets:\n")
        f.write(out_frequents)

    t1 = time.time()
    print(f"Duration: {t1 - t0:.2f} seconds")


if __name__ == "__main__":
    main()
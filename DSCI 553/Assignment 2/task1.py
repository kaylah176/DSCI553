import sys
import os
import math
from collections import defaultdict
from itertools import combinations
from pyspark import SparkContext, SparkConf, StorageLevel


# Utils: Paths + Parsing 
def to_spark_path(p):
    if "://" in p:
        return p
    if p.startswith("/"):
        return "file://" + p
    return "file://" + os.path.abspath(p)


def parse_pair_safe(line):
    """
    Parse CSV line -> (user_id, business_id) or None (header/bad line).
    """
    try:
        if line is None:
            return None
        s = line.strip()
        if not s or s.startswith("user_id"):
            return None
        parts = s.split(",")
        if len(parts) < 2:
            return None
        u = parts[0].strip()
        b = parts[1].strip()
        if not u or not b:
            return None
        return (u, b)
    except Exception:
        return None


def not_none(x):
    return x is not None



# Basket building (memory-safe, avoids groupByKey)

def build_local_sets(part_iter):
    """
    Input iterator yields (key, value)
    Output yields (key, set(values in this partition))
    """
    d = defaultdict(set)
    for k, v in part_iter:
        d[k].add(v)
    for k, s in d.items():
        yield (k, s)


def union_sets(a, b):
    # return new set to avoid mutation surprises
    return a.union(b)


def case1_kv(pair):
    # (user, business) -> key=user, value=business
    return (pair[0], pair[1])


def case2_kv(pair):
    # (user, business) -> key=business, value=user
    return (pair[1], pair[0])


def take_value(kv):
    return kv[1]



# SON Pass 1 (Apriori per partition)

def gen_candidates(prev_frequents, k):
    prev = sorted(prev_frequents)
    cands = set()
    for i in range(len(prev)):
        for j in range(i + 1, len(prev)):
            a, b = prev[i], prev[j]
            if a[:k - 2] != b[:k - 2]:
                break
            cand = tuple(sorted(set(a) | set(b)))
            if len(cand) == k:
                cands.add(cand)
    return cands


def apriori_partition(baskets_iter, support_part):
    """
    baskets_iter yields baskets as python sets.
    returns tuples itemsets (sorted).
    """
    baskets = list(baskets_iter)
    if not baskets:
        return iter(())

    s = int(support_part)
    if s < 1:
        s = 1

    # k=1
    item_counts = defaultdict(int)
    for b in baskets:
        for x in b:
            item_counts[x] += 1

    freq1 = sorted([x for x, cnt in item_counts.items() if cnt >= s])
    if not freq1:
        return iter(())

    results = set((x,) for x in freq1)
    freq1_set = set(freq1)

    k = 2
    prev_freq = set((x,) for x in freq1)

    while prev_freq:
        cand_k = gen_candidates(prev_freq, k)
        if not cand_k:
            break
        cand_k_set = set(cand_k)

        cand_counts = defaultdict(int)
        for b in baskets:
            if len(b) < k:
                continue
            filtered = [x for x in b if x in freq1_set]
            if len(filtered) < k:
                continue
            filtered.sort()
            for comb in combinations(filtered, k):
                if comb in cand_k_set:
                    cand_counts[comb] += 1

        prev_freq = set([c for c, cnt in cand_counts.items() if cnt >= s])
        results |= prev_freq
        k += 1

    return iter(results)



# SON Pass 2 (global counting)

def count_candidates_partition(baskets_iter, candidates):
    out = defaultdict(int)

    cands_by_k = defaultdict(list)
    for c in candidates:
        cands_by_k[len(c)].append((c, frozenset(c)))

    for basket in baskets_iter:
        for k, cand_list in cands_by_k.items():
            if len(basket) < k:
                continue
            for c_tuple, c_set in cand_list:
                if c_set.issubset(basket):
                    out[c_tuple] += 1

    return iter(out.items())


def add_counts(a, b):
    return a + b


def ge_support(kv, support):
    return kv[1] >= support


def take_key(kv):
    return kv[0]



# Output formatting

def format_grouped(itemsets):
    grouped = defaultdict(list)
    for it in itemsets:
        grouped[len(it)].append(it)

    lines = []
    for k in sorted(grouped.keys()):
        grouped[k] = sorted(grouped[k])
        line = ",".join(str(t) for t in grouped[k]).replace(",)", ")")
        lines.append(line)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"



# MAIN

def main():
    case_number = int(sys.argv[1])
    support = int(sys.argv[2])
    input_file_path = sys.argv[3]
    output_file_path = sys.argv[4]

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

    # Put Spark temp/shuffle files in your workspace (avoid /tmp quotas)
    spark_tmp = os.path.join(os.getcwd(), "spark_tmp")
    os.makedirs(spark_tmp, exist_ok=True)

    conf = (
        SparkConf()
        .setAppName("task1")
        .setMaster("local[1]")
        .set("spark.ui.enabled", "false")
        .set("spark.local.dir", spark_tmp)
        .set("spark.shuffle.compress", "true")
        .set("spark.shuffle.spill.compress", "true")
        # helps reduce closure cleaner pain in some environments
        .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    )

    sc = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")

    raw = sc.textFile(to_spark_path(input_file_path))
    pairs = raw.map(parse_pair_safe).filter(not_none)

    if case_number == 1:
        kv = pairs.map(case1_kv)
    elif case_number == 2:
        kv = pairs.map(case2_kv)
    else:
        sc.stop()
        raise ValueError("case_number must be 1 or 2")

    # Memory-safe baskets: local sets then union across partitions
    baskets_rdd = (
        kv.mapPartitions(build_local_sets)
          .reduceByKey(union_sets)
          .map(take_value)  # keep only basket set
          .persist(StorageLevel.MEMORY_AND_DISK)
    )

    num_baskets = baskets_rdd.count()
    if num_baskets == 0:
        with open(output_file_path, "w") as f:
            f.write("Candidates:\n\nFrequent Itemsets:\n")
        sc.stop()
        return

    # SON Pass 1 local support by partition count (stable)
    num_parts = baskets_rdd.getNumPartitions()
    support_part = int(math.ceil(support / float(num_parts)))
    if support_part < 1:
        support_part = 1

    candidates = (
        baskets_rdd.mapPartitions(lambda it: apriori_partition(it, support_part))
                   .distinct()
                   .collect()
    )
    candidates = sorted(candidates, key=lambda x: (len(x), x))

    bc_cands = sc.broadcast(candidates)

    frequent = (
        baskets_rdd.mapPartitions(lambda it: count_candidates_partition(it, bc_cands.value))
                   .reduceByKey(add_counts)
                   .filter(lambda kv2: ge_support(kv2, support))
                   .map(take_key)
                   .collect()
    )
    frequent = sorted(frequent, key=lambda x: (len(x), x))

    with open(output_file_path, "w") as f:
        f.write("Candidates:\n")
        f.write(format_grouped(candidates))
        f.write("\nFrequent Itemsets:\n")
        f.write(format_grouped(frequent))

    sc.stop()


if __name__ == "__main__":
    main()
import sys
import json
import time
from operator import add
from pyspark import SparkContext


def safe_json(line):
    try:
        return json.loads(line)
    except Exception:
        return None


def count_in_partition(iterator):
    c = 0
    for _ in iterator:
        c += 1
    yield c


def make_partitioner(n_partitions):
    def part_func(key):
        return hash(key) % n_partitions
    return part_func


if __name__ == "__main__":

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    n_partition = int(sys.argv[3])

    sc = SparkContext(appName="Task2")
    sc.setLogLevel("ERROR")

    result = {}

    # Base RDD: (business_id, 1)
    rdd = (
        sc.textFile(input_file)
          .map(safe_json)
          .filter(lambda x: x is not None)
          .map(lambda x: (x["business_id"], 1))
    ).persist()

    # ---------------- Default ----------------
    default_n_partition = rdd.getNumPartitions()
    default_n_items = rdd.mapPartitions(count_in_partition).collect()  # list: one count per partition

    t0 = time.time()
    _top10_default = (
        rdd.reduceByKey(add)
           .takeOrdered(10, key=lambda x: (-x[1], x[0]))  # avoids global sort
    )
    default_time = time.time() - t0

    result["default"] = {
        "n_partition": default_n_partition,
        "n_items": default_n_items,
        "exe_time": default_time
    }

    # Custom partitioning 
    part_func = make_partitioner(n_partition)
    custom_rdd = rdd.partitionBy(n_partition, part_func).persist()

    custom_n_partition = custom_rdd.getNumPartitions()
    custom_n_items = custom_rdd.mapPartitions(count_in_partition).collect()

    t1 = time.time()
    _top10_custom = (
        custom_rdd.reduceByKey(add)
                  .takeOrdered(10, key=lambda x: (-x[1], x[0]))
    )
    custom_time = time.time() - t1

    result["customized"] = {
        "n_partition": custom_n_partition,
        "n_items": custom_n_items,
        "exe_time": custom_time
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    sc.stop()

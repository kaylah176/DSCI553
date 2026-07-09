import sys
import json
import time
import os
from pyspark.context import SparkContext


def safe_json(line):
    try:
        return json.loads(line)
    except Exceptionx:
        return None


def build_city_avg_rdd(review_rdd, business_rdd):

    joined = review_rdd.join(business_rdd)
    city_star = joined.map(lambda x: (x[1][1], x[1][0]))

    sum_cnt = (
        city_star
        .mapValues(lambda s: (s, 1))
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
    )

    return sum_cnt.mapValues(lambda x: x[0] / x[1])


if __name__ == "__main__":

    review_filepath = sys.argv[1]
    business_filepath = sys.argv[2]
    output_filepath_question_a = sys.argv[3]
    output_filepath_question_b = sys.argv[4]

    
    sc = SparkContext('local[*]', 'task3')
    sc.setLogLevel("ERROR")

    
    # Start timing from loading files
    
    load_start = time.time()

    review_rdd = (
        sc.textFile(review_filepath)
        .map(safe_json)
        .filter(lambda x: x is not None)
        .map(lambda x: (x["business_id"], x["stars"]))
    )

    business_rdd = (
        sc.textFile(business_filepath)
        .map(safe_json)
        .filter(lambda x: x is not None)
        .map(lambda x: (x["business_id"], x["city"]))
    )

    review_rdd.persist()
    business_rdd.persist()
    review_rdd.count()
    business_rdd.count()

    loading_time = time.time() - load_start

    
    # PART A
    
    city_avg_rdd = build_city_avg_rdd(review_rdd, business_rdd)
    city_avg_rdd.take(1)

    sorted_city_avg = city_avg_rdd.sortBy(lambda x: (-x[1], x[0]))
    
    # Save part A as a textfile
    with open(output_filepath_question_a, "w") as f:
        f.write("city,stars\n")
        for city, avg in sorted_city_avg.collect():
            f.write(f"{city},{avg}\n")

    
    # PART B
    
    # Method 1: Create averages + collect + python sort top 10
    m1_start = time.time()
    city_avg_list = build_city_avg_rdd(review_rdd, business_rdd).collect()
    top10_m1 = sorted(city_avg_list, key=lambda x: (-x[1], x[0]))[:10]
    m1_total = loading_time + (time.time() - m1_start)
    
    # Method 2: Create averages + spark sort top10
    m2_start = time.time()
    top10_m2 = build_city_avg_rdd(review_rdd, business_rdd).takeOrdered(10, key=lambda x: (-x[1], x[0]))

    m2_total = loading_time + (time.time() - m2_start)

    reason = (
        "Method 2 is typically faster because Spark performs distributed sorting and only returns "
        "the top 10 results to the driver. Method 1 collects all results to Python and sorts locally."
    )

    result_b = {
        "m1": m1_total,
        "m2": m2_total,
        "reason": reason
    }

    # Save part b as a JSON
    with open(output_filepath_question_b, "w") as f:
        json.dump(result_b, f, indent=4)

    sc.stop()

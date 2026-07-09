""" 
Task 2.1: Item based Collaborative Filtering Recommendation System 
Uses Pearson similarity to predict start ratins for (user, business) pairs. 
For each (user, business) test pair, the algorithm finds all other businesses the user has already rated 
1. Computes the **Pearson correlation** between each of those businesses and the target business (based on co-rated users)
2. Then predicts using a **weight average** of the top-N neighbor ratings.
Spark Usage in this file: sc.textFile, filter, map, groupByKey
""" 

# Task 2.1: Item-based Collaborative Filtering Recommendation System
# Usage:
#   spark-submit task2_1.py <train_file> <test_file> <output_file>

import os
import sys
import csv
import math
import time
from pyspark import SparkContext

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

DEFAULT_RATING = 3.75
NEIGHBOUR_LIMIT = 75
MAX_RATING = 5.0
MIN_RATING = 1.0


def generate_rating_dict(input_rdd, key_index, sub_key_index, rating_index):
    return input_rdd.map(lambda x: (x[key_index], (x[sub_key_index], float(x[rating_index])))) \
        .groupByKey() \
        .mapValues(dict) \
        .collectAsMap()


def generate_average_rating_dict(input_rdd, key_index, rating_index):
    return input_rdd.map(lambda x: (x[key_index], float(x[rating_index]))) \
        .groupByKey() \
        .mapValues(lambda x: sum(x) / len(x)) \
        .collectAsMap()


def pearson_correlation(neighbour_id, user_id, business_rating, avg_business_rating,
                        business_dict, avg_business_dict):
    try:
        business_neighbour_rating = business_dict.get(neighbour_id)
        avg_business_neighbour_rating = avg_business_dict.get(neighbour_id)
    except KeyError:
        return -1

    if business_neighbour_rating is None or avg_business_neighbour_rating is None:
        return -1

    business_rating_record = []
    neighbour_rating_record = []
    for uid in business_rating:
        neighbour_r = business_neighbour_rating.get(uid)
        if neighbour_r is not None:
            business_rating_record.append(business_rating[uid])
            neighbour_rating_record.append(neighbour_r)

    if not business_rating_record:
        return avg_business_rating / avg_business_neighbour_rating if avg_business_neighbour_rating != 0 else -1

    numerator = 0.0
    denom_b   = 0.0
    denom_n   = 0.0
    for b_score, n_score in zip(business_rating_record, neighbour_rating_record):
        tb = b_score - avg_business_rating
        tn = n_score - avg_business_neighbour_rating
        numerator += tb * tn
        denom_b   += tb ** 2
        denom_n   += tn ** 2

    denom = math.sqrt(denom_b * denom_n)

    if denom == 0:
        return 1.0 if numerator == 0 else -1.0

    return numerator / denom


def item_based_cf(input_row):
    user_id, business_id = input_row

    # Cold start: unknown business
    if business_id not in business_user_rating:
        if user_id not in user_business_rating:
            return user_id, business_id, DEFAULT_RATING
        return user_id, business_id, user_average_rating.get(user_id, DEFAULT_RATING)

    business_rating  = business_user_rating.get(business_id, {})
    avg_biz_rating   = business_average_rating.get(business_id, DEFAULT_RATING)

    # Cold start: unknown user
    if not user_business_rating.get(user_id):
        return user_id, business_id, avg_biz_rating

    business_rating_list = list(user_business_rating.get(user_id, {}))

    coefficient_rating = []
    for working_biz_id in business_rating_list:
        working_rating = business_user_rating.get(working_biz_id, {}).get(user_id)
        if working_rating is None:
            continue
        sim = pearson_correlation(
            working_biz_id, user_id,
            business_rating, avg_biz_rating,
            business_user_rating, business_average_rating
        )
        if 0 < sim < 1:
            coefficient_rating.append((sim, working_rating))
        elif sim >= 1:
            coefficient_rating.append((1.0 / sim, working_rating))

    coefficient_rating.sort(reverse=True)

    if not coefficient_rating:
        prediction = (user_average_rating.get(user_id, DEFAULT_RATING) + avg_biz_rating) / 2.0
    else:
        n = min(len(coefficient_rating), NEIGHBOUR_LIMIT)
        top = coefficient_rating[:n]
        weight_sum  = sum(c * r for c, r in top)
        coeff_sum   = sum(abs(c) for c, _ in top)
        prediction  = weight_sum / coeff_sum if coeff_sum != 0 else avg_biz_rating

    return user_id, business_id, min(MAX_RATING, max(MIN_RATING, prediction))


if __name__ == "__main__":
    t0 = time.time()

    train_file  = sys.argv[1]
    test_file   = sys.argv[2]
    output_file = sys.argv[3]

    # Resolve relative output path to script directory
    if not os.path.isabs(output_file):
        script_dir  = os.path.dirname(os.path.abspath(__file__))
        output_file = os.path.join(script_dir, output_file)

    sc = SparkContext('local[*]', 'ItemBasedCF')
    sc.setLogLevel("ERROR")

    # Load training data
    train_data = sc.textFile(train_file)
    header     = train_data.first()
    train_rdd  = train_data.filter(lambda x: x != header).map(lambda x: x.split(','))

    # Build lookup dicts
    user_business_rating  = generate_rating_dict(train_rdd, 0, 1, 2)
    business_user_rating  = generate_rating_dict(train_rdd, 1, 0, 2)
    user_average_rating   = generate_average_rating_dict(train_rdd, 0, 2)
    business_average_rating = generate_average_rating_dict(train_rdd, 1, 2)

    print("Training data loaded. Users: " + str(len(user_business_rating)) +
          " Businesses: " + str(len(business_user_rating)))

    # Load test data
    test_data  = sc.textFile(test_file)
    header_test = test_data.first()
    test_rdd   = test_data.filter(lambda x: x != header_test).map(lambda x: x.split(','))

    # Run predictions via Spark map
    prediction_rdd = test_rdd.map(lambda x: (x[0], x[1])).map(item_based_cf)
    predictions    = prediction_rdd.collect()

    # Write output
    with open(output_file, 'w', newline='') as f:
        f.write("user_id, business_id, prediction\n")
        for user, biz, pred in predictions:
            f.write("{},{},{}\n".format(user, biz, pred))

    # Also write studentoutput2_1.txt for grader
    grader_file = os.path.join(os.path.dirname(output_file), "studentoutput2_1.txt")
    with open(grader_file, 'w', newline='') as f:
        f.write("user_id, business_id, prediction\n")
        for user, biz, pred in predictions:
            f.write("{},{},{}\n".format(user, biz, pred))

    print("Predictions written: " + str(len(predictions)))
    print("Output:      " + output_file)
    print("Grader file: " + grader_file)
    print("Total time:  " + str(round(time.time() - t0, 2)) + "s")

    sc.stop()
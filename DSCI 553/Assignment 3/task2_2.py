# Task 2.2: Model-based Recommendation System using XGBRegressor
"""
Usage of XGMregressor (a regressor based on Decision Tree) to train a model
Features that were chosen: 
User Features (from user.json) - 13 features 
Business Features (from business.json) - 12 features 
Supplementary Features(from checkin.json, tip.json, photo.json) - 3 features 
The most impactful features are u_avg_stars, b_avg_stars, and their difference - these 3 explain most of the variance in ratings. 
The social signals (u_fans, u_elite_count, u_useful) add meaningful signal about how reliable and consistent a user's ratings are
"""
# Usage:
#   spark-submit task2_2.py <folder_path> <test_file> <output_file>

import os
import sys
import json
import math
import time
from collections import defaultdict
from pyspark import SparkContext
from xgboost import XGBRegressor

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

XGB_PARAMS = {
    "n_estimators":     200,
    "max_depth":        6,
    "learning_rate":    0.1,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "objective":        "reg:linear",
    "seed":             42,
    "silent":           1,
}

DEFAULT_RATING = 3.75
MAX_RATING     = 5.0
MIN_RATING     = 1.0


def safe_float(val, default=0.0):
    try:
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default


def safe_int(val, default=0):
    try:
        return int(val) if val is not None else default
    except (ValueError, TypeError):
        return default


def load_json_file(sc, filepath):
    if not os.path.exists(filepath):
        print("  [WARN] Not found, skipping: " + filepath)
        return None
    return sc.textFile(filepath).map(json.loads)


def build_feature_dicts(sc, folder, train_data):
    # User features from user.json - read directly to avoid Spark memory limits
    print("  Loading user.json...")
    user_features = {}
    user_json_path = os.path.join(folder, "user.json")
    if os.path.exists(user_json_path):
        with open(user_json_path, "r") as uf:
            for line in uf:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                uid = rec.get("user_id")
                if not uid:
                    continue
                elite = rec.get("elite", "")
                if isinstance(elite, list):
                    elite_count = len(elite)
                elif isinstance(elite, str) and elite.strip():
                    elite_count = len([e for e in elite.split(",") if e.strip()])
                else:
                    elite_count = 0
                friends = rec.get("friends", "")
                if isinstance(friends, str):
                    friend_count = len([f for f in friends.split(",") if f.strip()])
                else:
                    friend_count = 0
                user_features[uid] = {
                    "u_avg_stars":       safe_float(rec.get("average_stars")),
                    "u_review_count":    safe_int(rec.get("review_count")),
                    "u_useful":          safe_int(rec.get("useful")),
                    "u_funny":           safe_int(rec.get("funny")),
                    "u_cool":            safe_int(rec.get("cool")),
                    "u_fans":            safe_int(rec.get("fans")),
                    "u_elite_count":     elite_count,
                    "u_friend_count":    friend_count,
                    "u_compliment_hot":  safe_int(rec.get("compliment_hot")),
                    "u_compliment_cool": safe_int(rec.get("compliment_cool")),
                }

    # Fallback: fill missing users from training data
    print("  Building fallback user features from training data...")
    user_ratings = defaultdict(list)
    for user, biz, rating in train_data:
        user_ratings[user].append(rating)
    for u, r in user_ratings.items():
        if u not in user_features:
            avg = sum(r) / len(r)
            user_features[u] = {
                "u_avg_stars":       avg,
                "u_review_count":    len(r),
                "u_useful":          0,
                "u_funny":           0,
                "u_cool":            0,
                "u_fans":            0,
                "u_elite_count":     0,
                "u_friend_count":    0,
                "u_compliment_hot":  0,
                "u_compliment_cool": 0,
            }

    # Business features from business.json
    print("  Loading business.json...")
    business_features = {}
    biz_rdd = load_json_file(sc, os.path.join(folder, "business.json"))
    if biz_rdd:
        for rec in biz_rdd.collect():
            bid = rec.get("business_id")
            if not bid:
                continue
            attrs = rec.get("attributes") or {}
            business_features[bid] = {
                "b_avg_stars":    safe_float(rec.get("stars")),
                "b_review_count": safe_int(rec.get("review_count")),
                "b_is_open":      safe_int(rec.get("is_open")),
                "b_latitude":     safe_float(rec.get("latitude")),
                "b_longitude":    safe_float(rec.get("longitude")),
                "b_price_range":  safe_int(attrs.get("RestaurantsPriceRange2", 2)),
                "b_alcohol":      1 if str(attrs.get("Alcohol","")).lower()
                                  not in ("none","false","") else 0,
                "b_outdoor":      1 if str(attrs.get("OutdoorSeating","")).lower()
                                  == "true" else 0,
                "b_reservations": 1 if str(attrs.get("RestaurantsReservations","")).lower()
                                  == "true" else 0,
                "b_delivery":     1 if str(attrs.get("RestaurantsDelivery","")).lower()
                                  == "true" else 0,
                "b_takeout":      1 if str(attrs.get("RestaurantsTakeOut","")).lower()
                                  == "true" else 0,
                "b_wifi":         0 if str(attrs.get("WiFi","")).lower()
                                  in ("none","false","no","") else 1,
            }

    # checkin.json
    print("  Loading checkin.json...")
    checkin_counts = {}
    checkin_rdd = load_json_file(sc, os.path.join(folder, "checkin.json"))
    if checkin_rdd:
        for rec in checkin_rdd.collect():
            bid = rec.get("business_id")
            td  = rec.get("time") or {}
            if bid:
                checkin_counts[bid] = sum(td.values()) if isinstance(td, dict) else 0

    # tip.json
    print("  Loading tip.json...")
    tip_counts_biz  = defaultdict(int)
    tip_counts_user = defaultdict(int)
    tip_rdd = load_json_file(sc, os.path.join(folder, "tip.json"))
    if tip_rdd:
        for rec in tip_rdd.collect():
            bid = rec.get("business_id")
            uid = rec.get("user_id")
            if bid: tip_counts_biz[bid]  += 1
            if uid: tip_counts_user[uid] += 1

    # photo.json
    print("  Loading photo.json...")
    photo_counts = defaultdict(int)
    photo_rdd = load_json_file(sc, os.path.join(folder, "photo.json"))
    if photo_rdd:
        for rec in photo_rdd.collect():
            bid = rec.get("business_id")
            if bid: photo_counts[bid] += 1

    return (user_features, business_features, checkin_counts,
            tip_counts_biz, tip_counts_user, photo_counts)


def build_feature_vector(user_id, biz_id, user_features, business_features,
                         checkin_counts, tip_counts_biz, tip_counts_user,
                         photo_counts, global_mean):
    uf = user_features.get(user_id, {})
    bf = business_features.get(biz_id, {})

    u_avg   = uf.get("u_avg_stars",       global_mean)
    u_cnt   = uf.get("u_review_count",    0)
    b_avg   = bf.get("b_avg_stars",       global_mean)
    b_cnt   = bf.get("b_review_count",    0)

    return [
        u_avg,
        b_avg,
        u_avg - b_avg,
        math.log1p(u_cnt),
        math.log1p(uf.get("u_useful",       0)),
        math.log1p(uf.get("u_funny",        0)),
        math.log1p(uf.get("u_cool",         0)),
        math.log1p(uf.get("u_fans",         0)),
        uf.get("u_elite_count",             0),
        math.log1p(uf.get("u_friend_count", 0)),
        uf.get("u_compliment_hot",          0),
        uf.get("u_compliment_cool",         0),
        math.log1p(tip_counts_user.get(user_id, 0)),
        math.log1p(b_cnt),
        bf.get("b_is_open",      1),
        bf.get("b_price_range",  2),
        bf.get("b_alcohol",      0),
        bf.get("b_outdoor",      0),
        bf.get("b_reservations", 0),
        bf.get("b_delivery",     0),
        bf.get("b_takeout",      0),
        bf.get("b_wifi",         0),
        bf.get("b_latitude",     0.0),
        bf.get("b_longitude",    0.0),
        math.log1p(checkin_counts.get(biz_id, 0)),
        math.log1p(tip_counts_biz.get(biz_id, 0)),
        photo_counts.get(biz_id, 0),
    ]


if __name__ == "__main__":
    t0 = time.time()

    folder_path = sys.argv[1]
    test_file   = sys.argv[2]
    output_file = sys.argv[3]

    if not os.path.isabs(output_file):
        script_dir  = os.path.dirname(os.path.abspath(__file__))
        output_file = os.path.join(script_dir, output_file)

    train_file = os.path.join(folder_path, "yelp_train.csv")

    sc = SparkContext('local[*]', 'ModelBasedRS')
    sc.setLogLevel("ERROR")

    print("[1/5] Loading training data...")
    raw_train  = sc.textFile(train_file)
    hdr_train  = raw_train.first()
    train_data = (raw_train
                  .filter(lambda l: l != hdr_train)
                  .map(lambda l: l.strip().split(","))
                  .map(lambda r: (r[0], r[1], float(r[2])))
                  .collect())
    print("  Training samples: " + str(len(train_data)))

    all_stars   = [r for _, _, r in train_data]
    global_mean = sum(all_stars) / len(all_stars)

    print("[2/5] Loading supplementary datasets...")
    (user_features, business_features, checkin_counts,
     tip_counts_biz, tip_counts_user, photo_counts) = build_feature_dicts(
        sc, folder_path, train_data)

    print("  Users:      " + str(len(user_features)))
    print("  Businesses: " + str(len(business_features)))

    print("[3/5] Building feature matrix...")
    X_train, y_train = [], []
    for user, biz, rating in train_data:
        X_train.append(build_feature_vector(
            user, biz, user_features, business_features,
            checkin_counts, tip_counts_biz, tip_counts_user,
            photo_counts, global_mean))
        y_train.append(rating)

    print("[4/5] Training XGBRegressor...")
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train)
    print("  Training complete.")

    print("[5/5] Generating predictions...")
    raw_test   = sc.textFile(test_file)
    hdr_test   = raw_test.first()
    test_pairs = (raw_test
                  .filter(lambda l: l != hdr_test)
                  .map(lambda l: l.strip().split(","))
                  .map(lambda r: (r[0], r[1]))
                  .collect())

    X_test = [build_feature_vector(
        user, biz, user_features, business_features,
        checkin_counts, tip_counts_biz, tip_counts_user,
        photo_counts, global_mean) for user, biz in test_pairs]

    predictions = [max(MIN_RATING, min(MAX_RATING, float(p)))
                   for p in model.predict(X_test)]

    with open(output_file, "w", newline="") as f:
        f.write("user_id, business_id, prediction\n")
        for (user, biz), pred in zip(test_pairs, predictions):
            f.write("{},{},{}\n".format(user, biz, pred))

    grader_file = os.path.join(os.path.dirname(output_file), "studentoutput2_2.txt")
    with open(grader_file, "w", newline="") as f:
        f.write("user_id, business_id, prediction\n")
        for (user, biz), pred in zip(test_pairs, predictions):
            f.write("{},{},{}\n".format(user, biz, pred))

    print("Predictions written: " + str(len(predictions)))
    print("Output:      " + output_file)
    print("Grader file: " + grader_file)
    print("Total time:  " + str(round(time.time() - t0, 2)) + "s")

    sc.stop()
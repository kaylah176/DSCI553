# Task 2.3: Hybrid Recommendation System
# Combines Item-based CF and Model-based RS using Method 1 and Method 2
# Usage:
#   spark-submit task2_3.py <folder_path> <test_file> <output_file>
"""
Method 1 - Dynamic Weighted Average 
final_score = alpha x CF_score + (1 - alpha) x model_score 
Alpha is computed dynamically per pair (capped between 0.0 and 0.07) 
alpha = 0.02 + 0.05 x neighbor_score x (1 - 0.5 x review_score)
Signal + Effect: 
More CF neighbors found = Alpha increases --> CF contributes more 
Business has more reviews = Alpha decreases --> model contributes more 

Method 2 - Classification (pick one model per pair) 
Decides whether to use CF, model, or a blend based on confidence signals

Condition = Decision 
CF confident (>= 10 neighbors, >= 5 biz raters, >= 5 user reviews, biz reviews < 200) AND model not confident --> Use CF score only 

Model confident (biz reviews >= 50, OR < 5 neighbors, OR user has < 3 reviews) AND CF not confident --> Use model score only 

Both of neither confident --> 5% CF and 95% model 

Selection between methods 
n_neighbors >= 60 AND u_review_count >= 30 AND biz_review_count < 30 --> Method 2 
everything else (vast majority of pairs) --> Method 1 

"""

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
    "n_estimators":     300,
    "max_depth":        8,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.6,
    "min_child_weight": 1,
    "reg_alpha":        0.05,
    "reg_lambda":       1.0,
    "objective":        "reg:linear",
    "seed":             42,
    "silent":           1,
}

DEFAULT_RATING  = 3.75
NEIGHBOUR_LIMIT = 75
MAX_RATING      = 5.0
MIN_RATING      = 1.0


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


def pearson_correlation(neighbour_id, business_rating, avg_business_rating,
                        business_dict, avg_business_dict):
    business_neighbour_rating     = business_dict.get(neighbour_id)
    avg_business_neighbour_rating = avg_business_dict.get(neighbour_id)
    if business_neighbour_rating is None or avg_business_neighbour_rating is None:
        return -1
    b_record, n_record = [], []
    for uid in business_rating:
        nr = business_neighbour_rating.get(uid)
        if nr is not None:
            b_record.append(business_rating[uid])
            n_record.append(nr)
    if not b_record:
        return (avg_business_rating / avg_business_neighbour_rating
                if avg_business_neighbour_rating != 0 else -1)
    num = denom_b = denom_n = 0.0
    for bs, ns in zip(b_record, n_record):
        tb = bs - avg_business_rating
        tn = ns - avg_business_neighbour_rating
        num     += tb * tn
        denom_b += tb ** 2
        denom_n += tn ** 2
    denom = math.sqrt(denom_b * denom_n)
    if denom == 0:
        return 1.0 if num == 0 else -1.0
    return num / denom


def cf_predict(user_id, business_id,
               user_biz_ratings, biz_user_ratings,
               user_avg_rating, biz_avg_rating):
    if business_id not in biz_user_ratings:
        if user_id not in user_biz_ratings:
            return DEFAULT_RATING, 0, 0
        return user_avg_rating.get(user_id, DEFAULT_RATING), 0, 0

    business_rating = biz_user_ratings.get(business_id, {})
    avg_biz         = biz_avg_rating.get(business_id, DEFAULT_RATING)
    n_biz_raters    = len(business_rating)

    if not user_biz_ratings.get(user_id):
        return avg_biz, n_biz_raters, 0

    coefficient_rating = []
    for working_biz_id in user_biz_ratings.get(user_id, {}):
        working_rating = biz_user_ratings.get(working_biz_id, {}).get(user_id)
        if working_rating is None:
            continue
        sim = pearson_correlation(
            working_biz_id, business_rating, avg_biz,
            biz_user_ratings, biz_avg_rating)
        if 0 < sim < 1:
            coefficient_rating.append((sim, working_rating))
        elif sim >= 1:
            coefficient_rating.append((1.0 / sim, working_rating))

    coefficient_rating.sort(reverse=True)

    if not coefficient_rating:
        pred = (user_avg_rating.get(user_id, DEFAULT_RATING) + avg_biz) / 2.0
    else:
        n    = min(len(coefficient_rating), NEIGHBOUR_LIMIT)
        top  = coefficient_rating[:n]
        ws   = sum(c * r for c, r in top)
        cs   = sum(abs(c) for c, _ in top)
        pred = ws / cs if cs != 0 else avg_biz

    return min(MAX_RATING, max(MIN_RATING, pred)), n_biz_raters, len(coefficient_rating)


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

    # Fallback from training data for missing users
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

    checkin_counts  = {}
    tip_counts_biz  = defaultdict(int)
    tip_counts_user = defaultdict(int)
    photo_counts    = defaultdict(int)

    checkin_rdd = load_json_file(sc, os.path.join(folder, "checkin.json"))
    if checkin_rdd:
        for rec in checkin_rdd.collect():
            bid = rec.get("business_id")
            td  = rec.get("time") or {}
            if bid:
                checkin_counts[bid] = sum(td.values()) if isinstance(td, dict) else 0

    tip_rdd = load_json_file(sc, os.path.join(folder, "tip.json"))
    if tip_rdd:
        for rec in tip_rdd.collect():
            bid = rec.get("business_id")
            uid = rec.get("user_id")
            if bid: tip_counts_biz[bid]  += 1
            if uid: tip_counts_user[uid] += 1

    photo_rdd = load_json_file(sc, os.path.join(folder, "photo.json"))
    if photo_rdd:
        for rec in photo_rdd.collect():
            bid = rec.get("business_id")
            if bid: photo_counts[bid] += 1

    return (user_features, business_features, checkin_counts,
            tip_counts_biz, tip_counts_user, photo_counts)


def build_model_features(user_id, biz_id, user_features, business_features,
                         checkin_counts, tip_counts_biz, tip_counts_user,
                         photo_counts, global_mean):
    uf = user_features.get(user_id, {})
    bf = business_features.get(biz_id, {})

    u_avg = uf.get("u_avg_stars",    global_mean)
    u_cnt = uf.get("u_review_count", 0)
    b_avg = bf.get("b_avg_stars",    global_mean)
    b_cnt = bf.get("b_review_count", 0)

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


def method1_predict(cf_score, model_score, n_neighbors, biz_review_count):
    neighbor_score = min(n_neighbors, 50) / 50.0
    review_score   = min(biz_review_count, 500) / 500.0
    alpha = 0.02 + 0.05 * neighbor_score * (1.0 - 0.5 * review_score)
    alpha = max(0.0, min(0.07, alpha))
    return alpha * cf_score + (1.0 - alpha) * model_score


def method2_predict(cf_score, model_score, n_neighbors, n_biz_raters,
                    u_review_count, biz_review_count):
    cf_confidence    = (n_neighbors >= 10 and
                        n_biz_raters >= 5 and
                        u_review_count >= 5 and
                        biz_review_count < 200)
    model_confidence = (biz_review_count >= 50 or
                        n_neighbors < 5 or
                        u_review_count < 3)

    if cf_confidence and not model_confidence:
        return cf_score
    elif model_confidence and not cf_confidence:
        return model_score
    else:
        return 0.05 * cf_score + 0.95 * model_score


if __name__ == "__main__":
    t0 = time.time()

    folder_path = sys.argv[1]
    test_file   = sys.argv[2]
    output_file = sys.argv[3]

    if not os.path.isabs(output_file):
        script_dir  = os.path.dirname(os.path.abspath(__file__))
        output_file = os.path.join(script_dir, output_file)

    train_file = os.path.join(folder_path, "yelp_train.csv")

    sc = SparkContext('local[*]', 'HybridRS')
    sc.setLogLevel("ERROR")

    print("[1/6] Loading training data...")
    raw_train  = sc.textFile(train_file)
    hdr_train  = raw_train.first()
    train_data = (raw_train
                  .filter(lambda l: l != hdr_train)
                  .map(lambda l: l.strip().split(","))
                  .map(lambda r: (r[0], r[1], float(r[2])))
                  .collect())
    print("  Samples: " + str(len(train_data)))

    all_stars   = [r for _, _, r in train_data]
    global_mean = sum(all_stars) / len(all_stars)

    print("[2/6] Building CF lookup tables...")
    biz_user_ratings = defaultdict(dict)
    user_biz_ratings = defaultdict(dict)
    for user, biz, rating in train_data:
        biz_user_ratings[biz][user] = rating
        user_biz_ratings[user][biz] = rating
    user_avg_rating = {u: sum(r.values())/len(r) for u, r in user_biz_ratings.items()}
    biz_avg_rating  = {b: sum(r.values())/len(r) for b, r in biz_user_ratings.items()}

    print("[3/6] Loading supplementary datasets...")
    (user_features, business_features, checkin_counts,
     tip_counts_biz, tip_counts_user, photo_counts) = build_feature_dicts(
        sc, folder_path, train_data)

    print("[4/6] Training XGBoost model...")
    X_train, y_train = [], []
    for user, biz, rating in train_data:
        X_train.append(build_model_features(
            user, biz, user_features, business_features,
            checkin_counts, tip_counts_biz, tip_counts_user,
            photo_counts, global_mean))
        y_train.append(rating)
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train)
    print("  XGBoost training complete.")

    print("[5/6] Loading test pairs...")
    raw_test   = sc.textFile(test_file)
    hdr_test   = raw_test.first()
    test_pairs = (raw_test
                  .filter(lambda l: l != hdr_test)
                  .map(lambda l: l.strip().split(","))
                  .map(lambda r: (r[0], r[1]))
                  .collect())
    print("  Test pairs: " + str(len(test_pairs)))

    print("[6/6] Generating hybrid predictions...")
    X_test = [build_model_features(
        user, biz, user_features, business_features,
        checkin_counts, tip_counts_biz, tip_counts_user,
        photo_counts, global_mean) for user, biz in test_pairs]

    model_preds = [max(MIN_RATING, min(MAX_RATING, float(p)))
                   for p in model.predict(X_test)]

    results = []
    m1_count = 0

    for i, (user, biz) in enumerate(test_pairs):
        model_score = model_preds[i]

        cf_score, n_biz_raters, n_neighbors = cf_predict(
            user, biz, user_biz_ratings, biz_user_ratings,
            user_avg_rating, biz_avg_rating)

        biz_review_count = business_features.get(biz, {}).get("b_review_count", 0)
        u_review_count   = user_features.get(user, {}).get("u_review_count", 0)

        pred1 = method1_predict(cf_score, model_score, n_neighbors, biz_review_count)
        pred2 = method2_predict(cf_score, model_score, n_neighbors, n_biz_raters,
                                u_review_count, biz_review_count)

        use_method2 = (n_neighbors >= 60 and
                       u_review_count >= 30 and
                       biz_review_count < 30)

        if use_method2:
            final = pred2
        else:
            final = pred1
            m1_count += 1

        final = max(MIN_RATING, min(MAX_RATING, final))
        results.append((user, biz, final))

    print("  Method1 used: " + str(m1_count) + " pairs")
    print("  Method2 used: " + str(len(results) - m1_count) + " pairs")

    with open(output_file, "w", newline="") as f:
        f.write("user_id, business_id, prediction\n")
        for user, biz, pred in results:
            f.write("{},{},{}\n".format(user, biz, pred))

    grader_file = os.path.join(os.path.dirname(output_file), "studentoutput2_3.txt")
    with open(grader_file, "w", newline="") as f:
        f.write("user_id, business_id, prediction\n")
        for user, biz, pred in results:
            f.write("{},{},{}\n".format(user, biz, pred))

    print("Predictions written: " + str(len(results)))
    print("Output:      " + output_file)
    print("Grader file: " + grader_file)
    print("Total time:  " + str(round(time.time() - t0, 2)) + "s")

    sc.stop()
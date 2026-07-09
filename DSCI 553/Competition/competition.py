"""
Method Description:
Hybrid XGBoost recommendation system with Leave-One-Out (LOO) Bayesian encoding
to prevent target leakage. All data loading via Spark RDD only. Uses native
xgb.train() for Python 3.6 / old XGBoost compatibility (reg:linear objective).

LOO encoding: for each training row, u_sh and b_sh are computed excluding that
row's own rating, preventing the model from memorizing training labels. For
val/test rows (not in train), full aggregates are used.

Features (100): missingness indicators (4), user meta (23 incl. 9 compliments),
business meta (15), LOO encodings (8), baseline recommender features (4),
JSON-profile baseline (3), interaction features (8), count transforms (8),
review votes (3), checkin/tip/photo (4), category one-hot (20).

Switch hybrid for cold-start: cold biz -> user shrunk avg; cold user -> biz
shrunk avg; both cold -> global avg.

XGBoost: reg:linear (all versions), eta=0.025, max_depth=7, 500 rounds.
Bayesian shrinkage: USER_K=8, BIZ_K=20.


"""

import sys
import os
import json
import math
import time

USER_K = 8.0
BIZ_K  = 20.0

TOP_CATEGORIES = [
    "Restaurants","Food","Bars","Coffee","Nightlife","Shopping",
    "Fast Food","American","Mexican","Chinese","Italian","Pizza",
    "Sandwiches","Breakfast","Burgers","Japanese","Sushi","Tea",
    "Desserts","Cafe"
]

def safe_float(val, default=0.0):
    try:
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default

def biz_attr(attrs, key, default):
    if not attrs: return default
    v = attrs.get(key)
    if v is None: return default
    s = str(v).strip().lower().replace("u'","").replace("'","").strip()
    if s == "true":  return 1.0
    if s == "false": return 0.0
    try:
        return float(s)
    except (ValueError, TypeError):
        return default

def write_csv(path, rows):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        try: os.makedirs(d)
        except Exception: pass
    with open(path, "w") as f:
        f.write("user_id, business_id, prediction\n")
        for uid, bid, p in rows:
            f.write("{},{},{}\n".format(uid, bid, p))

# ---------------------------------------------------------------------------
# Parsers — module-level named functions, no lambdas
# ---------------------------------------------------------------------------

def parse_train(line):
    try:
        if line.startswith("user_id"): return None
        p = line.split(",")
        if len(p) < 3: return None
        return (p[0].strip(), p[1].strip(), float(p[2].strip()))
    except Exception: return None

def parse_test(line):
    try:
        if line.startswith("user_id"): return None
        p = line.split(",")
        if len(p) < 2: return None
        return (p[0].strip(), p[1].strip())
    except Exception: return None

def parse_user(line):
    try:
        x = json.loads(line)
        uid = x.get("user_id", "")
        if not uid: return None
        elite_raw = x.get("elite", "")
        if isinstance(elite_raw, list):
            elite_n = len([e for e in elite_raw if e])
        elif isinstance(elite_raw, str):
            elite_n = len([e for e in elite_raw.split(",") if e.strip()]) if elite_raw.strip() else 0
        else:
            elite_n = 0
        friends_raw = x.get("friends", "") or ""
        friends_n = 0 if friends_raw.strip() in ("","None") else len(friends_raw.split(","))
        try: since_yr = int(str(x.get("yelping_since","2010"))[:4])
        except Exception: since_yr = 2010
        return (uid, (
            safe_float(x.get("review_count",0)),
            float(friends_n),
            safe_float(x.get("average_stars",3.75),3.75),
            safe_float(x.get("useful",0)),
            safe_float(x.get("funny",0)),
            safe_float(x.get("cool",0)),
            safe_float(x.get("fans",0)),
            float(elite_n),
            float(since_yr),
            safe_float(x.get("compliment_hot",0)),
            safe_float(x.get("compliment_profile",0)),
            safe_float(x.get("compliment_list",0)),
            safe_float(x.get("compliment_note",0)),
            safe_float(x.get("compliment_plain",0)),
            safe_float(x.get("compliment_cool",0)),
            safe_float(x.get("compliment_funny",0)),
            safe_float(x.get("compliment_writer",0)),
            safe_float(x.get("compliment_photos",0)),
        ))
    except Exception: return None

def parse_business(line):
    try:
        x = json.loads(line)
        bid = x.get("business_id","")
        if not bid: return None
        attrs = x.get("attributes") or {}
        cats_raw = x.get("categories","") or ""
        cats_lower = cats_raw.lower()
        cat_vec = [1.0 if c.lower() in cats_lower else 0.0 for c in TOP_CATEGORIES]
        alc_raw = str(attrs.get("Alcohol","")).lower()
        b_alcohol = 0.0 if alc_raw in ("none","false","") else 1.0
        return (bid, (
            safe_float(x.get("stars",3.75),3.75),
            safe_float(x.get("review_count",0)),
            safe_float(x.get("is_open",1)),
            safe_float(x.get("latitude",0)),
            safe_float(x.get("longitude",0)),
            biz_attr(attrs,"RestaurantsPriceRange2",2.0),
            biz_attr(attrs,"BusinessAcceptsCreditCards",1.0),
            biz_attr(attrs,"RestaurantsReservations",0.0),
            biz_attr(attrs,"RestaurantsTableService",0.0),
            biz_attr(attrs,"WheelchairAccessible",0.0),
            b_alcohol,
            biz_attr(attrs,"OutdoorSeating",0.0),
            biz_attr(attrs,"RestaurantsDelivery",0.0),
            biz_attr(attrs,"RestaurantsTakeOut",0.0),
            1.0 if str(attrs.get("WiFi","")).lower() not in ("none","false","no","") else 0.0,
            cat_vec,
        ))
    except Exception: return None

def parse_checkin(line):
    try:
        x = json.loads(line)
        bid = x.get("business_id","")
        if not bid: return None
        if "date" in x:
            dv = x["date"]
            total = float(len([d for d in dv.split(",") if d.strip()])) if isinstance(dv,str) else float(len(dv) if isinstance(dv,list) else 0)
        elif "time" in x:
            t = x["time"]
            total = float(sum(t.values())) if isinstance(t,dict) else 0.0
        else:
            total = 0.0
        return (bid, total)
    except Exception: return None

def parse_tip_biz(line):
    try:
        x = json.loads(line)
        bid = x.get("business_id","")
        return (bid, 1) if bid else None
    except Exception: return None

def parse_tip_user(line):
    try:
        x = json.loads(line)
        uid = x.get("user_id","")
        return (uid, 1) if uid else None
    except Exception: return None

def parse_photo(line):
    try:
        x = json.loads(line)
        bid = x.get("business_id","")
        return (bid, 1) if bid else None
    except Exception: return None

def parse_review(line):
    try:
        x = json.loads(line)
        uid = x.get("user_id","")
        if not uid: return None
        return (uid, (safe_float(x.get("useful",0)), safe_float(x.get("funny",0)),
                      safe_float(x.get("cool",0)), 1.0))
    except Exception: return None

# ---------------------------------------------------------------------------
# Reducers — all named, no lambdas
# ---------------------------------------------------------------------------

def not_none(x):    return x is not None
def add_pair(a, b): return (a[0]+b[0], a[1]+b[1])

def add_int(a, b):  return a + b
def sum3(a, b):     return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def sum4(a, b):     return (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3])
def to_global_key(row): uid,bid,r=row; return (r,1)
def to_user_key(row):   uid,bid,r=row; return (uid,(r,r*r,1))
def to_biz_key(row):    uid,bid,r=row; return (bid,(r,r*r,1))

def finalize_review(kv):
    uid,(su,sf,sc,n) = kv
    if n == 0: return (uid,(0.0,0.0,0.0))
    return (uid,(su/n,sf/n,sc/n))

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    t0 = time.time()
    folder_path      = sys.argv[1]
    test_file_name   = sys.argv[2]
    output_file_name = sys.argv[3]

    from pyspark import SparkContext, SparkConf
    conf = (SparkConf().setAppName("YelpHybridRecommendation").setMaster("local[*]")
            .set("spark.executor.memory","4g").set("spark.driver.memory","4g"))
    sc = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")

    # 1. Load train/test
    train_rdd = (sc.textFile(os.path.join(folder_path,"yelp_train.csv"))
                   .map(parse_train).filter(not_none).cache())

    test_pairs = (sc.textFile(test_file_name).map(parse_test).filter(not_none).collect())
    print("Test pairs: {}".format(len(test_pairs)))

    write_csv(output_file_name, [(u,b,3.75) for u,b in test_pairs])
    print("Fallback written")

    # 2. Aggregates
    global_pair = train_rdd.map(to_global_key).reduce(add_pair)
    GA = global_pair[0]/global_pair[1] if global_pair[1] > 0 else 3.75
    print("Global avg: {:.4f}".format(GA))

    user_raw = dict(train_rdd.map(to_user_key).reduceByKey(sum3).collect())
    biz_raw  = dict(train_rdd.map(to_biz_key).reduceByKey(sum3).collect())
    TOTAL_REVIEWS = float(sum(n for _,_,n in user_raw.values()))
    print("Train stats: {} users, {} biz".format(len(user_raw),len(biz_raw)))


    # 3. External data
    user_dict = {}
    try:
        user_dict = dict(sc.textFile(os.path.join(folder_path,"user.json"))
                           .map(parse_user).filter(not_none).collect())
        print("user.json: {}".format(len(user_dict)))
    except Exception as e: print("Warning: user.json failed:", e)

    biz_dict = {}
    try:
        biz_dict = dict(sc.textFile(os.path.join(folder_path,"business.json"))
                          .map(parse_business).filter(not_none).collect())
        print("business.json: {}".format(len(biz_dict)))
    except Exception as e: print("Warning: business.json failed:", e)

    checkin_dict = {}
    try:
        checkin_dict = dict(sc.textFile(os.path.join(folder_path,"checkin.json"))
                              .map(parse_checkin).filter(not_none).collect())
        print("checkin.json: {}".format(len(checkin_dict)))
    except Exception as e: print("Warning: checkin.json failed:", e)

    tip_biz = {}; tip_user = {}
    try:
        tip_lines = sc.textFile(os.path.join(folder_path,"tip.json")).cache()
        try:
            tip_biz = dict(tip_lines.map(parse_tip_biz).filter(not_none)
                                    .reduceByKey(add_int).collect())
            print("tip.json biz: {}".format(len(tip_biz)))
        except Exception as e: print("Warning: tip_biz failed:", e)
        try:
            tip_user = dict(tip_lines.map(parse_tip_user).filter(not_none)
                                     .reduceByKey(add_int).collect())
            print("tip.json user: {}".format(len(tip_user)))
        except Exception as e: print("Warning: tip_user failed:", e)
    except Exception as e: print("Warning: tip.json failed:", e)

    photo_dict = {}
    try:
        photo_dict = dict(sc.textFile(os.path.join(folder_path,"photo.json"))
                            .map(parse_photo).filter(not_none)
                            .reduceByKey(add_int).collect())
        print("photo.json: {}".format(len(photo_dict)))
    except Exception as e: print("Warning: photo.json failed:", e)

    user_rv = {}
    try:
        user_rv = dict(sc.textFile(os.path.join(folder_path,"review_train.json"))
                         .map(parse_review).filter(not_none)
                         .reduceByKey(sum4).map(finalize_review).collect())
        print("review_train.json: {} users".format(len(user_rv)))
    except Exception as e: print("Warning: review_train.json failed:", e)

    # 4. Feature builder
    def shrunk_user(s, n): return (s + GA*USER_K) / (n+USER_K)
    def shrunk_biz(s, n):  return (s + GA*BIZ_K)  / (n+BIZ_K)

    def u_feats(uid, rating=None):
        if uid not in user_raw: return GA, GA, 0.0, 0.0
        s, sq, n = user_raw[uid]
        if n == 0: return GA, shrunk_user(GA, 0), 0.0, 0.0
        avg = s/n
        # Adaptive K: sparse users shrink more, active users trusted more
        uk = 25.0 if n < 3 else (12.0 if n < 10 else (6.0 if n < 30 else 2.0))
        def su_adapt(sv, nv): return (sv + GA*uk) / (nv + uk)
        if rating is not None and n > 1:
            s_l=s-rating; sq_l=sq-rating*rating; n_l=n-1
            avg_l = s_l/n_l if n_l > 0 else GA
            std=math.sqrt(max(0.0, sq_l/n_l - avg_l*avg_l)) if n_l > 0 else 0.0
            return avg_l, su_adapt(s_l,n_l), float(n), std
        std=math.sqrt(max(0.0, sq/n - avg*avg))
        return avg, su_adapt(s,n), float(n), std

    def b_feats(bid, rating=None):
        meta = biz_dict.get(bid)
        base = meta[0] if meta else GA
        if bid not in biz_raw: return base, base, 0.0, 0.0
        s, sq, n = biz_raw[bid]
        if n == 0: return base, shrunk_biz(base,0), 0.0, 0.0
        avg = s/n
        # Adaptive K: sparse businesses shrink more, popular ones trusted more
        bk = 50.0 if n < 5 else (25.0 if n < 20 else (10.0 if n < 100 else 5.0))
        def sb_adapt(sv, nv): return (sv + GA*bk) / (nv + bk)
        if rating is not None and n > 1:
            s_l=s-rating; sq_l=sq-rating*rating; n_l=n-1
            avg_l = s_l/n_l if n_l > 0 else base
            std=math.sqrt(max(0.0, sq_l/n_l - avg_l*avg_l)) if n_l > 0 else 0.0
            return avg_l, sb_adapt(s_l,n_l), float(n), std
        std=math.sqrt(max(0.0, sq/n - avg*avg))
        return avg, sb_adapt(s,n), float(n), std

    def build(uid, bid, rating=None):
        u = user_dict.get(uid)
        b = biz_dict.get(bid)

        # Missingness (4)
        user_known = 1.0 if uid in user_raw else 0.0
        biz_known  = 1.0 if bid in biz_raw  else 0.0
        has_u_meta = 1.0 if u else 0.0
        has_b_meta = 1.0 if b else 0.0

        # User meta
        u_rc  = u[0]  if u else 0.0; u_fri  = u[1]  if u else 0.0
        u_meta= u[2]  if u else GA;  u_use  = u[3]  if u else 0.0
        u_fun = u[4]  if u else 0.0; u_cool = u[5]  if u else 0.0
        u_fans= u[6]  if u else 0.0; u_eli  = u[7]  if u else 0.0
        u_snc = u[8]  if u else 2010.0
        uc_hot  = u[9]  if u else 0.0; uc_prof = u[10] if u else 0.0
        uc_list = u[11] if u else 0.0; uc_note = u[12] if u else 0.0
        uc_plain= u[13] if u else 0.0; uc_cool = u[14] if u else 0.0
        uc_fun  = u[15] if u else 0.0; uc_writ = u[16] if u else 0.0
        uc_phot = u[17] if u else 0.0

        # Business meta + categories
        if b:
            b_meta=b[0];  b_rc=b[1];  b_opn=b[2];  b_lat=b[3]; b_lon=b[4]
            b_prc=b[5];   b_cc=b[6];  b_res=b[7];  b_tbl=b[8]; b_whl=b[9]
            b_alc=b[10];  b_out=b[11];b_del=b[12]; b_tak=b[13];b_wif=b[14]
            cat_vec=b[15]
        else:
            b_meta=GA; b_rc=0.0; b_opn=1.0; b_lat=0.0; b_lon=0.0
            b_prc=2.0; b_cc=1.0; b_res=0.0; b_tbl=0.0; b_whl=0.0
            b_alc=0.0; b_out=0.0; b_del=0.0; b_tak=0.0; b_wif=0.0
            cat_vec=[0.0]*len(TOP_CATEGORIES)

        # LOO encodings
        u_avg, u_sh, u_cnt, u_std = u_feats(uid, rating)
        b_avg, b_sh, b_cnt, b_std = b_feats(bid, rating)

        # External
        rv = user_rv.get(uid, (0.0,0.0,0.0))
        tb = float(tip_biz.get(bid,0))
        tu = float(tip_user.get(uid,0))
        checkin = checkin_dict.get(bid,0.0)

        # Derived
        account_age    = max(1.0, 2024.0-u_snc)
        reviews_per_yr = u_rc / max(1.0, account_age)
        fans_per_yr    = u_fans / max(1.0, account_age)
        useful_ratio   = u_use  / (u_rc+1.0)
        funny_ratio    = u_fun  / (u_rc+1.0)
        cool_ratio     = u_cool / (u_rc+1.0)
        u_bias         = u_sh - GA
        b_bias         = b_sh - GA
        baseline       = GA + u_bias + b_bias
        baseline_err   = u_bias - b_bias
        dev_product    = (u_avg-GA)*(b_avg-GA)
        pref_gap       = abs(u_sh-b_sh)
        meta_gap       = abs(u_meta-b_meta)
        u_freq         = u_cnt / (TOTAL_REVIEWS+1.0)
        b_freq         = b_cnt / (TOTAL_REVIEWS+1.0)
        tip_biz_rate   = tb / (b_rc+1.0)
        tip_user_rate  = tu / (u_rc+1.0)
        # JSON-based shrunk averages (leakage-free, like HW3 signal)
        u_meta_sh      = (u_meta * u_rc + GA * USER_K) / (u_rc + USER_K)
        b_meta_sh      = (b_meta * b_rc + GA * BIZ_K)  / (b_rc + BIZ_K)
        meta_baseline  = u_meta_sh + b_meta_sh - GA

        feats = [
            # Missingness (4)
            user_known, biz_known, has_u_meta, has_b_meta,
            # User meta (23)
            u_rc, u_fri, u_meta, u_use, u_fun, u_cool, u_fans, u_eli,
            account_age, reviews_per_yr, fans_per_yr,
            useful_ratio, funny_ratio, cool_ratio,
            uc_hot, uc_prof, uc_list, uc_note, uc_plain,
            uc_cool, uc_fun, uc_writ, uc_phot,
            # Business meta (15)
            b_meta, b_rc, b_opn, b_lat, b_lon,
            b_prc, b_cc, b_res, b_tbl, b_whl,
            b_alc, b_out, b_del, b_tak, b_wif,
            # LOO encodings (8)
            u_sh, u_avg, u_cnt, u_std,
            b_sh, b_avg, b_cnt, b_std,
            # Baseline recommender (4)
            u_bias, b_bias, baseline, baseline_err,
            # JSON-profile baseline (3) -- leakage-free HW3-style signal
            u_meta_sh, b_meta_sh, meta_baseline,
            # Interactions (11)
            u_sh*b_sh, dev_product, pref_gap, meta_gap,
            u_freq, b_freq, tip_biz_rate, tip_user_rate,
            u_meta*b_meta,
            abs(u_meta-GA)*abs(b_meta-GA),
            u_std*b_std,
            # Count transforms (8)
            math.log1p(u_rc), math.log1p(b_rc),
            math.log1p(u_cnt), math.log1p(b_cnt),
            math.sqrt(max(0.0, u_cnt)), math.sqrt(max(0.0, b_cnt)),
            u_rc/(b_rc+1.0), u_cnt/(b_cnt+1.0),
            # Review votes (3)
            rv[0], rv[1], rv[2],
            # Checkin/tip/photo (4)
            checkin, tb, tu,
            float(photo_dict.get(bid, 0)),
        ]
        feats.extend(cat_vec)  # categories (20)
        return feats

    # 5. Build matrices
    train_rows = train_rdd.collect()
    X_train = [build(u,b,r) for u,b,r in train_rows]
    y_train = [float(r) for _,_,r in train_rows]
    X_test  = [build(u,b,None) for u,b in test_pairs]
    print("Features: {} train x {}, {} test".format(len(X_train),len(X_train[0]),len(X_test)))

    # 6. XGBoost — exact params from best submission (0.9795)
    try:
        import xgboost as xgb

        params = {
            'max_depth':         7,
            'eta':               0.025,
            'subsample':         0.85,
            'colsample_bytree':  0.75,
            'colsample_bylevel': 0.75,
            'min_child_weight':  7,
            'alpha':             0.2,
            'lambda':            3.0,
            'gamma':             0.15,
            'objective':         'reg:linear',
            'seed':              42,
            'nthread':           -1,
            'silent':            1,
        }

        dtrain = xgb.DMatrix(X_train, label=y_train)
        bst = xgb.train(params, dtrain, num_boost_round=500, verbose_eval=False)
        print("Training done at {:.0f}s".format(time.time()-t0))

        dtest     = xgb.DMatrix(X_test)
        xgb_preds = bst.predict(dtest).tolist()

        # 7. Switch hybrid cold-start
        out = []
        n_xgb = n_cold_b = n_cold_u = n_cold_both = 0

        for (uid,bid), xp in zip(test_pairs, xgb_preds):
            ku = uid in user_raw
            kb = bid in biz_raw
            if ku and kb:
                p = xp; n_xgb += 1
            elif ku:
                s,sq,n = user_raw[uid]
                p = shrunk_user(s,n) if n > 0 else GA; n_cold_b += 1
            elif kb:
                s,sq,n = biz_raw[bid]
                p = shrunk_biz(s,n) if n > 0 else GA; n_cold_u += 1
            else:
                p = GA; n_cold_both += 1
            out.append((uid, bid, max(1.0, min(5.0, p))))

        print("Switch hybrid — XGB: {}, cold-biz: {}, cold-user: {}, both-cold: {}".format(
            n_xgb, n_cold_b, n_cold_u, n_cold_both))
        write_csv(output_file_name, out)
        print("Output written: {} rows".format(len(out)))

    except Exception as e:
        import traceback
        print("Training failed:", e)
        traceback.print_exc()

    print("Total: {:.1f}s".format(time.time()-t0))
    try: sc.stop()
    except Exception: pass


if __name__ == "__main__":
    main()
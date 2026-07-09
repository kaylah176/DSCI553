""" 
Assignment 4 - Task 1
Graph construction (step 2-3): Used a inverted index approach instead of a naive O(n^2) user-pair comparison. 
Grouping users by business, then emitting pairs - which scales much better in Spark 

GraphFrame edges (step 4): GraphFrames treat edges as directed internally, so you must add both (u -> v) and (v -> u) to simulate an undirected graph to LPA to work correctly 

LPA (step 5): maxIter = 5 is required by the spec. LPA is non-deterministic, so your communities may differ between runs - thats expected 

Sorting (step 6): This step requires sorting by (community_size ASC, first_user_id LEX). The .sortBy(lambda c: (len(c), c[0])) handles both levels in one pass 

Output format (step 7): Each user ID is wrapped in single quotes with comma space separation. 
"""
import sys
from pyspark import SparkContext
from pyspark.sql import SparkSession
from graphframes import GraphFrame

import os
os.environ["PYSPARK_SUBMIT_ARGS"] = (
    "--jars /home/user/asnlib/public/graphframes-0.6.0-spark2.3-s_2.11.jar "
    "pyspark-shell"
)

def main():
    filter_threshold = int(sys.argv[1])
    input_file_path = sys.argv[2]
    community_output_file_path = sys.argv[3]

    sc = SparkContext(appName="Task1_Community_Detection")
    sc.setLogLevel("WARN")
    spark = SparkSession(sc)

    # Load Data 
    raw = sc.textFile(input_file_path)
    header = raw.first()
    data = raw.filter(lambda line: line != header) \
               .map(lambda line: line.strip().split(",")) \
               .map(lambda x: (x[0], x[1]))   # (user_id, business_id)

    # Build user  -> set-of-businesses map 
    user_businesses = data.groupByKey() \
                          .mapValues(set)

    # Generate edges: This would be the pairs
    # Cross-join users by business first (invert index), then count co-reviews
    business_users = data.map(lambda x: (x[1], x[0])) \
                         .groupByKey() \
                         .mapValues(list)

    # For each business, emit all user pairs
    def emit_pairs(users):
        users = sorted(users)
        pairs = []
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                pairs.append(((users[i], users[j]), 1))
        return pairs

    edge_counts = business_users.flatMap(lambda x: emit_pairs(x[1])) \
                                .reduceByKey(lambda a, b: a + b) \
                                .filter(lambda x: x[1] >= filter_threshold)

    # Collect edges as (src, dst) — both directions for undirected graph
    edges_list = edge_counts.map(lambda x: x[0]).collect()

    if not edges_list:
        sc.stop()
        return

    # Build GraphFrame vertices & edges DataFrames 
    vertices_set = set()
    for u, v in edges_list:
        vertices_set.add(u)
        vertices_set.add(v)

    vertices_rdd = sc.parallelize([(u,) for u in vertices_set])
    vertices_df = spark.createDataFrame(vertices_rdd, ["id"])

    # GraphFrames needs both directions for undirected edges
    edges_rdd = sc.parallelize(
        [(u, v) for u, v in edges_list] +
        [(v, u) for u, v in edges_list]
    )
    edges_df = spark.createDataFrame(edges_rdd, ["src", "dst"])

    # Run Label Propagation Algorithm 
    g = GraphFrame(vertices_df, edges_df)
    result = g.labelPropagation(maxIter=5)

    # Group users by community label 
    communities = result.rdd \
        .map(lambda row: (row["label"], row["id"])) \
        .groupByKey() \
        .map(lambda x: sorted(list(x[1])))   # lex-sort users within community

    # Sort: first by community size (asc), then by first user_id (lex)
    sorted_communities = communities.sortBy(lambda c: (len(c), c[0])).collect()

    # Write output 
    with open(community_output_file_path, "w") as f:
        for community in sorted_communities:
            line = ", ".join(f"'{u}'" for u in community)
            f.write(line + "\n")

    sc.stop()

if __name__ == "__main__":
    main()
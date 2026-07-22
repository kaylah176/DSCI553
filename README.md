# DSCI-553: Foundations and Applications of Data Mining

**Instructor:** Prof. Wei-Min Shen, PhD | **Units:** 4 | **USC Viterbi**

## Overview

Graduate-level course on algorithms and techniques for mining massive datasets, with heavy emphasis on **system building with Apache Spark**. Combines theory with applied, large-scale implementation — most homeworks are done in **pySpark** (Scala implementation earns a 10% bonus). Considered one of the most advanced courses in USC's Data Science program.

**Prerequisites (hard):** DSCI-551, DSCI-552 (or CSCI-585, CSCI-567) — plus solid probability, linear algebra, and Python programming skills.

**Primary text:** *Mining of Massive Datasets* (Rajaraman, Leskovec & Ullman), Cambridge University Press — [free online](http://infolab.stanford.edu/~ullman/mmds.html)

## Topics Covered (by week)

| Week | Topic |
|---|---|
| 1 | Introduction to Data Mining; MapReduce fundamentals |
| 2 | MapReduce (cont.); Introduction to Spark |
| 3 | Frequent itemsets & Association rules |
| 4 | Finding similar items: Shingling, MinHashing, Locality-Sensitive Hashing (LSH) |
| 5 | Recommendation systems: content-based & collaborative filtering |
| 6 | Recommendation systems (cont.) |
| 7 | *No class — Fall Recess* |
| 8 | Analysis of massive graphs / social networks (I & II) |
| 9 | Mining data streams |
| 10 | Clustering massive data; Link analysis (intro) |
| 11 | Link Analysis I |
| 12 | Link Analysis II |
| 13 | Web advertising |
| 14 | *No class — Thanksgiving* |
| 15 | Comprehensive exam |
| 16 | Data Mining Competition project due |

## Core Algorithmic Areas
- **Distributed computing:** MapReduce, large-scale file systems, Spark
- **Frequent pattern mining:** association rule mining, frequent itemsets (Apriori-style algorithms)
- **Similarity search:** shingling, minhashing, LSH for near-duplicate/similar item detection
- **Recommender systems:** content-based filtering, collaborative filtering
- **Graph mining:** social network analysis, link analysis (PageRank-style algorithms)
- **Streaming data:** algorithms for mining data streams under memory/time constraints
- **Clustering:** algorithms for clustering at scale
- **Web-scale applications:** online advertising / ad-matching systems

## What I Learned — Detailed Breakdown

### 1. Distributed Computing Foundations
- Large-scale file systems (e.g., GFS/HDFS-style design) and why single-machine processing breaks down at scale
- **MapReduce** programming model: map/shuffle/reduce, fault tolerance, use cases and limitations
- **Apache Spark**: in-memory distributed computing, RDDs/DataFrames, why Spark improves on classic MapReduce
- Writing distributed data-processing jobs in **pySpark** (and optionally Scala)

### 2. Frequent Pattern & Association Rule Mining
- Frequent itemset mining at scale (Apriori-style approaches, handling data too large for memory)
- Generating and evaluating association rules (support, confidence, lift)
- Market-basket-style analysis for large transactional datasets

### 3. Similarity & Near-Duplicate Detection
- **Shingling**: representing documents/sets as characteristic shingles
- **MinHashing**: compact signatures for estimating Jaccard similarity
- **Locality-Sensitive Hashing (LSH)**: efficient approximate nearest-neighbor / similar-item search at scale

### 4. Recommendation Systems
- **Content-based filtering**: building item/user profiles, matching on features
- **Collaborative filtering**: user-user and item-item approaches, matrix factorization concepts
- Evaluating recommender performance and error metrics (relevant to the course's recommendation competition)

### 5. Graph & Network Analysis
- Analyzing massive graphs / social networks: structural properties, communities
- **Link analysis**: PageRank-style algorithms, computing importance/centrality at web scale
- Handling graphs too large to fit in memory

### 6. Mining Data Streams
- Algorithms for processing data under strict memory and single-pass constraints
- Sampling, counting, and filtering techniques for streaming data (e.g., Bloom filters, counting distinct elements, moment estimation)

### 7. Clustering at Scale
- Clustering algorithms adapted for massive datasets where standard methods (e.g., k-means as normally implemented) don't scale directly

### 8. Web-Scale Applications
- **Web advertising / ad-matching**: online algorithms for matching ads to users under real-time constraints

### Practical/Engineering Skills
- Building and debugging distributed data pipelines in a Unix environment
- Translating data mining algorithms from theory into working, scalable pySpark implementations
- Working with real, large-scale datasets end-to-end — from raw data to a deployed recommendation system

## Format
Lecture-based with strong participation encouragement, weekly readings assigned ahead of class, all materials (slides, readings, homework) posted online. Assignments run in a Unix environment via Vocareum.

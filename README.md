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

## Assessments & Grading

| Component | Weight |
|---|---|
| Quizzes (weekly; 2 lowest dropped) | 30% |
| Homework (5–6 assignments) | 42% |
| Comprehensive Exam | 20% |
| Data Mining Competition Project | 8% |

- **Homework:** Individual assignments implemented in pySpark, submitted/graded via Vocareum, checked for plagiarism/similarity. Up to 1 week late allowed (−20%); 5 free late days total.
- **Competition Project:** Build an advanced recommendation system, competing to minimize recommendation error against classmates; top performers earn bonuses (extra credit / recommendation letters).
- **Comprehensive Exam:** Cumulative, covers all course material (no midterm).

## Format
Lecture-based with strong participation encouragement, weekly readings assigned ahead of class, all materials (slides, readings, homework) posted online. Assignments run in a Unix environment via Vocareum.

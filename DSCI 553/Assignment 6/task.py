"""
Assignment 6 - BFR algorithm 
There are 3 sets of points you need to keep track of: Discard set (DS), Compression Set (CS), Retained Set (RS)

- Round 1: Load 20% --> large K KMeans -> singletons to RS -> K-cluster KMeans on the rest -> build DS stats 
-> run KMeans on RS to seed CS 
- Round 2 to 5: For each new point: try DS assignment (Mahalanobis < 2(square root d) -> try CS -> else RS.
Then: RS -> CS promotion, CS-RS merge, and on the final round: CS -> DS merge 
Output: Intermediate counts per round + final point_idx, cluster_id for every point outliers assigned -1 
## Key Implementations 
1. Mahaanobis distance uses per-dimension std derived from SUMSQ/N - (SUM/N)², clamped to ≥1e-10 to avoid division by zero 
2. CS merge uses union-find so all assignments are remapped correctly after merges 
3. DS cluster IDs are remapped to [0, n_cluster) in the output 
4. Points still in RS or leftover CS after the last round are assigned to the nearest DS cluster (or -1 if none found) 
"""
import sys
import random
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter

def load_data(input_file):
    data = {}
    with open(input_file, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            idx = int(parts[0])
            features = list(map(float, parts[2:]))
            data[idx] = np.array(features)
    return data

def mahalanobis_dist(point, N, SUM, SUMSQ):
    centroid = SUM / N
    variance = SUMSQ / N - centroid ** 2
    variance = np.maximum(variance, 1e-10)
    std = np.sqrt(variance)
    return np.sqrt(np.sum(((point - centroid) / std) ** 2))

def run_kmeans(points_arr, k, seed=42):
    k = min(k, len(points_arr))
    if k < 2:
        return np.zeros(len(points_arr), dtype=int)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
    km.fit(points_arr)
    return km.labels_

def assign_to_nearest(point, clusters, threshold):
    best_dist = float('inf')
    best_id = None
    for cid, (N, SUM, SUMSQ) in clusters.items():
        dist = mahalanobis_dist(point, N, SUM, SUMSQ)
        if dist < best_dist:
            best_dist = dist
            best_id = cid
    if best_dist < threshold:
        return best_id
    return None

def add_point(clusters, cid, pt):
    N, S, SS = clusters[cid]
    clusters[cid] = (N + 1, S + pt, SS + pt ** 2)

def rs_to_cs(rs_indices, all_data, cs_clusters, cs_assign, cs_counter, n_cluster, d):
    if len(rs_indices) < 2:
        return rs_indices
    pts = np.array([all_data[i] for i in rs_indices])
    k = min(5 * n_cluster, len(pts) - 1)
    if k < 2:
        return rs_indices
    labels = run_kmeans(pts, k)
    lbl_to_items = {}
    for i, (idx, lbl) in enumerate(zip(rs_indices, labels)):
        lbl = int(lbl)
        lbl_to_items.setdefault(lbl, []).append((idx, pts[i]))
    new_rs = []
    for lbl, items in lbl_to_items.items():
        if len(items) == 1:
            new_rs.append(items[0][0])
        else:
            cs_counter[0] += 1
            cid = cs_counter[0]
            N, S, SS = 0, np.zeros(d), np.zeros(d)
            for (idx, pt) in items:
                N += 1; S += pt; SS += pt ** 2
                cs_assign[idx] = cid
            cs_clusters[cid] = (N, S, SS)
    return new_rs

def merge_cs(cs_clusters, cs_assign, threshold):
    cids = list(cs_clusters.keys())
    parent = {c: c for c in cids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            ci, cj = cids[i], cids[j]
            Ni, Si, SSi = cs_clusters[ci]
            Nj, Sj, SSj = cs_clusters[cj]
            dist = mahalanobis_dist(Sj / Nj, Ni, Si, SSi)
            if dist < threshold:
                union(ci, cj)

    new_cs = {}
    root_map = {}
    for cid in cids:
        root = find(cid)
        root_map[cid] = root
        if root not in new_cs:
            new_cs[root] = cs_clusters[cid]
        elif root != cid:
            N1, S1, SS1 = new_cs[root]
            N2, S2, SS2 = cs_clusters[cid]
            new_cs[root] = (N1 + N2, S1 + S2, SS1 + SS2)

    new_cs_assign = {idx: root_map.get(cid, cid) for idx, cid in cs_assign.items()}
    return new_cs, new_cs_assign

def main():
    input_file = sys.argv[1]
    n_cluster = int(sys.argv[2])
    output_file = sys.argv[3]

    random.seed(42)
    np.random.seed(42)

    all_data = load_data(input_file)
    all_indices = list(all_data.keys())
    random.shuffle(all_indices)

    total = len(all_indices)
    d = len(all_data[all_indices[0]])
    threshold = 2 * np.sqrt(d)
    chunk_size = max(1, int(total * 0.2))

    chunks = []
    for i in range(5):
        start = i * chunk_size
        end = start + chunk_size if i < 4 else total
        chunks.append(all_indices[start:end])

    ds_clusters = {}
    ds_assign = {}
    cs_clusters = {}
    cs_assign = {}
    rs_points = []
    cs_counter = [0]
    intermediate = []

    # === ROUND 1 INIT ===
    chunk0 = chunks[0]
    pts0 = np.array([all_data[i] for i in chunk0])

    large_k = min(5 * n_cluster, len(chunk0) - 1)
    labels_large = run_kmeans(pts0, large_k)
    lbl_cnt = Counter(labels_large.tolist())
    singleton_lbls = {lbl for lbl, cnt in lbl_cnt.items() if cnt == 1}

    ns_indices, ns_pts = [], []
    for i, (idx, lbl) in enumerate(zip(chunk0, labels_large)):
        if int(lbl) in singleton_lbls:
            rs_points.append(idx)
        else:
            ns_indices.append(idx)
            ns_pts.append(pts0[i])

    ns_pts = np.array(ns_pts) if ns_pts else np.empty((0, d))
    k_ds = min(n_cluster, len(ns_pts))
    labels_ds = run_kmeans(ns_pts, k_ds) if k_ds >= 1 else np.zeros(len(ns_pts), dtype=int)

    for i, (idx, lbl) in enumerate(zip(ns_indices, labels_ds)):
        lbl = int(lbl)
        if lbl not in ds_clusters:
            ds_clusters[lbl] = (0, np.zeros(d), np.zeros(d))
        add_point(ds_clusters, lbl, ns_pts[i])
        ds_assign[idx] = lbl

    rs_points = rs_to_cs(rs_points, all_data, cs_clusters, cs_assign, cs_counter, n_cluster, d)

    ds_count = sum(v[0] for v in ds_clusters.values())
    intermediate.append(f"Round 1: {ds_count},{len(cs_clusters)},{sum(v[0] for v in cs_clusters.values())},{len(rs_points)}")

    # === ROUNDS 2-5 ===
    for round_num, chunk in enumerate(chunks[1:], start=2):
        is_last = (round_num == 5)

        for idx in chunk:
            pt = all_data[idx]
            best_ds = assign_to_nearest(pt, ds_clusters, threshold)
            if best_ds is not None:
                add_point(ds_clusters, best_ds, pt)
                ds_assign[idx] = best_ds
                continue
            if cs_clusters:
                best_cs = assign_to_nearest(pt, cs_clusters, threshold)
                if best_cs is not None:
                    add_point(cs_clusters, best_cs, pt)
                    cs_assign[idx] = best_cs
                    continue
            rs_points.append(idx)

        rs_points = rs_to_cs(rs_points, all_data, cs_clusters, cs_assign, cs_counter, n_cluster, d)

        if len(cs_clusters) > 1:
            cs_clusters, cs_assign = merge_cs(cs_clusters, cs_assign, threshold)

        if is_last and cs_clusters:
            for cid, (N_cs, S_cs, SS_cs) in list(cs_clusters.items()):
                centroid = S_cs / N_cs
                best_ds = assign_to_nearest(centroid, ds_clusters, float('inf'))
                if best_ds is not None:
                    N_ds, S_ds, SS_ds = ds_clusters[best_ds]
                    ds_clusters[best_ds] = (N_ds + N_cs, S_ds + S_cs, SS_ds + SS_cs)
                    for pidx, pcid in list(cs_assign.items()):
                        if pcid == cid:
                            ds_assign[pidx] = best_ds
                    del cs_clusters[cid]

        ds_count = sum(v[0] for v in ds_clusters.values())
        cs_cnt_out = len(cs_clusters)
        cs_pts_out = sum(v[0] for v in cs_clusters.values())
        intermediate.append(f"Round {round_num}: {ds_count},{cs_cnt_out},{cs_pts_out},{len(rs_points)}")

    # === FINAL OUTPUT ===
    final_assign = dict(ds_assign)

    for idx, cid in cs_assign.items():
        if idx not in final_assign:
            pt = all_data[idx]
            best = assign_to_nearest(pt, ds_clusters, float('inf'))
            final_assign[idx] = best if best is not None else -1

    for idx in rs_points:
        final_assign[idx] = -1

    ds_id_list = sorted(ds_clusters.keys())
    id_map = {old: new for new, old in enumerate(ds_id_list)}

    with open(output_file, 'w') as f:
        f.write("The intermediate results:\n")
        for line in intermediate:
            f.write(line + "\n")
        f.write("\n")
        f.write("The clustering results:\n")
        for idx in sorted(all_data.keys()):
            raw = final_assign.get(idx, -1)
            out_cid = -1 if raw == -1 else id_map.get(raw, -1)
            f.write(f"{idx},{out_cid}\n")

if __name__ == "__main__":
    main()
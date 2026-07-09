"""
Assignment 4 - Task 2: Girvan-Newman Community Detection

HINTS COMPLIANCE:
=================
Hint 1: No precision-based early exit — runtime is well within the 400s limit
        so we can safely exhaust all partitions (see hints 3 & 4).

Hint 2: A_ij = 1 ONLY when BOTH j in adj[i] AND i in adj[j].

Hint 3: Never stop at first modularity decrease. Track global maximum
        across ALL partitions explored.

Hint 4: Run until NO edges remain — explore every possible partition.

Hint 5: A_ij from CURRENT graph. k_i, k_j, m ALWAYS from ORIGINAL graph.

Only use Spark RDD and standard Python or Scala libaries 
Delete code that imports graphframes - Spark DataFrame is NOT allowed 

- Part 1: 
Calculate the betweenness of each edge in the original graph constructed from task1
Save the results to a txt file with ('user_id1', 'user_id2'), betweenness value
Results should be sorted by betweenness values in descending order and then the first user_id in the tuple in lexicographical order 

Rounding for the output only, do not use the rounded numbers for further calculation

- Part 2: 
Divide the graph into communities using modularity partitioning 
After removing one edge you should re-compute the betweenness 
m = edge number from original graph
Hint: In each remove step, "m"m "k_i" and k_j" should not be changed, while 'A' is calculatd based on the updated graph 
In the process of removing the edges with the highest betweenness if two or more edges have the same (highest) betweenness --> remove all those edges 
If the community only has one user node, we still regard it as a valid community 

"""

import sys
from collections import deque, defaultdict
from pyspark import SparkContext



# BFS BETWEENNESS  (pure Python — runs inside Spark map tasks)


def bfs_betweenness(root, adj):
    """
    Single-source betweenness contribution via BFS + back-propagation.

    Forward BFS builds shortest-path DAG:
      num_paths[v] = # shortest paths root → v
      parents[v]   = nodes one level above v in DAG

    Back-propagation (leaves → root):
      node_credit starts at 1.0 for every node.
      For each node v (reverse BFS order), for each parent p:
        edge_credit(p,v) += (paths[p] / paths[v]) * node_credit[v]
        node_credit[p]   += edge_credit(p,v)
    """
    # ── Forward BFS ───────────────────────────────────────────────────────────
    num_paths = {root: 1}
    level     = {root: 0}
    parents   = defaultdict(list)
    queue     = deque([root])
    bfs_order = []

    while queue:
        node = queue.popleft()
        bfs_order.append(node)
        for neighbor in adj.get(node, set()):
            if neighbor not in level:
                level[neighbor] = level[node] + 1
                queue.append(neighbor)
            if level[neighbor] == level[node] + 1:
                num_paths[neighbor] = num_paths.get(neighbor, 0) + num_paths[node]
                parents[neighbor].append(node)

    # ── Back-propagation ──────────────────────────────────────────────────────
    node_credit  = {n: 1.0 for n in bfs_order}
    edge_credits = {}

    for node in reversed(bfs_order):
        for parent in parents[node]:
            credit = (num_paths[parent] / num_paths[node]) * node_credit[node]
            node_credit[parent] += credit
            edge = (min(parent, node), max(parent, node))
            edge_credits[edge] = edge_credits.get(edge, 0.0) + credit

    return list(edge_credits.items())



# GRAPH UTILITIES  


def get_communities(adj, all_nodes):
    """
    BFS connected-components.
    Passing all_nodes ensures isolated nodes still appear as
    single-node communities — required by the spec.
    """
    visited     = set()
    communities = []

    for node in all_nodes:
        if node not in visited:
            component = []
            queue = deque([node])
            visited.add(node)
            while queue:
                n = queue.popleft()
                component.append(n)
                for neighbor in adj.get(n, set()):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            communities.append(sorted(component))

    return communities


def compute_modularity(communities, current_adj, orig_degree, orig_m):
    """
    Q = (1/2m) * Σ_{i,j in same community} (A_ij - k_i*k_j / 2m)

    Hint 2: A_ij = 1 ONLY if BOTH j in current_adj[i] AND i in current_adj[j]
    Hint 5: k_i, k_j, m are from the ORIGINAL graph — never updated
    """
    if orig_m == 0:
        return 0.0

    two_m = 2.0 * orig_m
    q     = 0.0

    for community in communities:
        for i in community:
            ki = orig_degree[i]
            for j in community:
                kj   = orig_degree[j]
                # Hint 2: both directions must exist in CURRENT graph
                a_ij = 1 if (j in current_adj.get(i, set()) and
                             i in current_adj.get(j, set())) else 0
                q += a_ij - (ki * kj) / two_m

    return q / two_m



# SPARK BETWEENNESS  (parallelised over root nodes)


def compute_betweenness_spark(sc, nodes, adj_dict):
    """
    Broadcast adjacency dict to all workers.
    Each task runs BFS from its assigned root nodes.
    Divide final credits by 2 — each undirected edge counted from both ends.
    """
    adj_bc = sc.broadcast(adj_dict)

    betweenness = (
        sc.parallelize(nodes, numSlices=sc.defaultParallelism * 2)
          .flatMap(lambda root: bfs_betweenness(root, adj_bc.value))
          .reduceByKey(lambda a, b: a + b)
          .mapValues(lambda x: x / 2.0)
          .collect()
    )

    adj_bc.unpersist()
    return betweenness

# Graph Construction Helper 
def emit_pairs(users_list):
    users = sorted(users_list)
    return [((users[i], users[j]), 1)
            for i in range(len(users))
            for j in range(i + 1, len(users))]



# MAIN


def main():
    filter_threshold        = int(sys.argv[1])
    input_file_path         = sys.argv[2]
    betweenness_output_path = sys.argv[3]
    community_output_path   = sys.argv[4]

    sc = SparkContext(appName="Task2_Girvan_Newman")
    sc.setLogLevel("WARN")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    raw    = sc.textFile(input_file_path)
    header = raw.first()
    data   = (raw.filter(lambda line: line != header)
                 .map(lambda line: line.strip().split(","))
                 .map(lambda x: (x[0], x[1])))

    # ── 2. Build graph ────────────────────────────────────────────────────────
    def emit_pairs(users):
        users = sorted(users)
        return [((users[i], users[j]), 1)
                for i in range(len(users))
                for j in range(i + 1, len(users))]

    edges = (data.map(lambda x: (x[1], x[0]))
                 .groupByKey()
                 .mapValues(list)
                 .flatMap(lambda x: emit_pairs(x[1]))
                 .reduceByKey(lambda a, b: a + b)
                 .filter(lambda x: x[1] >= filter_threshold)
                 .map(lambda x: x[0])
                 .collect())

    adjacency = defaultdict(set)
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)

    all_nodes = sorted(adjacency.keys())

    # ── 3. Task 2.1 — betweenness on original graph ───────────────────────────
    orig_betweenness = compute_betweenness_spark(sc, all_nodes,
                                                        dict(adjacency))
    orig_betweenness_sorted = sorted(orig_betweenness,
                                     key=lambda x: (-x[1], x[0][0]))

    with open(betweenness_output_path, "w") as f:
        for (u, v), bw in orig_betweenness_sorted:
            f.write(f"('{u}', '{v}'), {round(bw, 5)}\n")

    # ── 4. Task 2.2 — Girvan-Newman iterative removal ─────────────────────────

    # Original graph properties — FROZEN, never updated (Hint 5)
    orig_m      = len(edges)
    orig_degree = defaultdict(int)
    for u, v in edges:
        orig_degree[u] += 1
        orig_degree[v] += 1

    # Working copy of adjacency — mutated each iteration
    current_adj = defaultdict(set)
    for u, v in edges:
        current_adj[u].add(v)
        current_adj[v].add(u)

    remaining_edges = set(edges)

    # Baseline: modularity before any removals
    initial_communities = get_communities(dict(current_adj), all_nodes)
    best_q  = compute_modularity(initial_communities, current_adj,
                                             orig_degree, orig_m)
    best_communities = initial_communities

    # ── Main loop ─────────────────────────────────────────────────────────────
    # Hints 3 & 4: run until ALL edges are gone — no early exit.
    # This guarantees we find the true global modularity maximum.

    while remaining_edges:
        current_nodes = list(current_adj.keys())
        if not current_nodes:
            break

        # Recompute betweenness on current pruned graph
        current_bw = compute_betweenness_spark(sc, current_nodes,
                                               dict(current_adj))
        if not current_bw:
            break

        # Remove ALL edges tied for the highest betweenness simultaneously
        max_bw = max(bw for _, bw in current_bw)
        edges_to_remove = [(u, v) for (u, v), bw in current_bw
                           if bw == max_bw]

        for u, v in edges_to_remove:
            current_adj[u].discard(v)
            current_adj[v].discard(u)
            remaining_edges.discard((u, v))
            remaining_edges.discard((v, u))
            # Remove empty entries so isolated nodes don't pollute current_adj
            if not current_adj[u]:
                del current_adj[u]
            if not current_adj[v]:
                del current_adj[v]

        # Get communities — all_nodes captures newly isolated nodes
        communities = get_communities(dict(current_adj), all_nodes)

        # Modularity: A from current graph, k/m from original (Hints 2 & 5)
        q = compute_modularity(communities, current_adj, orig_degree, orig_m)

        # Track global best — never stop at a local decrease (Hint 3)
        if q > best_q:
            best_q = q
            best_communities = communities

        # NO early exit — exhaust all edges 

    # ── 5. Write community output ─────────────────────────────────────────────
    best_communities.sort(key=lambda c: (len(c), c[0]))

    with open(community_output_path, "w") as f:
        for community in best_communities:
            line = ", ".join(f"'{u}'" for u in community)
            f.write(line + "\n")

    sc.stop()


if __name__ == "__main__":
    main()
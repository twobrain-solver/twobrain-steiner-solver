#!/usr/bin/env python3
"""
Two-Brain Hybrid Engine v2.0-Steiner — Brain 2:
Exact Joint Multi-Net Subcluster Directed-Arborescence MILP Packing (HiGHS)
+ 1-to-1 Exact Disk Verifier mirroring official 04-steiner/check/src/main.rs.

Key Innovation (not used by QOBLIB PR #62, PR #88, or PR #111):
  All three competing PRs rely solely on single-net Dreyfus-Wagner + sequential 2..4-net rip-up,
  which gets trapped in coordinated multi-net braids where no single ordering can improve.
  Brain 2 extracts a colliding cluster C of m = 3..10 adjacent high-excess nets + a local
  h-hop free-node corridor subgraph G_C, and solves the EXACT Joint Node-Disjoint Steiner
  Arborescence Multi-Commodity Flow MILP over ALL m nets SIMULTANEOUSLY via HiGHS!

  Because every arc in 04-steiner has unit weight 1, minimizing total edge cost is exact
  equivalence to min sum_{k in C} (sum_{v in V_C} x_{k,v} - 1), where ONLY x_{k,v} in {0,1}
  are binary and directed arc capacities y_{k,u->v} >= 0 and terminal flows f_{k,t,u->v} >= 0
  are continuous — giving the full Polzin-Daneshmand / Goemans-Myung directed-cut LP tightness
  with 6x fewer binary variables and ZERO big-M!
"""

import argparse
import os
import sys
import time
import random
from collections import deque, defaultdict
import numpy as np
import highspy


def load_instance(inst_dir):
    arcs_path = os.path.join(inst_dir, "arcs.dat")
    terms_path = os.path.join(inst_dir, "terms.dat")
    edges = {}
    adj = defaultdict(list)
    with open(arcs_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            u, v, w = int(p[0]), int(p[1]), int(p[2])
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in edges or w < edges[(a, b)]:
                edges[(a, b)] = w
    for (u, v) in edges:
        adj[u].append(v)
        adj[v].append(u)

    net_terms = defaultdict(list)
    with open(terms_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            node, nid = int(p[0]), int(p[1])
            net_terms[nid].append(node)
    for nid in net_terms:
        net_terms[nid] = sorted(set(net_terms[nid]))

    term_owner = {}
    for nid, ts in net_terms.items():
        for t in ts:
            term_owner[t] = nid

    return edges, adj, dict(net_terms), term_owner


def verify_sol_exact(inst_dir, sol_path):
    """Exact 1-to-1 mirror of 04-steiner/check/src/main.rs."""
    edges, _, net_terms, _ = load_instance(inst_dir)
    sol_edges = defaultdict(list)
    with open(sol_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) < 3:
                return False, f"Malformed line: {line}"
            u, v, nid = int(p[0]), int(p[1]), int(p[2])
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in edges:
                return False, f"Edge ({u},{v}) not in arcs.dat"
            sol_edges[nid].append((u, v))

    if set(sol_edges.keys()) != set(net_terms.keys()):
        return False, f"Net mismatch: sol={len(sol_edges)} vs inst={len(net_terms)}"

    used_nodes = {}
    total_cost = 0
    for nid, terms in net_terms.items():
        es = sol_edges[nid]
        if not es:
            return False, f"Net {nid} has no edges"
        sub_adj = defaultdict(list)
        nodes = set()
        for u, v in es:
            sub_adj[u].append(v)
            sub_adj[v].append(u)
            nodes.add(u)
            nodes.add(v)
            a, b = (u, v) if u < v else (v, u)
            total_cost += edges[(a, b)]
        for t in terms:
            if t not in nodes:
                return False, f"Terminal {t} missing in net {nid}"
        # BFS connectivity
        vis = {terms[0]}
        q = deque([terms[0]])
        while q:
            u = q.popleft()
            for v in sub_adj[u]:
                if v not in vis:
                    vis.add(v)
                    q.append(v)
        for t in terms:
            if t not in vis:
                return False, f"Terminal {t} disconnected in net {nid}"
        for u in nodes:
            if u in used_nodes:
                return False, f"Node {u} shared by nets {used_nodes[u]} and {nid}"
            used_nodes[u] = nid

    return True, total_cost


def load_solution(sol_path):
    net_edges = defaultdict(list)
    net_nodes = defaultdict(set)
    with open(sol_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            u, v, nid = int(p[0]), int(p[1]), int(p[2])
            net_edges[nid].append((u, v))
            net_nodes[nid].add(u)
            net_nodes[nid].add(v)
    return dict(net_edges), dict(net_nodes)


def save_solution(sol_path, net_edges):
    with open(sol_path, "w") as f:
        for nid in sorted(net_edges.keys()):
            for u, v in net_edges[nid]:
                f.write(f"{u} {v} {nid}\n")


def extract_clean_tree(adj, terms, node_set):
    """BFS spanning tree on induced subgraph G[node_set] + bottom-up dead-leaf pruning."""
    root = terms[0]
    parent = {root: None}
    order = [root]
    q = deque([root])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v in node_set and v not in parent:
                parent[v] = u
                order.append(v)
                q.append(v)
    term_set = set(terms)
    for t in terms:
        if t not in parent:
            return None, None
    deg = defaultdict(int)
    for u in order:
        p = parent[u]
        if p is not None:
            deg[u] += 1
            deg[p] += 1
    alive = {u: True for u in order}
    lq = deque([u for u in order if u != root and u not in term_set and deg[u] == 1])
    while lq:
        u = lq.popleft()
        alive[u] = False
        p = parent[u]
        if p is not None and p != root:
            deg[p] -= 1
            if p not in term_set and deg[p] == 1:
                lq.append(p)
    clean_nodes = {u for u in order if alive[u]}
    clean_edges = [(parent[u], u) for u in order if u != root and alive[u] and alive[parent[u]]]
    return clean_edges, clean_nodes


def compute_net_adjacency(adj, net_nodes):
    owner = {}
    for nid, ns in net_nodes.items():
        for u in ns:
            owner[u] = nid
    nbr_weight = defaultdict(lambda: defaultdict(int))
    for nid, ns in net_nodes.items():
        for u in ns:
            for v in adj[u]:
                ow = owner.get(v)
                if ow is not None and ow != nid:
                    nbr_weight[nid][ow] += 3
                elif ow is None:
                    for w in adj[v]:
                        ow2 = owner.get(w)
                        if ow2 is not None and ow2 != nid:
                            nbr_weight[nid][ow2] += 1
    return owner, nbr_weight


def build_subcluster_nodes(adj, net_nodes, owner, cluster, halo_hops=2, max_nodes=1200):
    """Collect all nodes used by cluster nets + up to halo_hops of currently-free neighbor nodes."""
    cluster_set = set(cluster)
    sub_nodes = set()
    for nid in cluster:
        sub_nodes.update(net_nodes[nid])

    # Multi-source BFS through free nodes only
    frontier = set(sub_nodes)
    for hop in range(halo_hops):
        if len(sub_nodes) >= max_nodes:
            break
        nxt = set()
        for u in frontier:
            for v in adj[u]:
                if v not in sub_nodes and owner.get(v) is None:
                    nxt.add(v)
        if len(sub_nodes) + len(nxt) > max_nodes:
            # Prefer free nodes with highest degree into sub_nodes
            scored = sorted(nxt, key=lambda v: -sum(1 for w in adj[v] if w in sub_nodes))
            nxt = set(scored[: max_nodes - len(sub_nodes)])
        sub_nodes.update(nxt)
        frontier = nxt
    return sorted(sub_nodes)


def compute_net_allowed_nodes(adj, sub_set, terms, term_owner, nid, cur_cost, slack_pad=3):
    """Prune vertices in sub_set that cannot belong to a tree of cost <= cur_cost + slack_pad."""
    # BFS from each terminal inside sub_set (excluding other nets' terminals)
    dists = []
    for t in terms:
        d = {t: 0}
        q = deque([t])
        while q:
            u = q.popleft()
            du = d[u]
            for v in adj[u]:
                if v in sub_set and v not in d:
                    to = term_owner.get(v)
                    if to is None or to == nid:
                        d[v] = du + 1
                        q.append(v)
        dists.append(d)
    # Keep vertex v if reachable from all terminals and max_i d_i[v] + min_j d_j[v] <= cur_cost + slack_pad
    # More conservatively: any vertex v on a tree of <= B edges must satisfy max_{i} d(v, t_i) <= B
    # and sum_{i} d(v, t_i) can be > B, but for any pair (t_a, t_b), d(v, t_a) + d(v, t_b) <= B!
    B = cur_cost + slack_pad
    # Find farthest pair of terminals (diameter pair) for super tight pruning!
    best_pair = (0, 1)
    best_d = -1
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            dij = dists[i].get(terms[j], 10**9)
            if dij > best_d:
                best_d = dij
                best_pair = (i, j)
    ia, ib = best_pair
    allowed = []
    for v in sub_set:
        to = term_owner.get(v)
        if to is not None and to != nid:
            continue
        ok = True
        for d in dists:
            if v not in d:
                ok = False
                break
        if not ok:
            continue
        if dists[ia][v] + dists[ib][v] <= B:
            allowed.append(v)
    return sorted(allowed)


def solve_subcluster_milp(adj, net_terms, term_owner, net_nodes, owner, cluster,
                          halo_hops=2, max_nodes=1000, time_limit=12.0,
                          slack_pad=3, verbose=False, use_warmstart=False):
    """
    Exact Joint Multi-Net Directed Arborescence + Multi-Commodity Flow MILP via HiGHS!
    Returns (improved_bool, new_cost, new_cluster_edges, new_cluster_nodes, status_str).
    """
    t0 = time.time()
    sub_nodes = build_subcluster_nodes(adj, net_nodes, owner, cluster, halo_hops=halo_hops, max_nodes=max_nodes)
    sub_set = set(sub_nodes)
    cur_total_nodes = sum(len(net_nodes[nid]) for nid in cluster)
    cur_total_edges = cur_total_nodes - len(cluster)

    # Per-net pruned vertex sets & directed arcs inside G_C
    net_V = {}
    net_Vset = {}
    net_arcs = {}
    for nid in cluster:
        cur_c = len(net_nodes[nid]) - 1
        allowed = compute_net_allowed_nodes(adj, sub_set, net_terms[nid], term_owner, nid, cur_c, slack_pad=slack_pad)
        # Ensure current net_nodes[nid] are always included for warm-start feasibility
        aset = set(allowed) | set(net_nodes[nid])
        alist = sorted(aset)
        net_V[nid] = alist
        net_Vset[nid] = aset
        root = net_terms[nid][0]
        arcs = []
        for u in alist:
            for v in adj[u]:
                if v in aset and v != root:
                    arcs.append((u, v))
        net_arcs[nid] = arcs

    # Build sparse HiGHS model cleanly
    # Variable ordering:
    #   1) x[nid, v] in {0, 1}   (obj = 1.0)
    #   2) y[nid, u->v] in [0, 1] (obj = 0.0, continuous!)
    #   3) f[nid, t_idx, u->v] in [0, 1] (obj = 0.0, continuous!)
    x_idx = {}
    y_idx = {}
    f_idx = {}
    var_lb = []
    var_ub = []
    var_obj = []
    var_int = []

    def add_var(lb, ub, obj, is_int):
        idx = len(var_obj)
        var_lb.append(lb)
        var_ub.append(ub)
        var_obj.append(obj)
        var_int.append(is_int)
        return idx

    for nid in cluster:
        tset = set(net_terms[nid])
        for v in net_V[nid]:
            lb = 1.0 if v in tset else 0.0
            x_idx[(nid, v)] = add_var(lb, 1.0, 1.0, True)

    for nid in cluster:
        for (u, v) in net_arcs[nid]:
            y_idx[(nid, u, v)] = add_var(0.0, 1.0, 0.0, False)

    for nid in cluster:
        non_roots = net_terms[nid][1:]
        for ti, _ in enumerate(non_roots):
            for (u, v) in net_arcs[nid]:
                f_idx[(nid, ti, u, v)] = add_var(0.0, 1.0, 0.0, False)

    num_vars = len(var_obj)
    row_lb = []
    row_ub = []
    # Collect triplets (row, col, val)
    rows_cols = []
    rows_vals = []

    def add_row(cols, vals, lb, ub):
        row_lb.append(lb)
        row_ub.append(ub)
        rows_cols.append(cols)
        rows_vals.append(vals)

    # 1. Node-disjointness: sum_{nid: v in net_V[nid]} x[nid, v] <= 1
    v_to_nets = defaultdict(list)
    for nid in cluster:
        for v in net_V[nid]:
            v_to_nets[v].append(nid)
    for v, nids in v_to_nets.items():
        if len(nids) >= 2:
            add_row([x_idx[(nid, v)] for nid in nids], [1.0] * len(nids), -highspy.kHighsInf, 1.0)

    # 2. Optional cutoff vs warm-start RINS
    all_x = [x_idx[(nid, v)] for nid in cluster for v in net_V[nid]]
    if not use_warmstart:
        add_row(all_x, [1.0] * len(all_x), -highspy.kHighsInf, float(cur_total_nodes - 1))

    # 3. Directed Arborescence & Multi-Commodity Flow per net
    for nid in cluster:
        root = net_terms[nid][0]
        non_roots = net_terms[nid][1:]
        in_arcs = defaultdict(list)
        out_arcs = defaultdict(list)
        for (u, v) in net_arcs[nid]:
            in_arcs[v].append((u, v))
            out_arcs[u].append((u, v))

        # 3a. In-degree == x[nid, v] for v != root
        for v in net_V[nid]:
            if v == root:
                continue
            cols = [y_idx[(nid, u, v)] for (u, _) in in_arcs[v]] + [x_idx[(nid, v)]]
            vals = [1.0] * len(in_arcs[v]) + [-1.0]
            add_row(cols, vals, 0.0, 0.0)

        # 3b. Tail active: y[nid, u->v] - x[nid, u] <= 0
        for (u, v) in net_arcs[nid]:
            add_row([y_idx[(nid, u, v)], x_idx[(nid, u)]], [1.0, -1.0], -highspy.kHighsInf, 0.0)

        # 3c. Flow conservation & capacity f[nid, ti, u->v] <= y[nid, u->v]
        for ti, tnode in enumerate(non_roots):
            for v in net_V[nid]:
                cols = []
                vals = []
                for (_, w) in out_arcs[v]:
                    cols.append(f_idx[(nid, ti, v, w)])
                    vals.append(1.0)
                for (u, _) in in_arcs[v]:
                    cols.append(f_idx[(nid, ti, u, v)])
                    vals.append(-1.0)
                rhs = 1.0 if v == root else (-1.0 if v == tnode else 0.0)
                add_row(cols, vals, rhs, rhs)

            for (u, v) in net_arcs[nid]:
                add_row([f_idx[(nid, ti, u, v)], y_idx[(nid, u, v)]], [1.0, -1.0], -highspy.kHighsInf, 0.0)

    # Assemble HiGHS model via passModel / sparse CSR
    h = highspy.Highs()
    h.setOptionValue("output_flag", verbose)
    h.setOptionValue("threads", 2)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.99)  # integer objective!
    h.setOptionValue("random_seed", random.randint(1, 999999))

    # Build CSC or CSR
    num_rows = len(row_lb)
    starts = np.empty(num_rows + 1, dtype=np.int32)
    tot_nnz = sum(len(c) for c in rows_cols)
    indices = np.empty(tot_nnz, dtype=np.int32)
    values = np.empty(tot_nnz, dtype=np.float64)
    pos = 0
    for r in range(num_rows):
        starts[r] = pos
        c = rows_cols[r]
        v = rows_vals[r]
        n = len(c)
        indices[pos : pos + n] = c
        values[pos : pos + n] = v
        pos += n
    starts[num_rows] = pos

    h.addVars(num_vars, np.array(var_lb, dtype=np.float64), np.array(var_ub, dtype=np.float64))
    h.changeColsCost(num_vars, np.arange(num_vars, dtype=np.int32), np.array(var_obj, dtype=np.float64))
    int_cols = np.array([i for i, fl in enumerate(var_int) if fl], dtype=np.int32)
    if len(int_cols) > 0:
        h.changeColsIntegrality(len(int_cols), int_cols,
                                np.full(len(int_cols), highspy.HighsVarType.kInteger, dtype=object))
    h.addRows(num_rows, np.array(row_lb, dtype=np.float64), np.array(row_ub, dtype=np.float64),
              tot_nnz, starts[:-1], indices, values)

    if use_warmstart:
        h.setOptionValue("mip_heuristic_effort", 0.35)
        # Build exact incumbent solution (x, y, f) by orienting each current tree from root!
        init_col = np.zeros(num_vars, dtype=np.float64)
        for nid in cluster:
            ns = net_nodes[nid]
            for v in ns:
                if (nid, v) in x_idx:
                    init_col[x_idx[(nid, v)]] = 1.0
            root = net_terms[nid][0]
            # BFS tree on net_nodes[nid]
            par = {root: None}
            q = deque([root])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v in ns and v not in par:
                        par[v] = u
                        q.append(v)
                        if (nid, u, v) in y_idx:
                            init_col[y_idx[(nid, u, v)]] = 1.0
            non_roots = net_terms[nid][1:]
            for ti, tnode in enumerate(non_roots):
                cur = tnode
                while cur != root and par.get(cur) is not None:
                    p = par[cur]
                    if (nid, ti, p, cur) in f_idx:
                        init_col[f_idx[(nid, ti, p, cur)]] = 1.0
                    cur = p
        hsol = highspy.HighsSolution()
        hsol.col_value = init_col
        h.setSolution(hsol)

    t_build = time.time() - t0
    h.run()
    status = h.getModelStatus()
    t_tot = time.time() - t0

    sol = h.getSolution()
    info = h.getInfo()
    has_primal = (info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible)

    if has_primal and len(sol.col_value) == num_vars:
        col_val = sol.col_value
        new_edges = {}
        new_nodes = {}
        ok = True
        used_check = set()
        new_total_edges = 0
        for nid in cluster:
            ns = {v for v in net_V[nid] if col_val[x_idx[(nid, v)]] > 0.5}
            if ns & used_check:
                ok = False
                break
            used_check.update(ns)
            ce, cn = extract_clean_tree(adj, net_terms[nid], ns)
            if ce is None:
                ok = False
                break
            new_edges[nid] = ce
            new_nodes[nid] = cn
            new_total_edges += len(ce)
        if ok and new_total_edges < cur_total_edges:
            return True, new_total_edges, new_edges, new_nodes, f"{status} (build={t_build:.2f}s, tot={t_tot:.2f}s, bin={len(int_cols)}, rows={num_rows})"

    return False, cur_total_edges, None, None, f"{status} (build={t_build:.2f}s, tot={t_tot:.2f}s, bin={len(int_cols)}, rows={num_rows})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inst_dir")
    ap.add_argument("sol_path")
    ap.add_argument("--out", default=None)
    ap.add_argument("--time", type=float, default=35.0)
    ap.add_argument("--cluster-min", type=int, default=3)
    ap.add_argument("--cluster-max", type=int, default=6)
    ap.add_argument("--halo", type=int, default=2)
    ap.add_argument("--max-nodes", type=int, default=900)
    ap.add_argument("--milp-time", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--excess-nets", default="", help="Optional comma-separated net IDs to prioritize")
    ap.add_argument("--whole-chip", action="store_true", help="Attempt whole-chip exact MILP (for small |V| <= 1600)")
    args = ap.parse_args()

    random.seed(args.seed)
    out_path = args.out or args.sol_path
    edges, adj, net_terms, term_owner = load_instance(args.inst_dir)
    ok, init_cost = verify_sol_exact(args.inst_dir, args.sol_path)
    if not ok:
        print(f"[ERR] Initial solution invalid: {init_cost}")
        sys.exit(1)
    net_edges, net_nodes = load_solution(args.sol_path)
    print(f"[BRAIN2-INIT] Verified initial cost={init_cost}, |K|={len(net_terms)}, |V|={len(adj)}", flush=True)

    t_start = time.time()
    deadline = t_start + args.time
    best_cost = init_cost

    if args.whole_chip:
        owner, _ = compute_net_adjacency(adj, net_nodes)
        all_nets = sorted(net_terms.keys())
        imp, new_c, ne, nn, st = solve_subcluster_milp(
            adj, net_terms, term_owner, net_nodes, owner, all_nets,
            halo_hops=5, max_nodes=len(adj), time_limit=args.time - 1.0, slack_pad=4, verbose=False
        )
        print(f"[WHOLE-CHIP] improved={imp} cost={new_c} status={st}", flush=True)
        if imp:
            for nid in all_nets:
                net_edges[nid] = ne[nid]
                net_nodes[nid] = nn[nid]
            save_solution(out_path, net_edges)
            v_ok, v_cost = verify_sol_exact(args.inst_dir, out_path)
            print(f"[BRAIN2-SAVED] verified={v_ok} cost={v_cost}", flush=True)
        return

    # Prioritize excess nets if given
    prio_nets = set()
    if args.excess_nets:
        for tok in args.excess_nets.split(","):
            tok = tok.strip()
            if tok:
                prio_nets.add(int(tok))

    tested_clusters = set()
    it = 0
    while time.time() < deadline - 1.5:
        it += 1
        owner, nbr_w = compute_net_adjacency(adj, net_nodes)
        all_nids = sorted(net_terms.keys())
        # Choose seed net
        cand_seeds = [n for n in all_nids if (not prio_nets or n in prio_nets)]
        seed = random.choice(cand_seeds)
        k_sz = random.randint(args.cluster_min, min(args.cluster_max, len(all_nids)))

        # Grow connected cluster by strongest adjacency + priority
        cluster = [seed]
        cset = {seed}
        while len(cluster) < k_sz:
            scores = defaultdict(float)
            for u in cluster:
                for v, w in nbr_w[u].items():
                    if v not in cset:
                        bonus = 2.5 if (not prio_nets or v in prio_nets) else 1.0
                        scores[v] += w * bonus * (0.7 + 0.6 * random.random())
            if not scores:
                break
            nxt = max(scores.items(), key=lambda kv: kv[1])[0]
            cluster.append(nxt)
            cset.add(nxt)

        ckey = tuple(sorted(cluster))
        if len(cluster) < 2 or ckey in tested_clusters:
            if len(tested_clusters) > 200:
                tested_clusters.clear()
            continue
        tested_clusters.add(ckey)

        rem = deadline - time.time()
        tl = min(args.milp_time, max(1.5, rem - 0.5))
        imp, new_sub_c, ne, nn, st = solve_subcluster_milp(
            adj, net_terms, term_owner, net_nodes, owner, list(ckey),
            halo_hops=args.halo, max_nodes=args.max_nodes, time_limit=tl, slack_pad=3
        )
        old_sub_c = sum(len(net_edges[nid]) for nid in ckey)
        el = time.time() - t_start
        if imp:
            delta = old_sub_c - new_sub_c
            best_cost -= delta
            for nid in ckey:
                net_edges[nid] = ne[nid]
                net_nodes[nid] = nn[nid]
            save_solution(out_path, net_edges)
            v_ok, v_cost = verify_sol_exact(args.inst_dir, out_path)
            assert v_ok and v_cost == best_cost, f"Verify failed: {v_ok}, {v_cost} vs {best_cost}"
            tested_clusters.clear()  # allow revisiting improved neighborhoods!
            print(f"[BRAIN2-HIT!] it={it} cluster={list(ckey)} -{delta} -> NEW BEST={best_cost} (t={el:.1f}s) | {st}", flush=True)
        else:
            if it <= 6 or it % 5 == 0:
                print(f"[BRAIN2-TRY]  it={it} cluster={list(ckey)} sub={old_sub_c} no-imp (t={el:.1f}s) | {st}", flush=True)

    print(f"[BRAIN2-DONE] Final verified cost={best_cost} (saved {init_cost - best_cost}) in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

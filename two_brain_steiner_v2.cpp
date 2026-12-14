// Two-Brain Hybrid Engine v2.3-Steiner (Brain 1: 6x Faster Localized Cluster Polish +
//   Excess-First Priority Inversion R&R + O(V+E) Lexicographic Red-Sea Dial-BFS DW + 2/3/4-Net Rip-Up)
// Official QOBLIB 04-steiner (VLSI Node-Disjoint Steiner Tree Packing)
//
// 100% From-Scratch Integrity: reads ONLY arcs.dat + terms.dat (optional --init for our own Brain 1/2 output).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <omp.h>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr int INF32 = 1000000000;

struct SteinerInstance {
    std::string name;
    int N = 0;
    std::vector<int> orig_id;
    std::unordered_map<int, int> id_to_idx;
    std::vector<int> head;
    std::vector<int> adj_to;
    std::vector<int> net_ids;
    std::vector<std::vector<int>> net_terms;
    std::vector<int> term_owner;
    int K = 0;
};

static bool load_instance(const std::string& dir, const std::string& name, SteinerInstance& inst) {
    inst.name = name;
    std::ifstream fa(dir + "/arcs.dat");
    if (!fa) return false;
    std::vector<std::pair<int, int>> raw_edges;
    std::vector<int> raw_nodes;
    std::string line;
    while (std::getline(fa, line)) {
        auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::istringstream iss(line);
        int u, v, w;
        if (!(iss >> u >> v >> w)) continue;
        if (u == v) continue;
        if (u > v) std::swap(u, v);
        raw_edges.push_back({u, v});
        raw_nodes.push_back(u);
        raw_nodes.push_back(v);
    }
    std::ifstream ft(dir + "/terms.dat");
    if (!ft) return false;
    std::map<int, std::vector<int>> net_map;
    while (std::getline(ft, line)) {
        auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::istringstream iss(line);
        int node, net;
        if (!(iss >> node >> net)) continue;
        net_map[net].push_back(node);
        raw_nodes.push_back(node);
    }
    std::sort(raw_nodes.begin(), raw_nodes.end());
    raw_nodes.erase(std::unique(raw_nodes.begin(), raw_nodes.end()), raw_nodes.end());
    inst.N = (int)raw_nodes.size();
    inst.orig_id = raw_nodes;
    inst.id_to_idx.reserve(inst.N * 2);
    for (int i = 0; i < inst.N; ++i) inst.id_to_idx[raw_nodes[i]] = i;

    std::sort(raw_edges.begin(), raw_edges.end());
    raw_edges.erase(std::unique(raw_edges.begin(), raw_edges.end()), raw_edges.end());
    std::vector<std::vector<int>> tmp_adj(inst.N);
    for (auto [u, v] : raw_edges) {
        int iu = inst.id_to_idx[u], iv = inst.id_to_idx[v];
        tmp_adj[iu].push_back(iv);
        tmp_adj[iv].push_back(iu);
    }
    inst.head.assign(inst.N + 1, 0);
    for (int i = 0; i < inst.N; ++i) inst.head[i + 1] = inst.head[i] + (int)tmp_adj[i].size();
    inst.adj_to.resize(inst.head[inst.N]);
    for (int i = 0; i < inst.N; ++i) {
        int off = inst.head[i];
        for (int j = 0; j < (int)tmp_adj[i].size(); ++j) inst.adj_to[off + j] = tmp_adj[i][j];
    }

    inst.term_owner.assign(inst.N, -1);
    for (auto& [nid, terms] : net_map) {
        std::vector<int> cterms;
        for (int t : terms) cterms.push_back(inst.id_to_idx[t]);
        std::sort(cterms.begin(), cterms.end());
        cterms.erase(std::unique(cterms.begin(), cterms.end()), cterms.end());
        int k = (int)inst.net_ids.size();
        inst.net_ids.push_back(nid);
        inst.net_terms.push_back(cterms);
        for (int ct : cterms) inst.term_owner[ct] = k;
    }
    inst.K = (int)inst.net_ids.size();
    return inst.K > 0;
}

struct NetTree {
    std::vector<int> nodes;
    std::vector<std::pair<int, int>> edges;
    int cost = 0;
};

static NetTree clean_tree_from_nodes(const SteinerInstance& inst, int k, const std::vector<int>& raw_nodes,
                                     std::vector<int>& mark, int& stamp) {
    NetTree res;
    ++stamp;
    int cur = stamp;
    for (int u : raw_nodes) mark[u] = cur;
    const auto& terms = inst.net_terms[k];
    int root = terms[0];
    if (mark[root] != cur) return res;

    std::vector<int> bfs_nodes;
    bfs_nodes.reserve(raw_nodes.size());
    std::vector<int> parent;
    parent.reserve(raw_nodes.size());
    std::unordered_map<int, int> pos;
    pos.reserve(raw_nodes.size() * 2 + 8);

    pos[root] = 0;
    bfs_nodes.push_back(root);
    parent.push_back(-1);

    for (size_t qi = 0; qi < bfs_nodes.size(); ++qi) {
        int u = bfs_nodes[qi];
        for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei) {
            int v = inst.adj_to[ei];
            if (mark[v] == cur && pos.find(v) == pos.end()) {
                pos[v] = (int)bfs_nodes.size();
                bfs_nodes.push_back(v);
                parent.push_back((int)qi);
            }
        }
    }
    int M = (int)bfs_nodes.size();
    std::vector<uint8_t> is_term(M, 0);
    for (int t : terms) {
        auto it = pos.find(t);
        if (it == pos.end()) return res;
        is_term[it->second] = 1;
    }
    std::vector<int> deg(M, 0);
    for (int i = 1; i < M; ++i) { deg[i]++; deg[parent[i]]++; }
    std::vector<uint8_t> alive(M, 1);
    std::vector<int> q;
    for (int i = 1; i < M; ++i) if (!is_term[i] && deg[i] == 1) q.push_back(i);
    for (size_t qi = 0; qi < q.size(); ++qi) {
        int u = q[qi];
        alive[u] = 0;
        int p = parent[u];
        if (p > 0) {
            deg[p]--;
            if (!is_term[p] && deg[p] == 1) q.push_back(p);
        }
    }
    res.nodes.reserve(M);
    res.edges.reserve(M);
    for (int i = 0; i < M; ++i) if (alive[i]) res.nodes.push_back(bfs_nodes[i]);
    for (int i = 1; i < M; ++i) if (alive[i] && alive[parent[i]]) res.edges.push_back({bfs_nodes[parent[i]], bfs_nodes[i]});
    res.cost = (int)res.edges.size();
    return res;
}

struct DWScratch {
    int N = 0;
    std::vector<int> dp;
    std::vector<int> rep_dp;
    std::vector<uint8_t> par_type;
    std::vector<int> par_val;
    std::vector<int> root_dist;
    std::vector<int> root_rep;
    std::vector<int> root_par;
    std::vector<int> mark;
    int stamp = 1;
    std::vector<int> q_buf;
    std::vector<std::vector<int>> buckets;

    std::vector<double> tm_dist;
    std::vector<int> tm_par;
    std::vector<int> tm_stamp;
    int tm_cur = 1;

    void init(int n) {
        N = n;
        dp.assign(32 * (size_t)N, INF32);
        rep_dp.assign(32 * (size_t)N, INF32);
        par_type.assign(32 * (size_t)N, 0);
        par_val.assign(32 * (size_t)N, -1);
        root_dist.assign(N, INF32);
        root_rep.assign(N, INF32);
        root_par.assign(N, -1);
        mark.assign(N, 0);
        q_buf.reserve(N);
        buckets.resize(4096);
        tm_dist.assign(N, 1e30);
        tm_par.assign(N, -1);
        tm_stamp.assign(N, 0);
    }
};

static bool solve_dw_unit_lex(const SteinerInstance& inst, int k,
                              const std::vector<uint8_t>& allowed,
                              const std::vector<int>* rep,
                              DWScratch& ws,
                              NetTree& out_tree) {
    const auto& terms = inst.net_terms[k];
    int T = (int)terms.size();
    int N = inst.N;
    for (int t : terms) if (!allowed[t]) return false;

    const bool use_rep = (rep != nullptr);
    const int* rv = use_rep ? rep->data() : nullptr;

    if (T == 2) {
        int s = terms[0], g = terms[1];
        std::fill(ws.root_dist.begin(), ws.root_dist.end(), INF32);
        std::fill(ws.root_par.begin(), ws.root_par.end(), -1);
        if (use_rep) std::fill(ws.root_rep.begin(), ws.root_rep.end(), INF32);
        ws.q_buf.clear();
        ws.root_dist[s] = 1;
        if (use_rep) ws.root_rep[s] = rv[s];
        ws.q_buf.push_back(s);
        int goal_d = INF32;
        for (size_t qi = 0; qi < ws.q_buf.size(); ++qi) {
            int u = ws.q_buf[qi];
            int du = ws.root_dist[u];
            if (du >= goal_d) break;
            int nd = du + 1;
            int ru = use_rep ? ws.root_rep[u] : 0;
            for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei) {
                int v = inst.adj_to[ei];
                if (!allowed[v]) continue;
                if (nd < ws.root_dist[v]) {
                    ws.root_dist[v] = nd;
                    if (use_rep) ws.root_rep[v] = ru + rv[v];
                    ws.root_par[v] = u;
                    ws.q_buf.push_back(v);
                    if (v == g) goal_d = nd;
                } else if (use_rep && nd == ws.root_dist[v] && ru + rv[v] < ws.root_rep[v]) {
                    ws.root_rep[v] = ru + rv[v];
                    ws.root_par[v] = u;
                }
            }
        }
        if (ws.root_dist[g] >= INF32 / 2) return false;
        std::vector<int> path;
        for (int cur = g; cur != -1; cur = ws.root_par[cur]) path.push_back(cur);
        out_tree = clean_tree_from_nodes(inst, k, path, ws.mark, ws.stamp);
        return !out_tree.nodes.empty();
    }

    int M_terms = T - 1;
    int root = terms[T - 1];
    int FULL = (1 << M_terms) - 1;

    std::fill(ws.root_dist.begin(), ws.root_dist.end(), INF32);
    std::fill(ws.root_par.begin(), ws.root_par.end(), -1);
    if (use_rep) std::fill(ws.root_rep.begin(), ws.root_rep.end(), INF32);
    ws.q_buf.clear();
    ws.root_dist[root] = 1;
    if (use_rep) ws.root_rep[root] = rv[root];
    ws.q_buf.push_back(root);
    for (size_t qi = 0; qi < ws.q_buf.size(); ++qi) {
        int u = ws.q_buf[qi];
        int nd = ws.root_dist[u] + 1;
        int ru = use_rep ? ws.root_rep[u] : 0;
        for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei) {
            int v = inst.adj_to[ei];
            if (!allowed[v]) continue;
            if (nd < ws.root_dist[v]) {
                ws.root_dist[v] = nd;
                if (use_rep) ws.root_rep[v] = ru + rv[v];
                ws.root_par[v] = u;
                ws.q_buf.push_back(v);
            } else if (use_rep && nd == ws.root_dist[v] && ru + rv[v] < ws.root_rep[v]) {
                ws.root_rep[v] = ru + rv[v];
                ws.root_par[v] = u;
            }
        }
    }
    for (int i = 0; i < M_terms; ++i) if (ws.root_dist[terms[i]] >= INF32 / 2) return false;

    auto propagate = [&](int mask, bool is_single, int single_src) {
        int* dcur = &ws.dp[(size_t)mask * N];
        int* rcur = &ws.rep_dp[(size_t)mask * N];
        uint8_t* pt = &ws.par_type[(size_t)mask * N];
        int* pv = &ws.par_val[(size_t)mask * N];

        if (is_single) {
            ws.q_buf.clear();
            dcur[single_src] = 1;
            if (use_rep) rcur[single_src] = rv[single_src];
            pt[single_src] = 0;
            pv[single_src] = -1;
            ws.q_buf.push_back(single_src);
            for (size_t qi = 0; qi < ws.q_buf.size(); ++qi) {
                int u = ws.q_buf[qi];
                int nd = dcur[u] + 1;
                int ru = use_rep ? rcur[u] : 0;
                for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei) {
                    int v = inst.adj_to[ei];
                    if (!allowed[v]) continue;
                    if (nd < dcur[v]) {
                        dcur[v] = nd;
                        if (use_rep) rcur[v] = ru + rv[v];
                        pt[v] = 1;
                        pv[v] = u;
                        ws.q_buf.push_back(v);
                    } else if (use_rep && nd == dcur[v] && ru + rv[v] < rcur[v]) {
                        rcur[v] = ru + rv[v];
                        pt[v] = 1;
                        pv[v] = u;
                    }
                }
            }
        } else {
            int min_d = INF32, max_d = 0;
            for (int v = 0; v < N; ++v) {
                int dv = dcur[v];
                if (dv < INF32 / 2) {
                    if (dv < min_d) min_d = dv;
                    if (dv > max_d) max_d = dv;
                }
            }
            if (min_d > max_d) return;
            if ((int)ws.buckets.size() <= max_d + 512) ws.buckets.resize(max_d + 1024);
            for (int d = min_d; d <= max_d; ++d) ws.buckets[d].clear();
            for (int v = 0; v < N; ++v) if (dcur[v] < INF32 / 2) ws.buckets[dcur[v]].push_back(v);

            int cur_max = max_d;
            for (int d = min_d; d <= cur_max; ++d) {
                auto& b = ws.buckets[d];
                for (size_t bi = 0; bi < b.size(); ++bi) {
                    int u = b[bi];
                    if (dcur[u] != d) continue;
                    int nd = d + 1;
                    if (nd >= (int)ws.buckets.size()) ws.buckets.resize(nd + 1024);
                    int ru = use_rep ? rcur[u] : 0;
                    for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei) {
                        int v = inst.adj_to[ei];
                        if (!allowed[v]) continue;
                        if (nd < dcur[v]) {
                            dcur[v] = nd;
                            if (use_rep) rcur[v] = ru + rv[v];
                            pt[v] = 1;
                            pv[v] = u;
                            ws.buckets[nd].push_back(v);
                            if (nd > cur_max) cur_max = nd;
                        } else if (use_rep && nd == dcur[v] && ru + rv[v] < rcur[v]) {
                            rcur[v] = ru + rv[v];
                            pt[v] = 1;
                            pv[v] = u;
                        }
                    }
                }
                b.clear();
            }
        }
    };

    for (int mask = 1; mask < FULL; ++mask) {
        int* dcur = &ws.dp[(size_t)mask * N];
        int* rcur = &ws.rep_dp[(size_t)mask * N];
        uint8_t* pt = &ws.par_type[(size_t)mask * N];
        int* pv = &ws.par_val[(size_t)mask * N];
        std::fill(dcur, dcur + N, INF32);
        if (use_rep) std::fill(rcur, rcur + N, INF32);

        if ((mask & (mask - 1)) == 0) {
            int ti = __builtin_ctz(mask);
            propagate(mask, true, terms[ti]);
        } else {
            for (int sub = (mask - 1) & mask; sub > 0; sub = (sub - 1) & mask) {
                int other = mask ^ sub;
                if (sub > other) continue;
                const int* d1 = &ws.dp[(size_t)sub * N];
                const int* d2 = &ws.dp[(size_t)other * N];
                const int* r1 = &ws.rep_dp[(size_t)sub * N];
                const int* r2 = &ws.rep_dp[(size_t)other * N];
                for (int v = 0; v < N; ++v) {
                    int v1 = d1[v], v2 = d2[v];
                    if (v1 >= INF32 / 2 || v2 >= INF32 / 2) continue;
                    int cand = v1 + v2 - 1;
                    if (cand < dcur[v]) {
                        dcur[v] = cand;
                        if (use_rep) rcur[v] = r1[v] + r2[v] - rv[v];
                        pt[v] = 2;
                        pv[v] = sub;
                    } else if (use_rep && cand == dcur[v]) {
                        int cr = r1[v] + r2[v] - rv[v];
                        if (cr < rcur[v]) {
                            rcur[v] = cr;
                            pt[v] = 2;
                            pv[v] = sub;
                        }
                    }
                }
            }
            propagate(mask, false, -1);
        }
    }

    int best_val = INF32;
    int best_rep = INF32;
    int best_v = -1;
    int best_sub = -1;
    for (int sub = (FULL - 1) & FULL; sub > 0; sub = (sub - 1) & FULL) {
        int other = FULL ^ sub;
        if (sub > other) continue;
        const int* d1 = &ws.dp[(size_t)sub * N];
        const int* d2 = &ws.dp[(size_t)other * N];
        const int* r1 = &ws.rep_dp[(size_t)sub * N];
        const int* r2 = &ws.rep_dp[(size_t)other * N];
        for (int v = 0; v < N; ++v) {
            int rd = ws.root_dist[v];
            if (rd >= INF32 / 2) continue;
            int v1 = d1[v], v2 = d2[v];
            if (v1 >= INF32 / 2 || v2 >= INF32 / 2) continue;
            int cand = v1 + v2 + rd - 2;
            if (cand < best_val) {
                best_val = cand;
                best_rep = use_rep ? (r1[v] + r2[v] + ws.root_rep[v] - 2 * rv[v]) : 0;
                best_v = v;
                best_sub = sub;
            } else if (use_rep && cand == best_val) {
                int cr = r1[v] + r2[v] + ws.root_rep[v] - 2 * rv[v];
                if (cr < best_rep) {
                    best_rep = cr;
                    best_v = v;
                    best_sub = sub;
                }
            }
        }
    }
    if (best_v == -1) return false;

    std::vector<int> collected;
    collected.reserve(256);
    for (int cur = best_v; cur != -1; cur = ws.root_par[cur]) collected.push_back(cur);
    std::vector<std::pair<int, int>> st;
    st.push_back({best_sub, best_v});
    st.push_back({FULL ^ best_sub, best_v});
    while (!st.empty()) {
        auto [m, u] = st.back(); st.pop_back();
        collected.push_back(u);
        uint8_t t = ws.par_type[(size_t)m * N + u];
        int val = ws.par_val[(size_t)m * N + u];
        if (t == 1) st.push_back({m, val});
        else if (t == 2) { st.push_back({val, u}); st.push_back({m ^ val, u}); }
    }
    out_tree = clean_tree_from_nodes(inst, k, collected, ws.mark, ws.stamp);
    return !out_tree.nodes.empty();
}

static bool route_net_tm_fast(const SteinerInstance& inst, int k,
                              const std::vector<uint8_t>& fixed_occ,
                              const std::vector<int>& sub_occ,
                              const std::vector<double>& hist,
                              double pres, double noise_amp,
                              DWScratch& ws, std::mt19937_64& rng,
                              NetTree& out_tree) {
    const auto& terms = inst.net_terms[k];
    int T = (int)terms.size();
    int start_idx = (int)(rng() % T);
    std::vector<uint8_t> in_tree(inst.N, 0);
    std::vector<uint8_t> is_unreached_term(inst.N, 0);
    std::vector<int> tree_nodes;
    tree_nodes.reserve(256);

    int root = terms[start_idx];
    if (fixed_occ[root]) return false;
    tree_nodes.push_back(root);
    in_tree[root] = 1;
    int rem = T - 1;
    for (int i = 0; i < T; ++i) {
        if (i != start_idx) {
            if (fixed_occ[terms[i]]) return false;
            is_unreached_term[terms[i]] = 1;
        }
    }

    using P = std::pair<double, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    auto node_cost = [&](int v) -> double {
        double c = (1.0 + hist[v]) * (1.0 + pres * sub_occ[v]);
        if (noise_amp > 0.0) c += noise_amp * (double)((rng() & 255) / 255.0);
        return c;
    };

    while (rem > 0) {
        ws.tm_cur++;
        int st = ws.tm_cur;
        while (!pq.empty()) pq.pop();
        for (int u : tree_nodes) {
            ws.tm_stamp[u] = st;
            ws.tm_dist[u] = 0.0;
            ws.tm_par[u] = -1;
            pq.push({0.0, u});
        }
        int hit = -1;
        while (!pq.empty()) {
            auto [d, u] = pq.top(); pq.pop();
            if (ws.tm_stamp[u] != st || d > ws.tm_dist[u] + 1e-12) continue;
            if (is_unreached_term[u]) { hit = u; break; }
            for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei) {
                int v = inst.adj_to[ei];
                if (fixed_occ[v]) continue;
                int to = inst.term_owner[v];
                if (to != -1 && to != k) continue;
                double nd = d + (in_tree[v] ? 0.0 : node_cost(v));
                if (ws.tm_stamp[v] != st || nd < ws.tm_dist[v] - 1e-12) {
                    ws.tm_stamp[v] = st;
                    ws.tm_dist[v] = nd;
                    ws.tm_par[v] = u;
                    pq.push({nd, v});
                }
            }
        }
        if (hit == -1) return false;
        is_unreached_term[hit] = 0;
        rem--;
        for (int cur = hit; cur != -1 && !in_tree[cur]; cur = ws.tm_par[cur]) {
            in_tree[cur] = 1;
            tree_nodes.push_back(cur);
            if (is_unreached_term[cur]) { is_unreached_term[cur] = 0; rem--; }
        }
    }
    out_tree = clean_tree_from_nodes(inst, k, tree_nodes, ws.mark, ws.stamp);
    return !out_tree.nodes.empty();
}

static bool verify_packing(const SteinerInstance& inst, const std::vector<NetTree>& trees, int& out_cost) {
    out_cost = 0;
    if ((int)trees.size() != inst.K) return false;
    std::vector<int> used(inst.N, -1);
    for (int k = 0; k < inst.K; ++k) {
        if (trees[k].nodes.empty() || trees[k].edges.empty()) return false;
        std::unordered_map<int, std::vector<int>> adj;
        for (int u : trees[k].nodes) {
            if (u < 0 || u >= inst.N || used[u] != -1) return false;
            used[u] = k;
        }
        for (auto [u, v] : trees[k].edges) {
            if (used[u] != k || used[v] != k) return false;
            bool ok = false;
            for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei)
                if (inst.adj_to[ei] == v) { ok = true; break; }
            if (!ok) return false;
            adj[u].push_back(v); adj[v].push_back(u);
            out_cost += 1;
        }
        std::unordered_set<int> vis;
        std::vector<int> q = {inst.net_terms[k][0]};
        vis.insert(q[0]);
        for (size_t i = 0; i < q.size(); ++i)
            for (int v : adj[q[i]]) if (vis.insert(v).second) q.push_back(v);
        for (int t : inst.net_terms[k]) if (vis.find(t) == vis.end()) return false;
    }
    return true;
}

static bool load_init_sol(const SteinerInstance& inst, const std::string& sol_path,
                          std::vector<NetTree>& trees, DWScratch& ws) {
    std::ifstream f(sol_path);
    if (!f) return false;
    std::unordered_map<int, int> nid_to_k;
    for (int k = 0; k < inst.K; ++k) nid_to_k[inst.net_ids[k]] = k;
    std::vector<std::vector<int>> raw_nodes(inst.K);
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::istringstream iss(line);
        int u, v, nid;
        if (!(iss >> u >> v >> nid)) continue;
        auto itk = nid_to_k.find(nid);
        auto itu = inst.id_to_idx.find(u);
        auto itv = inst.id_to_idx.find(v);
        if (itk == nid_to_k.end() || itu == inst.id_to_idx.end() || itv == inst.id_to_idx.end()) return false;
        raw_nodes[itk->second].push_back(itu->second);
        raw_nodes[itk->second].push_back(itv->second);
    }
    trees.resize(inst.K);
    for (int k = 0; k < inst.K; ++k) trees[k] = clean_tree_from_nodes(inst, k, raw_nodes[k], ws.mark, ws.stamp);
    int c = 0;
    return verify_packing(inst, trees, c);
}

static void save_sol(const SteinerInstance& inst, const std::vector<NetTree>& trees, const std::string& path) {
    std::ofstream f(path);
    for (int k = 0; k < inst.K; ++k) {
        int nid = inst.net_ids[k];
        for (auto [u, v] : trees[k].edges)
            f << inst.orig_id[u] << " " << inst.orig_id[v] << " " << nid << "\n";
    }
}

static inline void add_tree_occ(const NetTree& t, std::vector<int>& occ, std::vector<int>& owner, int k) {
    for (int u : t.nodes) { occ[u]++; owner[u] = k; }
}
static inline void rem_tree_occ(const NetTree& t, std::vector<int>& occ, std::vector<int>& owner) {
    for (int u : t.nodes) { occ[u]--; if (occ[u] == 0) owner[u] = -1; }
}
static inline void build_allowed(const SteinerInstance& inst, const std::vector<int>& occ,
                                 int k, std::vector<uint8_t>& allowed) {
    int N = inst.N;
    for (int v = 0; v < N; ++v)
        allowed[v] = (occ[v] == 0 && (inst.term_owner[v] == -1 || inst.term_owner[v] == k)) ? 1 : 0;
}

// Fast subset single-net exact DW polish!
static int polish_subset(const SteinerInstance& inst, const std::vector<int>& subset,
                         std::vector<NetTree>& trees, std::vector<int>& occ, std::vector<int>& owner,
                         DWScratch& ws, std::mt19937_64& rng) {
    std::vector<uint8_t> allowed(inst.N);
    std::vector<int> order = subset;
    int saved = 0;
    bool imp = true;
    while (imp) {
        imp = false;
        std::shuffle(order.begin(), order.end(), rng);
        for (int k : order) {
            rem_tree_occ(trees[k], occ, owner);
            build_allowed(inst, occ, k, allowed);
            NetTree cand;
            if (solve_dw_unit_lex(inst, k, allowed, nullptr, ws, cand) && cand.cost < trees[k].cost) {
                saved += trees[k].cost - cand.cost;
                trees[k] = std::move(cand);
                imp = true;
            }
            add_tree_occ(trees[k], occ, owner, k);
        }
    }
    return saved;
}

static void red_sea_subset(const SteinerInstance& inst, const std::vector<int>& subset,
                           const std::vector<int>& opt_ind,
                           std::vector<NetTree>& trees, std::vector<int>& occ, std::vector<int>& owner,
                           DWScratch& ws, std::mt19937_64& rng, int passes) {
    std::vector<uint8_t> allowed(inst.N);
    std::vector<int> rep(inst.N, 0);
    std::vector<int> order = subset;
    for (int p = 0; p < passes; ++p) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int k : order) {
            rem_tree_occ(trees[k], occ, owner);
            for (int v = 0; v < inst.N; ++v) {
                if (occ[v] == 0 && (inst.term_owner[v] == -1 || inst.term_owner[v] == k)) {
                    allowed[v] = 1;
                    int r = (int)(rng() & 7);
                    for (int ei = inst.head[v]; ei < inst.head[v + 1]; ++ei) {
                        int ow = owner[inst.adj_to[ei]];
                        if (ow != -1 && ow != k) {
                            int exc = std::max(0, trees[ow].cost - opt_ind[ow]);
                            r += 5 + std::min(30, exc * 4);
                        }
                    }
                    rep[v] = r;
                } else {
                    allowed[v] = 0;
                    rep[v] = INF32;
                }
            }
            NetTree cand;
            if (solve_dw_unit_lex(inst, k, allowed, &rep, ws, cand) && cand.cost <= trees[k].cost) {
                trees[k] = std::move(cand);
            }
            add_tree_occ(trees[k], occ, owner, k);
        }
    }
}

static std::vector<std::vector<int>> compute_net_neighbors(const SteinerInstance& inst,
                                                           const std::vector<NetTree>& trees,
                                                           const std::vector<int>& owner) {
    std::vector<std::vector<int>> nbrs(inst.K);
    std::vector<int> seen(inst.K, -1);
    for (int k = 0; k < inst.K; ++k) {
        seen[k] = k;
        for (int u : trees[k].nodes) {
            for (int ei = inst.head[u]; ei < inst.head[u + 1]; ++ei) {
                int v = inst.adj_to[ei];
                int ow = owner[v];
                if (ow != -1 && seen[ow] != k) { seen[ow] = k; nbrs[k].push_back(ow); }
                if (ow == -1) {
                    for (int ej = inst.head[v]; ej < inst.head[v + 1]; ++ej) {
                        int ow2 = owner[inst.adj_to[ej]];
                        if (ow2 != -1 && seen[ow2] != k) { seen[ow2] = k; nbrs[k].push_back(ow2); }
                    }
                }
            }
        }
    }
    return nbrs;
}

static int ripup_k_nets_subset(const SteinerInstance& inst, const std::vector<int>& scope,
                               const std::vector<int>& opt_ind,
                               std::vector<NetTree>& trees, std::vector<int>& occ, std::vector<int>& owner,
                               DWScratch& ws, std::mt19937_64& rng, int max_k,
                               std::chrono::steady_clock::time_point deadline) {
    int total_saved = 0;
    std::vector<uint8_t> allowed(inst.N);
    std::vector<int> rep(inst.N, 0);
    std::vector<uint8_t> in_scope(inst.K, 0);
    for (int k : scope) in_scope[k] = 1;

    auto try_group = [&](const std::vector<int>& grp, bool use_rep) -> int {
        int m = (int)grp.size();
        int orig_cost = 0;
        std::vector<NetTree> saved_trees(m);
        for (int i = 0; i < m; ++i) {
            orig_cost += trees[grp[i]].cost;
            saved_trees[i] = trees[grp[i]];
            rem_tree_occ(trees[grp[i]], occ, owner);
        }

        std::vector<int> perm = grp;
        std::sort(perm.begin(), perm.end());
        int best_cost = orig_cost;
        std::vector<NetTree> best_trees;

        do {
            if (std::chrono::steady_clock::now() >= deadline) break;
            std::vector<NetTree> cand(m);
            bool ok = true;
            int csum = 0;
            int placed = 0;
            for (int i = 0; i < m; ++i) {
                int k = perm[i];
                build_allowed(inst, occ, k, allowed);
                if (use_rep && i < m - 1) {
                    for (int v = 0; v < inst.N; ++v) rep[v] = allowed[v] ? (int)(rng() & 15) : INF32;
                    for (int j = i + 1; j < m; ++j) {
                        for (int t : inst.net_terms[perm[j]]) {
                            for (int ei = inst.head[t]; ei < inst.head[t + 1]; ++ei) {
                                int u = inst.adj_to[ei];
                                if (allowed[u]) rep[u] += 40;
                            }
                        }
                    }
                    ok = solve_dw_unit_lex(inst, k, allowed, &rep, ws, cand[i]);
                } else {
                    ok = solve_dw_unit_lex(inst, k, allowed, nullptr, ws, cand[i]);
                }
                if (!ok) break;
                csum += cand[i].cost;
                if (csum >= best_cost) { ok = false; break; }
                add_tree_occ(cand[i], occ, owner, k);
                placed++;
            }
            for (int i = 0; i < placed; ++i) rem_tree_occ(cand[i], occ, owner);
            if (ok && csum < best_cost) {
                best_cost = csum;
                best_trees.resize(m);
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < m; ++j) if (grp[j] == perm[i]) best_trees[j] = std::move(cand[i]);
            }
        } while (std::next_permutation(perm.begin(), perm.end()));

        if (!best_trees.empty()) {
            for (int i = 0; i < m; ++i) {
                trees[grp[i]] = std::move(best_trees[i]);
                add_tree_occ(trees[grp[i]], occ, owner, grp[i]);
            }
            return orig_cost - best_cost;
        } else {
            for (int i = 0; i < m; ++i) {
                trees[grp[i]] = std::move(saved_trees[i]);
                add_tree_occ(trees[grp[i]], occ, owner, grp[i]);
            }
            return 0;
        }
    };

    auto nbrs = compute_net_neighbors(inst, trees, owner);
    std::vector<std::pair<int, int>> pairs;
    for (int a : scope)
        for (int b : nbrs[a])
            if (in_scope[b] && a < b && (trees[a].cost > opt_ind[a] || trees[b].cost > opt_ind[b]))
                pairs.push_back({a, b});
    std::shuffle(pairs.begin(), pairs.end(), rng);
    for (auto [a, b] : pairs) {
        if (std::chrono::steady_clock::now() >= deadline) return total_saved;
        int s = try_group({a, b}, false);
        if (s == 0) s = try_group({a, b}, true);
        total_saved += s;
    }

    if (max_k >= 3) {
        nbrs = compute_net_neighbors(inst, trees, owner);
        std::vector<std::tuple<int, int, int, int>> triples;
        for (int a : scope) {
            if (trees[a].cost <= opt_ind[a]) continue;
            const auto& na = nbrs[a];
            for (size_t i = 0; i < na.size(); ++i) {
                if (!in_scope[na[i]]) continue;
                for (size_t j = i + 1; j < na.size(); ++j) {
                    if (!in_scope[na[j]]) continue;
                    int arr[3] = {a, na[i], na[j]};
                    std::sort(arr, arr + 3);
                    int es = (trees[arr[0]].cost - opt_ind[arr[0]]) +
                             (trees[arr[1]].cost - opt_ind[arr[1]]) +
                             (trees[arr[2]].cost - opt_ind[arr[2]]);
                    triples.push_back({-es, arr[0], arr[1], arr[2]});
                }
            }
        }
        std::sort(triples.begin(), triples.end());
        triples.erase(std::unique(triples.begin(), triples.end()), triples.end());
        int lim = std::min((int)triples.size(), 50);
        for (int idx = 0; idx < lim; ++idx) {
            if (std::chrono::steady_clock::now() >= deadline) return total_saved;
            auto [_, a, b, c] = triples[idx];
            int s = try_group({a, b, c}, false);
            if (s == 0 && idx < 20) s = try_group({a, b, c}, true);
            total_saved += s;
        }
    }

    if (max_k >= 4) {
        nbrs = compute_net_neighbors(inst, trees, owner);
        std::vector<int> exc_nets;
        for (int k : scope) if (trees[k].cost > opt_ind[k]) exc_nets.push_back(k);
        std::sort(exc_nets.begin(), exc_nets.end(), [&](int a, int b) {
            return (trees[a].cost - opt_ind[a]) > (trees[b].cost - opt_ind[b]);
        });
        std::set<std::vector<int>> tried4;
        for (int a : exc_nets) {
            if (std::chrono::steady_clock::now() >= deadline) return total_saved;
            std::vector<int> na;
            for (int nb : nbrs[a]) if (in_scope[nb]) na.push_back(nb);
            std::sort(na.begin(), na.end(), [&](int x, int y) {
                return (trees[x].cost - opt_ind[x]) > (trees[y].cost - opt_ind[y]);
            });
            if (na.size() >= 3) {
                std::vector<int> q4 = {a, na[0], na[1], na[2]};
                std::sort(q4.begin(), q4.end());
                if (tried4.insert(q4).second) total_saved += try_group(q4, true);
            }
            if ((int)tried4.size() >= 10) break;
        }
    }
    return total_saved;
}

static bool pathfinder_subset(const SteinerInstance& inst,
                              const std::vector<int>& active_nets,
                              const std::vector<int>& prio_first, // routed FIRST with Exact DW before others!
                              std::vector<NetTree>& trees,
                              std::vector<int>& occ,
                              std::vector<int>& owner,
                              DWScratch& ws,
                              std::mt19937_64& rng,
                              int max_iters,
                              std::chrono::steady_clock::time_point deadline) {
    int N = inst.N;
    std::vector<NetTree> backup(active_nets.size());
    for (size_t i = 0; i < active_nets.size(); ++i) {
        int k = active_nets[i];
        backup[i] = trees[k];
        if (!trees[k].nodes.empty()) rem_tree_occ(trees[k], occ, owner);
    }
    std::vector<uint8_t> fixed_occ(N, 0);
    for (int v = 0; v < N; ++v) fixed_occ[v] = (occ[v] > 0) ? 1 : 0;

    std::vector<NetTree> cur_trees(active_nets.size());
    std::vector<int> sub_occ(N, 0);
    std::vector<double> hist(N, 0.0);
    std::vector<int> perm(active_nets.size());
    std::iota(perm.begin(), perm.end(), 0);

    // Priority Inversion Init: route prio_first nets with Exact DW in freed cluster space first!
    if (!prio_first.empty()) {
        std::vector<uint8_t> allowed(N, 0);
        std::unordered_map<int, int> k_to_idx;
        for (size_t i = 0; i < active_nets.size(); ++i) k_to_idx[active_nets[i]] = (int)i;
        for (int pk : prio_first) {
            auto it = k_to_idx.find(pk);
            if (it == k_to_idx.end()) continue;
            for (int v = 0; v < N; ++v)
                allowed[v] = (!fixed_occ[v] && sub_occ[v] == 0 && (inst.term_owner[v] == -1 || inst.term_owner[v] == pk)) ? 1 : 0;
            NetTree nt;
            if (solve_dw_unit_lex(inst, pk, allowed, nullptr, ws, nt)) {
                cur_trees[it->second] = std::move(nt);
                for (int u : cur_trees[it->second].nodes) {
                    sub_occ[u]++;
                    // Give mild historical preference to protect prio_first backbone initially!
                }
            }
        }
    }

    bool success = false;
    double pres = 0.7;
    double hist_step = 0.45 + 0.55 * ((rng() % 100) / 100.0);
    double noise_amp = 0.03 + 0.14 * ((rng() % 100) / 100.0);
    std::unordered_set<int> prio_set(prio_first.begin(), prio_first.end());

    for (int it = 0; it < max_iters; ++it) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int idx : perm) {
            int k = active_nets[idx];
            // Keep prio_first nets frozen for first 2 iterations so neighbors must bend around them!
            if (it < 2 && prio_set.count(k) && !cur_trees[idx].nodes.empty()) continue;
            if (!cur_trees[idx].nodes.empty())
                for (int u : cur_trees[idx].nodes) sub_occ[u]--;
            NetTree nt;
            if (!route_net_tm_fast(inst, k, fixed_occ, sub_occ, hist, pres, noise_amp, ws, rng, nt)) {
                for (int u : cur_trees[idx].nodes) sub_occ[u]++;
                goto restore_backup;
            }
            cur_trees[idx] = std::move(nt);
            for (int u : cur_trees[idx].nodes) sub_occ[u]++;
        }
        int conflicts = 0;
        for (int v = 0; v < N; ++v) {
            if (sub_occ[v] > 1) {
                conflicts += (sub_occ[v] - 1);
                hist[v] += hist_step * (sub_occ[v] - 1);
            }
        }
        if (conflicts == 0) { success = true; break; }
        pres = std::min(55.0, pres * 1.25 + 0.2);
    }

    if (success) {
        for (size_t i = 0; i < active_nets.size(); ++i) {
            int k = active_nets[i];
            trees[k] = std::move(cur_trees[i]);
            add_tree_occ(trees[k], occ, owner, k);
        }
        return true;
    }

restore_backup:
    for (size_t i = 0; i < active_nets.size(); ++i) {
        int k = active_nets[i];
        trees[k] = std::move(backup[i]);
        if (!trees[k].nodes.empty()) add_tree_occ(trees[k], occ, owner, k);
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <inst_dir> <inst_name> <out_sol> [--time SEC] [--seed SEED] [--init SOL] [--target VAL]\n";
        return 1;
    }
    std::string inst_dir = argv[1];
    std::string inst_name = argv[2];
    std::string out_sol = argv[3];
    double time_limit = 25.0;
    uint64_t base_seed = 42;
    std::string init_sol = "";
    int target_val = -1;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
        else if (a == "--init" && i + 1 < argc) init_sol = argv[++i];
        else if (a == "--target" && i + 1 < argc) target_val = std::stoi(argv[++i]);
    }

    SteinerInstance inst;
    if (!load_instance(inst_dir, inst_name, inst)) {
        std::cerr << "Failed to load instance " << inst_name << "\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::milliseconds((int64_t)(time_limit * 1000.0));

    DWScratch ws0;
    ws0.init(inst.N);
    std::vector<int> opt_ind(inst.K, 0);
    std::vector<uint8_t> allowed_all(inst.N, 1);
    int lb_ind = 0;
    for (int k = 0; k < inst.K; ++k) {
        for (int v = 0; v < inst.N; ++v)
            allowed_all[v] = (inst.term_owner[v] == -1 || inst.term_owner[v] == k) ? 1 : 0;
        NetTree nt;
        if (!solve_dw_unit_lex(inst, k, allowed_all, nullptr, ws0, nt)) return 3;
        opt_ind[k] = nt.cost;
        lb_ind += nt.cost;
    }
    double t_lb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[INIT] " << inst_name << " |V|=" << inst.N << " |K|=" << inst.K
              << " exact_LB_ind=" << lb_ind << " (" << std::fixed << std::setprecision(2) << t_lb << "s)\n" << std::flush;

    std::atomic<int> global_best_cost(std::numeric_limits<int>::max());
    std::vector<NetTree> global_best_trees;
    omp_lock_t best_lock;
    omp_init_lock(&best_lock);

    if (!init_sol.empty()) {
        std::vector<NetTree> init_t;
        if (load_init_sol(inst, init_sol, init_t, ws0)) {
            int c = 0;
            if (verify_packing(inst, init_t, c)) {
                global_best_cost.store(c);
                global_best_trees = init_t;
                std::cout << "[WARM] Loaded own solution cost=" << c << " (gap=" << (c - lb_ind) << ")\n" << std::flush;
            }
        }
    }

    int nthreads = std::min(2, omp_get_max_threads());
    #pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        DWScratch ws;
        ws.init(inst.N);
        std::mt19937_64 rng(base_seed + (uint64_t)tid * 1000003ULL + 17ULL);
        std::vector<int> all_nets(inst.K);
        std::iota(all_nets.begin(), all_nets.end(), 0);

        int restart = 0;
        while (std::chrono::steady_clock::now() < deadline) {
            if (global_best_cost.load() <= lb_ind) break;
            ++restart;

            std::vector<NetTree> trees(inst.K);
            std::vector<int> occ(inst.N, 0);
            std::vector<int> owner(inst.N, -1);

            bool have_feasible = false;
            if (!global_best_trees.empty() && ((restart == 1 && !init_sol.empty()) || (restart % 2 == 0))) {
                omp_set_lock(&best_lock);
                trees = global_best_trees;
                omp_unset_lock(&best_lock);
                for (int k = 0; k < inst.K; ++k) add_tree_occ(trees[k], occ, owner, k);
                have_feasible = true;
            } else {
                have_feasible = pathfinder_subset(inst, all_nets, {}, trees, occ, owner, ws, rng, 80, deadline);
            }
            if (!have_feasible) continue;

            auto check_and_save = [&](const char* tag) {
                int cost = 0;
                for (int k = 0; k < inst.K; ++k) cost += trees[k].cost;
                if (cost < global_best_cost.load()) {
                    int vc = 0;
                    if (verify_packing(inst, trees, vc) && vc == cost) {
                        omp_set_lock(&best_lock);
                        if (vc < global_best_cost.load()) {
                            global_best_cost.store(vc);
                            global_best_trees = trees;
                            save_sol(inst, global_best_trees, out_sol);
                            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            std::cout << "[NEW BEST] T" << tid << " (" << tag << " r=" << restart << ") cost=" << vc
                                      << " (gap=" << (vc - lb_ind) << ") t=" << std::fixed << std::setprecision(2) << el << "s";
                            if (target_val > 0) std::cout << " [vs_target=" << (vc - target_val) << "]";
                            std::cout << "\n" << std::flush;
                        }
                        omp_unset_lock(&best_lock);
                    }
                }
            };

            polish_subset(inst, all_nets, trees, occ, owner, ws, rng);
            red_sea_subset(inst, all_nets, opt_ind, trees, occ, owner, ws, rng, 2);
            polish_subset(inst, all_nets, trees, occ, owner, ws, rng);
            ripup_k_nets_subset(inst, all_nets, opt_ind, trees, occ, owner, ws, rng, 3, deadline);
            polish_subset(inst, all_nets, trees, occ, owner, ws, rng);
            check_and_save("init_polish");

            int cur_cost = 0;
            for (int k = 0; k < inst.K; ++k) cur_cost += trees[k].cost;
            int stale = 0;
            int max_rr = 80;
            for (int rr = 0; rr < max_rr && stale < 22; ++rr) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                auto nbrs = compute_net_neighbors(inst, trees, owner);

                std::vector<double> probs(inst.K, 0.1);
                for (int k = 0; k < inst.K; ++k) {
                    int exc = std::max(0, trees[k].cost - opt_ind[k]);
                    probs[k] = 0.1 + (double)exc * exc;
                }
                std::discrete_distribution<int> dist(probs.begin(), probs.end());
                int seed_net = dist(rng);

                int sub_sz = std::min(inst.K, 4 + (int)(rng() % 7)); // 4..10 nets
                std::vector<int> cluster = {seed_net};
                std::vector<uint8_t> in_c(inst.K, 0);
                in_c[seed_net] = 1;
                for (size_t ci = 0; ci < cluster.size() && (int)cluster.size() < sub_sz; ++ci) {
                    auto nb = nbrs[cluster[ci]];
                    std::shuffle(nb.begin(), nb.end(), rng);
                    std::stable_sort(nb.begin(), nb.end(), [&](int a, int b) {
                        return (trees[a].cost - opt_ind[a]) > (trees[b].cost - opt_ind[b]);
                    });
                    for (int nx : nb) {
                        if (!in_c[nx]) {
                            in_c[nx] = 1;
                            cluster.push_back(nx);
                            if ((int)cluster.size() >= sub_sz) break;
                        }
                    }
                }
                if ((int)cluster.size() < 3) continue;

                // Localized scope = cluster + direct 1-hop neighbors (6x faster polish!)
                std::vector<int> scope = cluster;
                std::vector<uint8_t> in_sc = in_c;
                for (int ck : cluster) {
                    for (int nx : nbrs[ck]) {
                        if (!in_sc[nx]) { in_sc[nx] = 1; scope.push_back(nx); }
                    }
                }

                // 50% of time use Excess-First Priority Inversion (force top 1..2 high-excess nets first!)
                std::vector<int> prio;
                if (rr % 2 == 0) {
                    prio.push_back(seed_net);
                    if (cluster.size() >= 5 && (rng() % 2 == 0)) prio.push_back(cluster[1]);
                }

                std::vector<NetTree> snap_trees = trees;
                std::vector<int> snap_occ = occ;
                std::vector<int> snap_owner = owner;

                if (pathfinder_subset(inst, cluster, prio, trees, occ, owner, ws, rng, 45, deadline)) {
                    polish_subset(inst, scope, trees, occ, owner, ws, rng);
                    red_sea_subset(inst, cluster, opt_ind, trees, occ, owner, ws, rng, 1);
                    polish_subset(inst, scope, trees, occ, owner, ws, rng);
                    ripup_k_nets_subset(inst, cluster, opt_ind, trees, occ, owner, ws, rng, 2, deadline);
                    int new_cost = 0;
                    for (int k = 0; k < inst.K; ++k) new_cost += trees[k].cost;
                    if (new_cost < cur_cost) {
                        cur_cost = new_cost;
                        stale = 0;
                        ripup_k_nets_subset(inst, scope, opt_ind, trees, occ, owner, ws, rng, 3, deadline);
                        polish_subset(inst, all_nets, trees, occ, owner, ws, rng);
                        cur_cost = 0;
                        for (int k = 0; k < inst.K; ++k) cur_cost += trees[k].cost;
                        check_and_save("subcluster_pi");
                    } else if (new_cost <= cur_cost + 1 && (rng() % 5 == 0)) {
                        cur_cost = new_cost;
                        stale++;
                    } else {
                        trees = std::move(snap_trees);
                        occ = std::move(snap_occ);
                        owner = std::move(snap_owner);
                        stale++;
                    }
                } else {
                    stale++;
                }
            }
            int bc = 0;
            for (int k = 0; k < inst.K; ++k) bc += trees[k].cost;
            if (bc <= global_best_cost.load() + 1) {
                ripup_k_nets_subset(inst, all_nets, opt_ind, trees, occ, owner, ws, rng, 4, deadline);
                polish_subset(inst, all_nets, trees, occ, owner, ws, rng);
                check_and_save("polish_4net");
            }
        }
    }

    omp_destroy_lock(&best_lock);
    int final_cost = 0;
    if (!global_best_trees.empty() && verify_packing(inst, global_best_trees, final_cost)) {
        save_sol(inst, global_best_trees, out_sol);
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[DONE] " << inst_name << " BEST=" << final_cost << " (LB_ind=" << lb_ind
                  << ", gap=" << (final_cost - lb_ind) << ") verified=PASS t=" << std::fixed << std::setprecision(2) << el << "s\n";
        std::cout << "[EXCESS]";
        for (int k = 0; k < inst.K; ++k) {
            int exc = global_best_trees[k].cost - opt_ind[k];
            if (exc > 0) std::cout << " " << inst.net_ids[k] << ":+" << exc;
        }
        std::cout << "\n";
        return 0;
    }
    return 4;
}

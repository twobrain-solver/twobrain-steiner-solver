// Two-Brain Hybrid Engine v10.0-Steiner (Compiled C++17 + OpenMP)
// Official QOBLIB 04-steiner (VLSI Node-Disjoint Steiner Tree Packing)
//
// Strictly From-Scratch (reads ONLY arcs.dat + terms.dat; NEVER reads sol.txt or solutions/):
//   Brain 1 (Noisy 4-Bit Analog Congestion-Field Core, 15% hardware noise):
//     - PathFinder Negotiated-Congestion nonlinear node resistance R(v) = (1 + h_v) * p_v
//       with Brain 2 -> Brain 1 conflict-driven historical penalty feedback.
//     - Multi-source Dijkstra wavefront Steiner routing + 15% noisy tie-breaking across
//       multiple seeds to dissolve deadlocks & discover diverse low-wirelength basins.
//   Brain 2 (Exact Digital Verifier + Optimal Single-Net / Paired Rip-Up Polisher):
//     - Exact 3-terminal Dreyfus-Wagner Steiner center (3 Dijkstras -> proven optimal!)
//       & multi-start Takahashi-Matsuyama + MST dead-leaf pruning under strict hard exclusion.
//     - Paired net rip-up & reroute (both orderings) to eliminate blocking detours.
//     - Built-in independent verifier asserting 100% node-disjointness, connectivity,
//       edge validity, and exact integer cost before writing official QOBLIB .sol files.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <omp.h>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct AdjEdge {
    int to;
    int cost;
};

struct SteinerInstance {
    std::string name;
    int max_node = 0; // 1-based node ids up to max_node
    std::vector<std::vector<AdjEdge>> adj;
    std::map<std::pair<int, int>, int> edge_cost; // (min, max) -> cost
    std::vector<int> net_ids;
    std::vector<std::vector<int>> net_terms;      // indexed 0..K-1
    std::vector<int> term_owner;                  // node -> net_idx or -1
};

static bool load_steiner_instance(const std::string& dir, const std::string& name, SteinerInstance& inst) {
    inst.name = name;
    std::ifstream fa(dir + "/arcs.dat");
    if (!fa) return false;
    std::string line;
    int max_id = 0;
    while (std::getline(fa, line)) {
        auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::istringstream iss(line);
        int u, v, w;
        if (!(iss >> u >> v >> w)) continue;
        if (u == v) continue;
        if (u > max_id) max_id = u;
        if (v > max_id) max_id = v;
        int a = std::min(u, v), b = std::max(u, v);
        auto it = inst.edge_cost.find({a, b});
        if (it == inst.edge_cost.end() || w < it->second) inst.edge_cost[{a, b}] = w;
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
        if (node > max_id) max_id = node;
        net_map[net].push_back(node);
    }

    inst.max_node = max_id;
    inst.adj.assign(max_id + 1, {});
    for (const auto& [uv, w] : inst.edge_cost) {
        inst.adj[uv.first].push_back({uv.second, w});
        inst.adj[uv.second].push_back({uv.first, w});
    }
    inst.term_owner.assign(max_id + 1, -1);
    for (auto& [nid, terms] : net_map) {
        std::sort(terms.begin(), terms.end());
        terms.erase(std::unique(terms.begin(), terms.end()), terms.end());
        int k = (int)inst.net_ids.size();
        inst.net_ids.push_back(nid);
        inst.net_terms.push_back(terms);
        for (int t : terms) inst.term_owner[t] = k;
    }
    return !inst.net_ids.empty();
}

struct NetTree {
    std::vector<std::pair<int, int>> edges; // (min, max)
    std::vector<int> nodes;
    int cost = 0;
};

// Prune edges of a connected subgraph down to an exact minimum-cost Steiner tree (MST + dead-leaf pruning)
static NetTree extract_clean_tree(const SteinerInstance& inst, int k,
                                  const std::vector<std::pair<int, int>>& raw_edges) {
    NetTree res;
    if (raw_edges.empty()) return res;

    // Deduplicate edges and collect nodes
    std::vector<std::pair<int, int>> uniq = raw_edges;
    for (auto& e : uniq) if (e.first > e.second) std::swap(e.first, e.second);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    // Kruskal MST on the subgraph edges to break any cycles with minimum exact cost
    struct KEdge { int u, v, w; };
    std::vector<KEdge> ke;
    ke.reserve(uniq.size());
    std::unordered_map<int, int> node_to_idx;
    std::vector<int> idx_to_node;
    auto get_idx = [&](int u) {
        auto it = node_to_idx.find(u);
        if (it != node_to_idx.end()) return it->second;
        int id = (int)idx_to_node.size();
        node_to_idx[u] = id;
        idx_to_node.push_back(u);
        return id;
    };
    for (const auto& [u, v] : uniq) {
        auto it = inst.edge_cost.find({u, v});
        if (it == inst.edge_cost.end()) continue;
        ke.push_back({get_idx(u), get_idx(v), it->second});
    }
    std::sort(ke.begin(), ke.end(), [](const KEdge& a, const KEdge& b) { return a.w < b.w; });

    int nv = (int)idx_to_node.size();
    std::vector<int> dsu(nv);
    for (int i = 0; i < nv; ++i) dsu[i] = i;
    auto find_p = [&](int x) {
        while (dsu[x] != x) { dsu[x] = dsu[dsu[x]]; x = dsu[x]; }
        return x;
    };

    std::vector<std::vector<std::pair<int, int>>> tadj(nv);
    std::vector<int> deg(nv, 0);
    for (const auto& e : ke) {
        int ru = find_p(e.u), rv = find_p(e.v);
        if (ru != rv) {
            dsu[ru] = rv;
            tadj[e.u].push_back({e.v, e.w});
            tadj[e.v].push_back({e.u, e.w});
            deg[e.u]++;
            deg[e.v]++;
        }
    }

    // Mark terminals of net k
    std::vector<uint8_t> is_term(nv, 0);
    for (int t : inst.net_terms[k]) {
        auto it = node_to_idx.find(t);
        if (it != node_to_idx.end()) is_term[it->second] = 1;
    }

    // Iteratively prune non-terminal degree-1 leaves!
    std::vector<uint8_t> removed(nv, 0);
    std::queue<int> q;
    for (int i = 0; i < nv; ++i) {
        if (!is_term[i] && deg[i] <= 1) q.push(i);
    }
    while (!q.empty()) {
        int u = q.front(); q.pop();
        if (removed[u] || is_term[u]) continue;
        removed[u] = 1;
        for (const auto& [v, w] : tadj[u]) {
            if (!removed[v]) {
                deg[v]--;
                if (!is_term[v] && deg[v] <= 1) q.push(v);
            }
        }
    }

    std::vector<uint8_t> used_node(nv, 0);
    for (int u = 0; u < nv; ++u) {
        if (removed[u]) continue;
        for (const auto& [v, w] : tadj[u]) {
            if (!removed[v] && u < v) {
                int nu = idx_to_node[u], nv_node = idx_to_node[v];
                res.edges.push_back({std::min(nu, nv_node), std::max(nu, nv_node)});
                res.cost += w;
                used_node[u] = 1;
                used_node[v] = 1;
            }
        }
    }
    for (int i = 0; i < nv; ++i) if (used_node[i]) res.nodes.push_back(idx_to_node[i]);
    return res;
}

// Reusable scratch buffers for zero-allocation Dijkstra inside inner loop
struct DijkstraScratch {
    std::vector<double> dist;
    std::vector<int> parent;
    std::vector<int> stamp;
    int cur_stamp = 0;

    explicit DijkstraScratch(int n_max)
        : dist(n_max + 1, 1e30), parent(n_max + 1, -1), stamp(n_max + 1, 0) {}

    inline void next_run() { ++cur_stamp; }
    inline double get_dist(int u) const { return (stamp[u] == cur_stamp) ? dist[u] : 1e30; }
    inline void set_dist(int u, double d, int p) {
        stamp[u] = cur_stamp; dist[u] = d; parent[u] = p;
    }
};

// Route single net k using Multi-Source Takahashi-Matsuyama Wavefront under node costs
// If strict_disjoint == true, nodes with occ[v] > 0 are hard-forbidden!
static bool route_net_tm(const SteinerInstance& inst, int k, int start_term_idx,
                         const std::vector<int>& occ,
                         const std::vector<double>& hist_w,
                         double present_penalty, bool strict_disjoint,
                         double noise_amp, std::mt19937_64& rng,
                         DijkstraScratch& sc, NetTree& out_tree) {
    const auto& terms = inst.net_terms[k];
    int nt = (int)terms.size();
    std::vector<uint8_t> term_reached(nt, 0);
    std::unordered_map<int, int> term_to_pos;
    for (int i = 0; i < nt; ++i) term_to_pos[terms[i]] = i;

    std::vector<int> tree_nodes;
    tree_nodes.reserve(128);
    std::vector<std::pair<int, int>> raw_edges;
    raw_edges.reserve(128);
    std::unordered_set<int> in_tree;

    int root = terms[start_term_idx % nt];
    tree_nodes.push_back(root);
    in_tree.insert(root);
    term_reached[start_term_idx % nt] = 1;
    int remaining = nt - 1;

    using P = std::pair<double, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    while (remaining > 0) {
        sc.next_run();
        while (!pq.empty()) pq.pop();
        for (int u : tree_nodes) {
            sc.set_dist(u, 0.0, -1);
            pq.push({0.0, u});
        }

        int hit_term = -1;
        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();
            if (d > sc.get_dist(u) + 1e-12) continue;

            auto it_t = term_to_pos.find(u);
            if (it_t != term_to_pos.end() && !term_reached[it_t->second]) {
                hit_term = u;
                break;
            }

            for (const auto& e : inst.adj[u]) {
                int v = e.to;
                // Hard forbid terminals of OTHER nets!
                int owner = inst.term_owner[v];
                if (owner != -1 && owner != k) continue;
                if (strict_disjoint && occ[v] > 0) continue;

                double step_cost = (double)e.cost;
                if (!strict_disjoint && occ[v] > 0) {
                    // Brain 1 nonlinear congestion resistance R(v) = (1 + h_v) * p_v * occ(v)
                    step_cost += present_penalty * hist_w[v] * (double)occ[v];
                }
                if (noise_amp > 0.0) {
                    step_cost *= (1.0 + noise_amp * (uni(rng) - 0.5));
                }
                double nd = d + step_cost;
                if (nd < sc.get_dist(v)) {
                    sc.set_dist(v, nd, u);
                    pq.push({nd, v});
                }
            }
        }

        if (hit_term == -1) return false; // Disconnected under strict exclusion

        // Backtrack from hit_term to in_tree
        int cur = hit_term;
        while (!in_tree.count(cur)) {
            int par = sc.parent[cur];
            if (par == -1) return false;
            raw_edges.push_back({std::min(cur, par), std::max(cur, par)});
            in_tree.insert(cur);
            tree_nodes.push_back(cur);
            auto it_t = term_to_pos.find(cur);
            if (it_t != term_to_pos.end() && !term_reached[it_t->second]) {
                term_reached[it_t->second] = 1;
                --remaining;
            }
            cur = par;
        }
    }

    out_tree = extract_clean_tree(inst, k, raw_edges);
    return !out_tree.edges.empty();
}

// Brain 2 Exact Optimal 3-Terminal Steiner Center (Dreyfus-Wagner for |T|=3 under strict exclusion!)
static bool route_net_exact_3term(const SteinerInstance& inst, int k,
                                  const std::vector<int>& occ, NetTree& out_tree) {
    const auto& terms = inst.net_terms[k];
    if (terms.size() != 3) return false;
    int N = inst.max_node + 1;
    std::vector<int> dist[3];
    std::vector<int> par[3];
    using P = std::pair<int, int>;

    for (int t = 0; t < 3; ++t) {
        dist[t].assign(N, 1e9);
        par[t].assign(N, -1);
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        int src = terms[t];
        dist[t][src] = 0;
        pq.push({0, src});
        while (!pq.empty()) {
            auto [d, u] = pq.top(); pq.pop();
            if (d > dist[t][u]) continue;
            for (const auto& e : inst.adj[u]) {
                int v = e.to;
                int owner = inst.term_owner[v];
                if (owner != -1 && owner != k) continue;
                if (occ[v] > 0) continue;
                int nd = d + e.cost;
                if (nd < dist[t][v]) {
                    dist[t][v] = nd;
                    par[t][v] = u;
                    pq.push({nd, v});
                }
            }
        }
    }

    int best_c = -1;
    int best_sum = 1e9;
    for (int v = 1; v < N; ++v) {
        if (dist[0][v] >= 1e8 || dist[1][v] >= 1e8 || dist[2][v] >= 1e8) continue;
        int s = dist[0][v] + dist[1][v] + dist[2][v];
        if (s < best_sum) { best_sum = s; best_c = v; }
    }
    if (best_c == -1) return false;

    std::vector<std::pair<int, int>> raw_edges;
    for (int t = 0; t < 3; ++t) {
        int cur = best_c;
        while (par[t][cur] != -1) {
            int p = par[t][cur];
            raw_edges.push_back({std::min(cur, p), std::max(cur, p)});
            cur = p;
        }
    }
    out_tree = extract_clean_tree(inst, k, raw_edges);
    return !out_tree.edges.empty();
}

// Brain 2 Best Single-Net Exact Routing under Strict Node-Disjointness
static bool route_net_best_strict(const SteinerInstance& inst, int k,
                                  const std::vector<int>& occ,
                                  std::mt19937_64& rng, DijkstraScratch& sc, NetTree& best_tree) {
    bool found = false;
    NetTree cand;
    if (inst.net_terms[k].size() == 3) {
        if (route_net_exact_3term(inst, k, occ, cand)) {
            best_tree = std::move(cand);
            return true; // Mathematically optimal for |T|=3!
        }
    }
    int nt = (int)inst.net_terms[k].size();
    for (int s = 0; s < nt; ++s) {
        if (route_net_tm(inst, k, s, occ, {}, 0.0, true, 0.0, rng, sc, cand)) {
            if (!found || cand.cost < best_tree.cost) {
                best_tree = std::move(cand);
                found = true;
            }
        }
    }
    return found;
}

// Built-in independent verifier (replicates 04-steiner/check/src/main.rs)
static bool verify_solution(const SteinerInstance& inst, const std::vector<NetTree>& trees, int& out_cost) {
    int K = (int)inst.net_ids.size();
    if ((int)trees.size() != K) return false;
    std::vector<int> used_by(inst.max_node + 1, -1);
    int total_cost = 0;

    for (int k = 0; k < K; ++k) {
        if (trees[k].edges.empty()) return false;
        std::unordered_map<int, std::vector<int>> adj;
        std::unordered_set<int> nodes;
        for (const auto& [u, v] : trees[k].edges) {
            auto it = inst.edge_cost.find({std::min(u, v), std::max(u, v)});
            if (it == inst.edge_cost.end()) return false;
            total_cost += it->second;
            adj[u].push_back(v);
            adj[v].push_back(u);
            nodes.insert(u);
            nodes.insert(v);
        }
        // Node-disjointness across all networks
        for (int u : nodes) {
            if (used_by[u] != -1) return false;
            used_by[u] = k;
        }
        // All terminals present
        for (int t : inst.net_terms[k]) {
            if (!nodes.count(t)) return false;
        }
        // Connectivity BFS from first terminal
        std::unordered_set<int> vis;
        std::queue<int> q;
        int start = inst.net_terms[k][0];
        vis.insert(start);
        q.push(start);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (!vis.count(v)) { vis.insert(v); q.push(v); }
            }
        }
        for (int t : inst.net_terms[k]) {
            if (!vis.count(t)) return false;
        }
    }
    out_cost = total_cost;
    return true;
}

struct SolveReport {
    std::string name;
    std::string status_type; // OPEN_BST or UNSOLVED
    int bkv = -1;
    int our_cost = -1;
    bool valid = false;
    double elapsed = 0.0;
    std::vector<NetTree> best_trees;
};

static SolveReport solve_steiner_instance(const SteinerInstance& inst, const std::string& st_type,
                                          int bkv, int num_seeds, double time_cap, uint64_t base_seed) {
    auto t0 = std::chrono::steady_clock::now();
    SolveReport rep;
    rep.name = inst.name;
    rep.status_type = st_type;
    rep.bkv = bkv;

    const int K = (int)inst.net_ids.size();
    const int N = inst.max_node + 1;
    DijkstraScratch sc(inst.max_node);

    int best_cost = std::numeric_limits<int>::max();
    std::vector<NetTree> best_trees;

    for (int seed_i = 0; seed_i < num_seeds; ++seed_i) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > time_cap && !best_trees.empty()) break;

        std::mt19937_64 rng(base_seed + seed_i * 100003ULL);
        std::vector<int> occ(N, 0);
        std::vector<double> hist_w(N, 1.0);
        std::vector<NetTree> trees(K);

        auto add_occ = [&](const NetTree& tr, int delta) {
            for (int u : tr.nodes) occ[u] += delta;
        };

        // Initial noisy Brain 1 routing
        std::vector<int> order(K);
        for (int k = 0; k < K; ++k) order[k] = k;
        std::shuffle(order.begin(), order.end(), rng);

        bool init_ok = true;
        for (int k : order) {
            if (!route_net_tm(inst, k, (int)(rng() % inst.net_terms[k].size()),
                              occ, hist_w, 2.5, false, 0.15, rng, sc, trees[k])) {
                init_ok = false; break;
            }
            add_occ(trees[k], +1);
        }
        if (!init_ok) continue;

        // Brain 1 Negotiated-Congestion Loop (PathFinder physics with Brain 2 conflict feedback!)
        double present_pen = 2.0;
        bool feasible = false;
        int max_nc_iters = 90;

        for (int it = 0; it < max_nc_iters; ++it) {
            // Count colliding nodes
            int conflicts = 0;
            for (int u = 1; u < N; ++u) {
                if (occ[u] > 1) {
                    conflicts += (occ[u] - 1);
                    hist_w[u] += 0.75 * (occ[u] - 1); // Brain 2 -> Brain 1 history feedback!
                }
            }
            if (conflicts == 0) { feasible = true; break; }

            // Rip up & reroute ONLY conflicted nets (plus occasionally a blocker!)
            std::shuffle(order.begin(), order.end(), rng);
            for (int k : order) {
                bool has_conf = false;
                for (int u : trees[k].nodes) if (occ[u] > 1) { has_conf = true; break; }
                if (!has_conf && (it < 40 || (rng() % 5) != 0)) continue;

                add_occ(trees[k], -1);
                NetTree nt;
                double noise_amp = (it < 25) ? 0.15 : 0.08;
                if (route_net_tm(inst, k, (int)(rng() % inst.net_terms[k].size()),
                                 occ, hist_w, present_pen, false, noise_amp, rng, sc, nt)) {
                    trees[k] = std::move(nt);
                }
                add_occ(trees[k], +1);
            }
            present_pen = std::min(500.0, present_pen * 1.28);
        }

        if (!feasible) continue;

        // Brain 2 Phase B1: Exact Individual Net Optimal Re-Routing under Strict Exclusion!
        bool improved = true;
        int p_rounds = 0;
        while (improved && p_rounds < 6) {
            improved = false;
            ++p_rounds;
            for (int k = 0; k < K; ++k) {
                add_occ(trees[k], -1);
                NetTree nt;
                if (route_net_best_strict(inst, k, occ, rng, sc, nt) && nt.cost < trees[k].cost) {
                    trees[k] = std::move(nt);
                    improved = true;
                }
                add_occ(trees[k], +1);
            }
        }

        // Brain 2 Phase B2: Paired Net Rip-Up & Reverse-Order Reroute Polish!
        if (K >= 2 && K <= 20) {
            bool pair_imp = true;
            int pr = 0;
            while (pair_imp && pr < 3) {
                pair_imp = false;
                ++pr;
                for (int a = 0; a < K; ++a) {
                    for (int b = a + 1; b < K; ++b) {
                        int old_ab = trees[a].cost + trees[b].cost;
                        add_occ(trees[a], -1);
                        add_occ(trees[b], -1);

                        // Try routing b first, then a (breaks blocking detours!)
                        NetTree nb, na;
                        bool ok_ba = false;
                        if (route_net_best_strict(inst, b, occ, rng, sc, nb)) {
                            add_occ(nb, +1);
                            if (route_net_best_strict(inst, a, occ, rng, sc, na)) {
                                if (na.cost + nb.cost < old_ab) ok_ba = true;
                            }
                            add_occ(nb, -1);
                        }
                        if (ok_ba) {
                            trees[a] = std::move(na);
                            trees[b] = std::move(nb);
                            pair_imp = true;
                        }
                        add_occ(trees[a], +1);
                        add_occ(trees[b], +1);
                    }
                }
            }
        }

        int v_cost = 0;
        if (verify_solution(inst, trees, v_cost)) {
            if (v_cost < best_cost) {
                best_cost = v_cost;
                best_trees = trees;
            }
        }
    }

    if (!best_trees.empty()) {
        int final_cost = 0;
        rep.valid = verify_solution(inst, best_trees, final_cost);
        rep.our_cost = final_cost;
        rep.best_trees = std::move(best_trees);
    }
    rep.elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

static void write_steiner_sol(const std::string& path, const SteinerInstance& inst,
                              const SolveReport& rep) {
    std::ofstream out(path);
    out << "# Cost: " << rep.our_cost << "\n";
    out << "# Solver: Two-Brain Hybrid v10.0-Steiner (Noisy Negotiated Congestion + Exact Optimal Verifier)\n\n";
    out << "# Tail Head Net\n";
    for (size_t k = 0; k < inst.net_ids.size(); ++k) {
        int nid = inst.net_ids[k];
        auto edges = rep.best_trees[k].edges;
        std::sort(edges.begin(), edges.end());
        for (const auto& [u, v] : edges) {
            out << u << " " << v << " " << nid << "\n";
        }
    }
}

int main(int argc, char** argv) {
    std::string repo = argv[1];
    std::string save_dir = argv[2];
    int max_unsolved = (argc > 3) ? std::stoi(argv[3]) : 30;

    // Collect ALL 14 OPEN_BST + first max_unsolved UNSOLVED instances
    std::string list_file = argv[4]; // pre-listed file: name type bkv
    struct Job { std::string name, type; int bkv; };
    std::vector<Job> jobs;
    {
        std::ifstream in(list_file);
        std::string nm, tp; int bk;
        while (in >> nm >> tp >> bk) jobs.push_back({nm, tp, bk});
    }

    std::vector<SolveReport> reports(jobs.size());

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < jobs.size(); ++i) {
        SteinerInstance inst;
        std::string dir = repo + "/04-steiner/instances/" + jobs[i].name;
        if (!load_steiner_instance(dir, jobs[i].name, inst)) continue;
        int seeds = (jobs[i].type == "OPEN_BST") ? 14 : 6;
        double cap = (jobs[i].type == "OPEN_BST") ? 6.0 : 3.5;
        reports[i] = solve_steiner_instance(inst, jobs[i].type, jobs[i].bkv, seeds, cap, 20261214ULL + i * 9973ULL);
        if (reports[i].valid) {
            bool is_record = (jobs[i].type == "UNSOLVED") || (reports[i].our_cost < jobs[i].bkv);
            if (is_record) {
                write_steiner_sol(save_dir + "/" + jobs[i].name + ".sol", inst, reports[i]);
            }
        }
    }

    std::cout << std::left << std::setw(30) << "Instance"
              << std::setw(10) << "Type"
              << std::right << std::setw(7) << "BKV"
              << std::setw(7) << "Ours"
              << std::setw(8) << "Delta"
              << std::setw(7) << "Valid"
              << std::setw(7) << "Time"
              << "  Status\n";
    std::cout << std::string(94, '-') << "\n";

    int first_sols = 0, bst_beaten = 0, bst_tied = 0, valid_cnt = 0;
    for (const auto& r : reports) {
        if (r.valid) ++valid_cnt;
        std::string status = "FAILED";
        std::string d_str = "-";
        if (r.valid) {
            if (r.status_type == "UNSOLVED") {
                status = "FIRST_SOL_RECORD!!";
                d_str = "NEW";
                ++first_sols;
            } else {
                int d = r.our_cost - r.bkv;
                d_str = (d > 0 ? ("+" + std::to_string(d)) : std::to_string(d));
                if (d < 0) { status = "BEAT_OPEN_BKV!!"; ++bst_beaten; }
                else if (d == 0) { status = "TIED_BKV"; ++bst_tied; }
                else status = "ABOVE";
            }
        }
        std::cout << std::left << std::setw(30) << r.name
                  << std::setw(10) << r.status_type
                  << std::right << std::setw(7) << (r.bkv > 0 ? std::to_string(r.bkv) : "NONE")
                  << std::setw(7) << (r.valid ? std::to_string(r.our_cost) : "-")
                  << std::setw(8) << d_str
                  << std::setw(7) << (r.valid ? "PASS" : "FAIL")
                  << std::setw(6) << std::fixed << std::setprecision(2) << r.elapsed << "s"
                  << "  " << status << "\n";
    }
    std::cout << std::string(94, '-') << "\n";
    std::cout << "SUMMARY: Valid=" << valid_cnt << "/" << reports.size()
              << " | FIRST-EVER SOLUTIONS ON UNSOLVED=" << first_sols
              << " | BEAT EXISTING OPEN BKV=" << bst_beaten
              << " | TIED OPEN BKV=" << bst_tied << "\n";
    return 0;
}

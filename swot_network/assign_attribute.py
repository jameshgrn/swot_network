import networkx as nx
import numpy as np
from itertools import product
import pickle
import argparse
import duckdb
import os
from functools import lru_cache
from tqdm import tqdm

from SWORD_graph import load_sword_data, create_edges_gdf, create_network_nodes_gdf
from SWOT_slopes import open_SWOT_files, merge_SWOT_node_distance

def normalized_score(data, w=1, m=0.0, c=0.0, pl=0.0, minimize = []):

    assert len({len(v) for v in data.values()}) == 1, "All lists must have the same length"
    weights = {
        "swot_width": w,
        "meand_len": m,
        "hw": c,
        'reach_len':pl
        }
    if len(minimize) > 0:
        for minVal in minimize:
            data[minVal] = [1/v for v in data[minimize]]


    max_idx = data["swot_width"].index(max(data["swot_width"]))
    # 3. Normalize safely (avoid divide-by-zero)
    normalized = {}
    for k, v in data.items():
        ref_val = v[max_idx]
        if ref_val == 0:
            normalized[k] = [0 for _ in v]  # all zeros if denominator is zero
        else:
            normalized[k] = [x / ref_val for x in v]


    # 4. Apply weights directly and 5. sum to get scores per row
    scores = [
                sum(normalized[k][i] * weights[k] for k in data.keys())
                for i in range(len(next(iter(data.values()))))
                ]
    return scores

# add for downstream outlet the number of bifurcations
# check if it works correctly at multiple places
def compute_up_down_best(G, length_attr='reach_len', width_attr = 'swot_width', meand_attr = 'meand_len',
                         widthW =0.6,meandW = 0.0,hwW = 0.2,path_lenHwW = 0.2, path_lenOutW = 0, outW = 0.4):
    """
    Decisions in headwater/outlet selection:
    - First choice is number of headwaters
    - second decider is number of outlets (possible to combine them but is not currently done) --> only for outlet selection
    - third choice is length of path --> can be something like facc
    - tiebreaker ??
    Updates node attributes with (and create nodenetwork dataframe):
      - headwater_sets: node -> set(headwaters reaching node)
      - upstream_count: node -> len(headwater_sets[node])
      - best_hw: node -> chosen headwater upstream (by freq then pathlen then name)
      - pathlen_hw: node -> cumulative length along chosen headwater path
      - downstream_hw_sets: node -> set(headwaters reachable downstream (including joins))
      - down_count: node -> len(downstream_hw_sets[node])
      - best_out: node -> chosen outlet downstream (by additional headwaters then total then pathlen)
      - pathlen_out: node -> cumulative length to chosen outlet
    """
    assert nx.is_directed_acyclic_graph(G), "Graph must be a DAG"
    assert isinstance(G, nx.MultiDiGraph), f"Expected MultiDiGraph, got {type(G).__name__}"

    topo = list(nx.topological_sort(G)) 

    # ---- Upstream pass ----
    headwater_sets = {n: set() for n in G.nodes}
    upstream_count = {}
    best_hw = {}
    pathlen_hw = {}

    for n in tqdm(topo):
        preds = list(G.predecessors(n))
        if not preds:
            headwater_sets[n] = {n}
            upstream_count[n] = 1
            best_hw[n] = n
            pathlen_hw[n] = 0.0
        else:
            unionset = set()
            candidates = []
            values = {name: [] for name in [width_attr, meand_attr, length_attr, 'hw']}
            for p in preds:
                unionset |= headwater_sets[p]
                # length of edge p -> n (handle MultiDiGraph)
                u, v = p, n
                control_attr = []
                

                for attr in [width_attr, meand_attr, length_attr]:
                    if attr == 'reach_len':
                        val   = min(data.get(attr,1) for key, data in G[u][v].items())    
                    else:
                        val   = max(data.get(attr,1) for key, data in G[u][v].items())
                    
                    if (attr == 'swot_width') & (val == -9999):
                        val = max(data.get('width', 1) for key, data in G[u][v].items())
                    values[attr].append(val)
                    control_attr.append(val)

                
                length = pathlen_hw[p] + values['reach_len'][-1]
                values[length_attr][-1] += length
                values['hw'].append(upstream_count[p])
                candidates.append((length, best_hw[p]))

            headwater_sets[n] = unionset
            upstream_count[n] = len(unionset)
            
            scores = normalized_score(values, widthW, meandW, hwW, path_lenHwW)
            
            best = candidates[np.argmax(scores)]
            pathlen_hw[n] = best[0]
            best_hw[n]    = best[1]
            

    # ---- Downstream pass ----
    downstream_hw_sets = {n: set() for n in G.nodes}
    downstream_ot_sets = {n: set() for n in G.nodes}
    down_count_out = {}
    best_out_out = {}

    down_count = {}
    best_out = {}
    pathlen_out = {}

    for n in tqdm(reversed(topo)):
        succs = list(G.successors(n))
        if not succs:
            # outlet: downstream headwaters are the headwaters that reach this outlet node
            downstream_ot_sets[n] = {n}
            down_count_out[n]     = 1
            best_out_out[n]       = n
            
            downstream_hw_sets[n] = set(headwater_sets[n])
            down_count[n]         = len(downstream_hw_sets[n])
            best_out[n] = n
            pathlen_out[n] = 0.0
        else:
            unionset  = set()
            unionsetO = set()
            candidates = []
            values = {name: [] for name in [width_attr, meand_attr, length_attr, 'hw']}
            for s in succs:
                unionset  |= downstream_hw_sets[s]
                unionsetO |= downstream_ot_sets[s]

                u, v = n, s
                control_attr = []
                
                for attr in [width_attr, meand_attr, length_attr]:
                    if attr == 'reach_len':
                        val   = min(data.get(attr,1) for key, data in G[u][v].items())    
                    else:
                        val   = max(data.get(attr,1) for key, data in G[u][v].items())

                    if (attr == 'swot_width') & (val == -9999):
                        val = max(data.get('width', 1) for key, data in G[u][v].items())
                    values[attr].append(val)
                    control_attr.append(val)
                length = pathlen_out[s] + control_attr[2]
                values[length_attr][-1] += length
                values['hw'].append(len(headwater_sets[s])+down_count_out[s])
                # score = decider(control_attr[0], control_attr[1], upstream_count[p], length)
                candidates.append((length, best_out[s]))


                # how many new headwaters would this successor path contribute that are not already at n
                additional      = len(downstream_hw_sets[s] - headwater_sets[n])
                total_down_at_s = len(downstream_hw_sets[s])
                
                    
            # headwater sets in downstream direction
            downstream_hw_sets[n] = unionset
            down_count[n] = len(unionset)

            # outlet sets
            downstream_ot_sets[n] = unionsetO
            down_count_out[n] = len(unionsetO)

            # choose successor by (additional, total down count, pathlen) (final tie by outlet name)
            # best = max(candidates, key=lambda x: (x[0]))
            scores = normalized_score(values, widthW, meandW, outW, path_lenOutW)
            best   = candidates[np.argmax(scores)]
            best_out[n]           = best[1]  # best_out of the chosen successor
            pathlen_out[n]        = best[0]


    upDownDict = {
        'best_headwater'     : best_hw,
        'best_outlet'    : best_out,
        'path_freq'   : upstream_count,
        'outlet_count': down_count_out,
        'pathlen_hw'  : pathlen_hw,
        'pathlen_out' : pathlen_out
        # 'down_count': down_count
        }

    for attr_name, values in upDownDict.items():
        nx.set_node_attributes(G, values, attr_name)

def main_path(DG):
    groups = {}
    for u, v, k, data in DG.edges(keys = True, data=True):

        bhw, bow = DG.nodes[u].get('best_headwater'), DG.nodes[v]['best_outlet']
        DG[u][v][k]["best_headwater"] = bhw
        DG[u][v][k]["best_outlet"]    = bow

        DG[u][v][k]["pathlen_hw"]   = DG.nodes[u]['pathlen_hw']
        DG[u][v][k]["pathlen_out"]  = DG.nodes[u]['pathlen_out']
        DG[u][v][k]["path_freq"]    = DG.nodes[u]['path_freq']
        DG[u][v][k]["outlet_count"] = DG.nodes[v]['outlet_count']
        # DG[u][v][k]["down_count"] = DG.nodes[v]['down_count']

        key = (bhw, bow)
        if key not in groups:
            groups[key] = []
        groups[key].append((u, v, k))

    # Step 2: assign a unique main_path_id to each group
    for idx, ((bhw, bow), edges) in enumerate(groups.items(), start=1):

        H = G.edge_subgraph(edges)  # this is fast: uses a view
        lH = list(nx.weakly_connected_components(H))
        if len(lH) > 1:
        
        

        for u,v,k in edges:
            DG[u][v][k]["main_path_id"] = idx
    
    return groups

def all_simple_paths_with_keys(G, source, target, cutoff=None):
    """Return all simple node paths and their associated edge key lists."""
    seen = set()
    for path in nx.all_simple_paths(G, source=source, target=target, cutoff=cutoff):
        key_lists = [list(G[u][v].keys()) for u, v in zip(path[:-1], path[1:])]
        for combo in product(*key_lists):
            tup = (tuple(path), tuple(combo))
            if tup not in seen:        # avoid duplicates
                seen.add(tup)
                yield list(path), list(combo)
                
def assign_mainstem_with_threshold_all(
    G, width_dict, width_col='width',
    length_attr='reach_len', reach_id_attr='reach_id',
    edge_rules=None, score_threshold=0.05, width_weight=0.6, hw_weight=0.4
):
    """Core mainstem selector (unchanged recursive logic)."""
    if edge_rules is None:
        edge_rules = [('reach_len', 1.0, 'max')]


    topo = list(nx.topological_sort(G))

    def edge_score(u, v, k):
        data = G[u][v][k]
        rid = data.get(reach_id_attr)
        w = width_dict.get(rid, [data.get(width_col, 0)])
        ml = data.get('meand_len', 0) 
        return np.median(w), ml

    def aggregate_path_metrics(path):
        widths, meand, lens, hw = [],[],[],[]
        for i, (u, v) in enumerate(zip(path[0][:-1], path[0][1:])):
            k = path[1][i]
            data = G[u][v][k]
            rid = data.get('reach_id')
            if rid in width_dict:
                widths.extend(width_dict[rid])
            meand.append(data.get('meand_len',1))
            lens.append(data.get('reach_len',1))
            hw.append(data.get('path_freq',1))

                
        if len(widths) == 0:
            for i, (u, v) in enumerate(zip(path[0][:-1], path[0][1:])):
                k = path[1][i]
                data = G[u][v][k]
                w = data.get('width', 0)
                if w > 0:
                    widths.append(w)
        if len(widths) == 0:
            width = 0
        else:
            width = np.median(widths)

        return width, np.median(meand), np.sum(lens), np.max(hw)

    def find_first_common_descendant(G, nodes):
        desc = [set(nx.descendants(G, n)) | {n} for n in nodes]
        common = set.intersection(*desc)
        if not common:
            return None
        return min(common, key=lambda x: topo.index(x))

    def select_best_parallel_edge(u, v):
        edges = list(G[u][v].items())
        if len(edges) == 1:
            return edges[0][0]
        
        data = {'swot_width':[], 'meand_len':[]}
        data['swot_width'], data['meand_len'] = map(list, zip(*(edge_score(u, v, k) for k, _ in edges)))
        scores = normalized_score(data, w = 1)
        best_k = np.argmax(scores)

        return best_k

    def mark_path(path):
        # for u, v in zip(path[:-1], path[1:]):
            # best_k = select_best_parallel_edge(u, v)
        for i, (u, v) in enumerate(zip(path[0][:-1], path[0][1:])):
            # print(f"i: {i}")
            # print(f"u: {u}, v: {v}")
            # print(f"path: {path[1]}")
            # print(f"path: {path[1][i]}")
            k = path[1][i]
            G[u][v][k]['is_mainstem_edge'] = True
            G.nodes[v]['is_mainstem'] = True

    def best_path_to_confluence(G, s, t, return_score = False):
        branch_info = []
        if isinstance(s, str):
            paths = list(all_simple_paths_with_keys(G, source=s, target=t))
        else:
            paths = []
            for so in s:
                paths.extend(list(all_simple_paths_with_keys(G, source=so, target=t)))
        values = {name: [] for name in ['swot_width', 'meand_len', 'hw', 'reach_len']}
        for path in paths:
            # try:#width, np.median(meand), np.sum(lens), np.max(hw)
                w, m, l, h = aggregate_path_metrics(path)
                values['swot_width'].append(w)
                values['meand_len'].append(m)
                values['hw'].append(h)
                values['reach_len'].append(1/l)
                
                branch_info.append(path)
            # except nx.NetworkXNoPath:
            #     continue
        if not branch_info:
            return
        scores = normalized_score(values, w = width_weight,c = hw_weight)
        best_idx = np.argmax(scores)
        if return_score:
            return branch_info[best_idx], np.max(scores)
        else:
            return branch_info[best_idx]

    def process_node(current):
        G.nodes[current]['is_mainstem'] = True
        succs = list(G.successors(current))
        if not succs:
            return

        if len(succs) == 1:

            nxt = succs[0]
            best_k = select_best_parallel_edge(current, nxt) ## parallel edge selection!!!!!!

            G[current][nxt][best_k]['is_mainstem_edge'] = True
            G.nodes[nxt]['is_mainstem']                 = True
            # print(G[current][nxt][0]['is_mainstem_edge'])
            # print(G[current][nxt][1]['is_mainstem_edge'])

            process_node(nxt)
            return

        confluence = find_first_common_descendant(G, succs)
        if confluence is None:
            # print(current, succs)
            candidates = []
            values = {name: [] for name in ['swot_width', 'meand_len', 'hw']}
            ks = []
            for s in succs:
                edges = list(G[current][s].items())
                k = 0
                if len(edges) > 1:
                    k = select_best_parallel_edge(current, s)
                ks.append(k)
                for attr in ['swot_width', 'meand_len']:
                    val   =  G[current][s][k].get(attr,1)
                    if (attr == 'swot_width') & (val == -9999):
                        val = G[current][s][k].get('width',1)
                    values[attr].append(val)

                values['hw'].append(G[current][s][k].get('path_freq',0) + G[current][s][k].get('outlet_freq',0))


            bestidx = np.argmax(normalized_score(values,w = width_weight, c = hw_weight, ))
            best_succ = succs[bestidx]
            G[current][best_succ][ks[bestidx]]['is_mainstem_edge'] = True
            G.nodes[best_succ]['is_mainstem'] = True
            process_node(best_succ)
            return
        
        
        bp  =best_path_to_confluence(G, current, confluence)
        if bp is None:
            return
        # print(bp)
        mark_path(bp)
        process_node(confluence)

    
    headwater_node_types = [u for u, d in G.nodes(data=True) 
                            if G.in_degree(u) == 0 and d.get("node_type") == "Head_water"]

    if headwater_node_types:
        # One or more found
        headwaters = headwater_node_types
    else:
        headwaters = [n for n in topo if G.in_degree(n) == 0]
        if len(headwaters) != 1:

            components  = list(nx.weakly_connected_components(G))
            if len(components)>1:
                headwaters = []
                for comp in components:
                    G1 = nx.subgraph(G, comp)
                    h1 = [n for n in topo if G1.in_degree(n) == 0]

                    if len(h1) == 1:
                        headwaters.append(h1[0])
                    else:
                        conf = find_first_common_descendant(G1, h1)

                        bp   = best_path_to_confluence(G1, h1, conf)
                        headwaters.extend([n for n in bp[0] if G.in_degree(n) == 0])
            else:
                conf = find_first_common_descendant(G, headwaters)
                bp   = best_path_to_confluence(G, headwaters, conf)
                headwaters = [n for n in bp[0] if G.in_degree(n) == 0]


    for hw in headwaters:

        process_node(hw)
    # process_node('81250500031-81250500041-81250500051')
    return G


def assign_mainstem_by_mainpath(G, width_dict, width_col='width',
                                mainpath_attr='main_path_id',width_weight = 0.6,hw_weight = 0.4, **kwargs):
    """
    Apply the mainstem selection separately for each main_path_id group.

    This is cleaner and usually faster: each subnetwork is processed in isolation.
    """
    # print('start Code')
    nx.set_node_attributes(G, False, 'is_mainstem')
    for u, v, k in G.edges(keys=True):
        G[u][v][k]['is_mainstem_edge'] = False
    

    all_ids = set(
        data.get(mainpath_attr)
        for _, _, _, data in G.edges(keys=True, data=True)
        if data.get(mainpath_attr) is not None
    )

    for mpid in all_ids:
        # Extract subgraph for this main_path_id
        edges = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True)
                 if d.get(mainpath_attr) == mpid]
        if not edges:
            continue
        H = G.edge_subgraph(edges).copy()

        # Run the mainstem logic on this subgraph
        # print(mpid)
        assign_mainstem_with_threshold_all(H, width_dict, width_col=width_col,width_weight = width_weight, hw_weight = hw_weight, **kwargs)

        # Copy the results back into the main graph
        for u, v, k, d in H.edges(keys=True, data=True):
            if d.get('is_mainstem_edge', False):
                G[u][v][k]['is_mainstem_edge'] = True
                G.nodes[v]['is_mainstem'] = True

    return G


def distance_measures(G):
    # -----------------------------------------------------
    # Identify outlet and headwater nodes
    # -----------------------------------------------------
    outlet_nodes = [n for n in G.nodes() if G.out_degree(n) == 0]
    headwater_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]


    # -----------------------------------------------------
    # Helper: build a directed graph for Dijkstra
    # -----------------------------------------------------
    DG = nx.DiGraph()
    for u, v, k, d in G.edges(keys=True, data=True):
        DG.add_edge(u, v, weight=d.get("reach_len", 0.0))


    # -----------------------------------------------------
    # 1. Compute dist_out = shortest-path distance to any outlet
    # -----------------------------------------------------
    # Multi-source Dijkstra backwards from outlets
    dist_out_node = {n: float("inf") for n in G.nodes()}
    for outlet in outlet_nodes:
        dist_out_node[outlet] = 0.0

    # Run Dijkstra from all outlets
    # (We reverse edges so distances propagate upstream)
    revDG = DG.reverse()
    dist_out_node.update(
        nx.multi_source_dijkstra_path_length(revDG, outlet_nodes, weight="weight")
    )

    # Assign edge-level dist_out based on downstream node
    for u, v, k, d in G.edges(keys=True, data=True):
        d["dist_out_short"] = dist_out_node.get(v, float("inf"))


    # -----------------------------------------------------
    # 2 & 3: Hydro distance functions (downstream & upstream)
    # -----------------------------------------------------

    # Use caching to avoid recomputation
    @lru_cache(None)
    def hydro_dist_out_from_node(node):
        """Follow rch_id_dn_main repeatedly until outlet."""
        # Stop if outlet
        if G.out_degree(node) == 0:
            return 0.0

        # Get all outgoing edges
        edges = [(u, v, k, d) for u, v, k, d in G.out_edges(node, keys=True, data=True)]

        # Try to find the chosen downstream main reach
        for u, v, k, d in edges:
            if d.get("rch_id_dn_main") == d.get("reach_id"):
                # main path edge found
                return d["reach_len"] + hydro_dist_out_from_node(v)

        # Fallback: pick the first (should be rare)
        u, v, k, d = edges[0]
        return d["reach_len"] + hydro_dist_out_from_node(v)


    @lru_cache(None)
    def hydro_dist_hw_from_node(node):
        """Follow rch_id_up_main repeatedly until headwater."""
        # Stop at headwater
        if G.in_degree(node) == 0:
            return 0.0

        # Get all incoming edges
        edges = [(u, v, k, d) for u, v, k, d in G.in_edges(node, keys=True, data=True)]

        # Try to find selected upstream main reach
        for u, v, k, d in edges:
            if d.get("rch_id_up_main") == d.get("reach_id"):
                return d["reach_len"] + hydro_dist_hw_from_node(u)

        # fallback
        u, v, k, d = edges[0]
        return d["reach_len"] + hydro_dist_hw_from_node(u)


    # -----------------------------------------------------
    # Assign hydro distances to each edge
    # -----------------------------------------------------
    for u, v, k, d in G.edges(keys=True, data=True):

        # downstream hydro pathlength
        d["hydro_dist_out"] = hydro_dist_out_from_node(v)

        # upstream hydro pathlength
        d["hydro_dist_hw"] = hydro_dist_hw_from_node(u)


def assign_main_connection(G):
    # ---------------------------------------------------------
    # Helper function for selecting main upstream/downstream reach
    # ---------------------------------------------------------
    def choose_main_reach(candidates):
        """
        candidates: list of (reach_id, attributes_dict)
        Applies your logic:
            1. If all have same main_path_id:
                a) If any has main_stem_edge == True → choose that one
                b) Else choose the one with largest width
            2. If not same main_path_id:
                → choose the one with main_stem_edge == True
        """
        if not candidates:
            return None

        # Unpack
        reach_ids = [c[0] for c in candidates]
        attrs = [c[1] for c in candidates]
        main_path_ids = {a["main_path_id"] for a in attrs}

        # CASE 1 — all candidates share same main_path_id
        if len(main_path_ids) == 1:
            # a) Prefer main_stem_edge == True
            stem_edges = [(rid, a) for rid, a in candidates if a.get("main_stem_edge") is True]
            if stem_edges:
                return stem_edges[0][0]

            # b) Otherwise pick largest width
            sorted_by_width = sorted(candidates, key=lambda x: x[1].get("width", 0), reverse=True)
            return sorted_by_width[0][0]

        # CASE 2 — different main_path_id → pick main_stem_edge == True
        stem_edges = [(rid, a) for rid, a in candidates if a.get("main_stem_edge") is True]
        if stem_edges:
            return stem_edges[0][0]

        # Fallback: pick largest width
        sorted_by_width = sorted(candidates, key=lambda x: x[1].get("width", 0), reverse=True)
        return sorted_by_width[0][0]


    # ---------------------------------------------------------
    # Compute rch_id_up_main and rch_id_dn_main for each reach
    # ---------------------------------------------------------
    for u, v, k, data in G.edges(keys=True, data=True):

        reach_id = data["reach_id"]

        # find upstream edges ending at u
        upstream_edges = [
            (attrs["reach_id"], attrs)
            for uu, vv, kk, attrs in G.in_edges(u, keys=True, data=True)
        ]

        # find downstream edges starting from v
        downstream_edges = [
            (attrs["reach_id"], attrs)
            for uu, vv, kk, attrs in G.out_edges(v, keys=True, data=True)
        ]

        # choose main upstream reach
        data["rch_id_up_main"] = choose_main_reach(upstream_edges)

        # choose main downstream reach
        data["rch_id_dn_main"] = choose_main_reach(downstream_edges)



def parquet_to_df_optimized(path):
    df = duckdb.query(f"SELECT * FROM read_parquet('{path}')").to_df()
    
    # Convert to pandas-specific optimizations
    df["junction_id"] = df["junction_id"].astype("category")

    # Downcast numeric types
    df = df.astype({
        "node_id": "int32",
        "section_id": "int32",
        "reach_id": "int32",
        "section_node_size": "int32",
        "pass_size": "float32",
        "distance": "float32",
    })

    # timestamps already optimal
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph",required=True)
    ap.add_argument("--continent",required=True)
    ap.add_argument("--inputdir",required=True)
    ap.add_argument("--outdir",required=True)
    # ap.add_argument("--prefer_highs",action="store_true")
    ap.add_argument("--width-weight",type=float,default=0.6)
    ap.add_argument("--freq-hw-weight",type=float,default=0.2)
    ap.add_argument("--dist-hw-weight",type=float,default=0.2)
    ap.add_argument("--freq-out-weight",type=float,default=0.4)
    ap.add_argument("--dist-out-weight",type=float,default=0.0)
    args = ap.parse_args()
    
    continent = args.continent
    directory = args.inputdir
    os.makedirs(args.outdir,exist_ok=True)

    with open(f"{directory}output/{continent}/{args.graph}", "rb") as f:
        G = pickle.load(f)

    print('Load pkl done')
    df_input, dfNode_input = load_sword_data(data_dir=directory+'data/', continent = continent, include_nodes = True)
    print('Load SWORD files done')
    # dfNetworkEdge = create_edges_gdf(G, df_input, directory = '', save = False)
    # dfNetworkNode = create_network_nodes_gdf(G, directory = '', save = False, explode = False)

    # df_swot_nodes = open_SWOT_files(dfNode_input['node_id'].to_list(), directory, continent=continent, uncertainty_threshold = None)
    # df_swot_nodes = merge_SWOT_node_distance(df_swot_nodes, dfNode_input, dfNetworkEdge, dfNetworkNode)

    df_swot_nodes = parquet_to_df_optimized(directory + f'output/{continent}/{continent}_swot_nodes.parquet')
    df_swot_nodes = df_swot_nodes[['reach_id', 'width']].copy()
    df_swot_nodes = df_swot_nodes[(df_swot_nodes['width'] >= 30)]   # only trust measurement wider than 30m
    
    print('Load Parquet done')
    # Assign swot_width values to Graph
    swotWidthDict = df_swot_nodes.groupby('reach_id')[['width']].median().to_dict()
    for u,v,k,d in G.edges(data = True, keys = True):
        G[u][v][k]['swot_width']   = swotWidthDict['width'].get(d['reach_id'], -9999)

    # Assign meander length values to Graph
    dfMeanLen = dfNode_input.groupby('reach_id')['meand_len'].median().to_dict()
    for u,v,k,d in G.edges(data = True, keys = True):
        G[u][v][k]['meand_len'] = dfMeanLen.get(d['reach_id'], -9999)

    print('Assign meander length and swot_width Done')
    compute_up_down_best(G, widthW = args.width_weight, hwW = args.freq_hw_weight ,path_lenHwW=args.dist_hw_weight,
                            outW = args.freq_out_weight ,path_lenOutW=args.dist_out_weight)
    print('Compute up down best done')
    main_path(G)
    print('Main path done')
    # with open(os.path.join(directory + f'output/{continent}/{continent}_test.pkl'),"wb") as f:
    #     pickle.dump(G,f)
    DG = assign_mainstem_by_mainpath(G.copy(), swotWidthDict, width_weight = args.width_weight, hw_weight = args.freq_hw_weight)
    print('assign mainstem Done')

    assign_main_connection(DG)
    print('Main connections Done')
    distance_measures(DG)
    print('Distance measures Done')

    dfNetworkEdge = create_edges_gdf(DG, df_input, directory = directory, save = True , filename = f"{continent}/{continent}_network_edges")
    dfNetworkNode = create_network_nodes_gdf(DG, directory = directory, save = True, explode = False, filename = f"{continent}/{continent}_network_nodes")
    
    with open(os.path.join(directory + f'output/{continent}/{continent}.pkl'),"wb") as f:
        pickle.dump(DG,f)

if __name__ == "__main__":    
    main()
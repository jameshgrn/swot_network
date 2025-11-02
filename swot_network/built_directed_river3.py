#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_directed_river.py
Construct a directed, acyclic river network from an undirected graph with
labeled headwaters and outlets. Keeps equal-level edges by using a deterministic
tie-breaker to ensure acyclicity.

This version:
  - φ is computed with multi-source DIJKSTRA using edge weight attr 'distance'.
  - Stage-based φ recomputation (Option B): recompute φ after each enforcement stage.
  - "No local minima/maxima at Junctions" enforced as an invariant:
      * After initial orientation
      * After reliable-direction enforcement (with φ recomputed first)
      * After outlet/headwater enforcement (with φ recomputed first)
      * Once more before export
    Flips are minimal, cycle-safe, and never create:
      - edges INTO a Head_water
      - edges OUT OF an Outlet

Outputs:
  - Directed NetworkX DiGraph (pickle)
  - GeoPackage for nodes (layer 'nodes')
  - GeoPackage for edges (layer 'edges'), edges are LineStrings oriented u -> v
  - Diagnostics PNG plot
  - CSV exports for nodes and edges (optional)

Assumptions:
  - Input is a NetworkX undirected Graph or MultiGraph with node attributes:
      node['x'], node['y']     : coordinates (lon/lat or projected)
      node['node_type']        : {"Head_water","Outlet","Junction"}
      node['subnetwork_id']    : optional
  - Edge attribute:
      edge['distance']         : positive numeric distance used for weighted φ.
Author: (you)
"""
import argparse
import os
import pickle
from collections import deque
import networkx as nx
import pandas as pd

try:
    import geopandas as gpd
    from shapely.geometry import Point, LineString
except Exception as e:
    raise SystemExit(
        "This script requires GeoPandas and Shapely. Install with: pip install geopandas shapely\n"
        f"Import error: {e}"
    )

import matplotlib.pyplot as plt

# -----------------------------
# Core computations
# -----------------------------

def compute_outlet_distances(G, outlets):
    """
    (Legacy) Multi-source BFS hop distances to the nearest outlet.
    Returns dict dist[v] where dist[o] = 0 for o in outlets; unreachable => None.
    """
    dist: dict = {v: None for v in G}
    q = deque()
    for o in outlets:
        dist[o] = 0
        q.append(o)
    while q:
        u = q.popleft()
        for w in G.neighbors(u):
            if dist[w] is None:
                dist[w] = dist[u] + 1  # type: ignore
                q.append(w)
    return dist


def compute_weighted_outlet_distances(G, outlets, weight_attr="distance"):
    """
    Multi-source Dijkstra distances to the nearest outlet using edge weights.
    Returns dict dist[v] with float distances; unreachable nodes => None.

    Requirements:
      - Every traversed edge must have a positive numeric weight in 'weight_attr'.
    """
    for u, v, data in G.edges(data=True):
        w = data.get(weight_attr, None)
        if w is None or not isinstance(w, (int, float)) or w < 0:
            raise ValueError(
                f"Edge ({u},{v}) missing positive '{weight_attr}' weight needed for weighted φ."
            )
    dlen = nx.multi_source_dijkstra_path_length(G, sources=list(outlets), weight=weight_attr)
    dist = {v: dlen.get(v, None) for v in G.nodes()}
    return dist


def orient_edges_lexicographic(G, dist):
    """
    Orient edges downstream using (distance, node_id) order:
      - If dist(u) > dist(v) -> u -> v
      - If dist(v) > dist(u) -> v -> u
      - If dist(u) == dist(v) -> orient by sorted node_id (lexicographic)
    Skips edges with None distances (components not connected to any outlet).
    Returns DiGraph D with node attributes copied from G.
    """
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes(data=True))
    for u, v in G.edges():
        du, dv = dist[u], dist[v]
        if du is None or dv is None:
            continue
        if du < dv:
            D.add_edge(v, u)  # further -> nearer
        elif dv < du:
            D.add_edge(u, v)
        else:
            if u < v:
                D.add_edge(u, v)
            else:
                D.add_edge(v, u)
    return D


def add_hydrologic_weights(D, dist):
    """
    Adds hydrologic weights to D:
      - Node attribute 'phi' = distance to nearest outlet (weighted)
      - Edge attribute 'delta_phi' = phi(u) - phi(v) for edge u->v
      - Edge attribute 'is_equal_level' = True if delta_phi == 0 else False
    """
    nx.set_node_attributes(D, {v: dist[v] for v in D.nodes()}, name="phi")
    edge_delta = {}
    edge_equal = {}
    for u, v in D.edges():
        du, dv = dist[u], dist[v]
        dp = (du - dv) if (du is not None and dv is not None) else None
        edge_delta[(u, v)] = dp
        edge_equal[(u, v)] = (dp == 0)
    nx.set_edge_attributes(D, edge_delta, name="delta_phi")
    nx.set_edge_attributes(D, edge_equal, name="is_equal_level")


def validate_acyclic(D):
    """Returns True if D is acyclic; False otherwise."""
    return nx.is_directed_acyclic_graph(D)


def safe_flip_edge(D, src, dst):
    """
    Attempt to flip edge src->dst in D to dst->src, only if cycle-safe.
    Returns True if flipped, False otherwise.
    """
    if not D.has_edge(src, dst):
        return False
    D.remove_edge(src, dst)
    can_reach = nx.has_path(D, dst, src)  # would create cycle if True
    if can_reach:
        D.add_edge(src, dst)
        return False
    D.add_edge(dst, src)
    if not validate_acyclic(D):
        D.remove_edge(dst, src)
        D.add_edge(src, dst)
        return False
    return True


def _repair_junction_locally(D, dist, n, node_type_field="node_type", max_attempts=4):
    """
    Immediately repair a single Junction node n if it violates the in/out rule.
    Tries minimal, cycle-safe flips on incident edges (prefers smallest |Δφ|),
    without ever creating edges INTO Head_water or OUT OF Outlet.
    Returns True if repaired, False if not possible (without creating cycles or breaking hard rules).
    """
    def ntype(x): return D.nodes[x].get(node_type_field)
    def is_junction(x): return ntype(x) == "Junction"
    def is_headwater(x): return ntype(x) == "Head_water"
    def is_outlet(x): return ntype(x) == "Outlet"

    if not is_junction(n):
        return True  # nothing to do

    def need_in_out(x):
        return (D.in_degree(x) == 0), (D.out_degree(x) == 0)

    def cand_need_out(x):
        # flip (nbr->x) -> (x->nbr), forbidding pointing INTO headwater
        c = []
        for nbr in D.predecessors(x):
            if is_headwater(nbr):
                continue
            du, dv = dist.get(x), dist.get(nbr)
            score = abs((du or 0.0) - (dv or 0.0))
            c.append((score, nbr, x))  # flip src->dst
        return sorted(c, key=lambda t: t[0])

    def cand_need_in(x):
        # flip (x->nbr) -> (nbr->x), forbidding Outlet->x
        c = []
        for nbr in D.successors(x):
            if is_outlet(nbr):
                continue
            du, dv = dist.get(x), dist.get(nbr)
            score = abs((du or 0.0) - (dv or 0.0))
            c.append((score, x, nbr))  # flip src->dst
        return sorted(c, key=lambda t: t[0])

    attempts = 0
    while attempts < max_attempts:
        attempts += 1
        need_in, need_out = need_in_out(n)
        changed = False
        if need_out:
            for _, src, dst in cand_need_out(n):
                if safe_flip_edge(D, src, dst):
                    changed = True
                    break
        if need_in:
            for _, src, dst in cand_need_in(n):
                if safe_flip_edge(D, src, dst):
                    changed = True
                    break
        if not changed:
            break
        # satisfied?
        need_in, need_out = need_in_out(n)
        if not (need_in or need_out):
            return True
    return (D.in_degree(n) > 0 and D.out_degree(n) > 0)


def enforce_reliable_directions(G, D):
    """
    Respect reliable directed metadata on edges in G when classification == 'R' and confidence == 'H'.
    Cycle-safe flips/adds only. Immediately repairs any Junction that would violate the in/out rule
    as a consequence of an applied flip/add. Returns list of conflicts.
    """
    conflicts = []
    actions_taken = {"flipped": 0, "added": 0, "skipped_correct": 0}

    if isinstance(G, nx.MultiGraph):
        iterable = G.edges(keys=True, data=True)
    else:
        iterable = ((u, v, None, data) for u, v, data in G.edges(data=True))

    for u, v, k, data in iterable:
        cls = data.get("classification")
        conf = data.get("confidence")
        up_id = data.get("upstream_node")
        dn_id = data.get("downstream_node")
        if cls != "R" or conf not in {"H"} or up_id is None or dn_id is None:
            continue
        if up_id not in D or dn_id not in D:
            continue

        # Helper to attempt local repairs on affected Junctions after a change
        def _repair_affected():
            ok = True
            # Repair both endpoints if they are Junctions
            for n in (up_id, dn_id):
                ok = _repair_junction_locally(D, {}, n) and ok
            return ok

        # Case 1: already correct
        if D.has_edge(up_id, dn_id):
            actions_taken["skipped_correct"] += 1
            continue

        # Case 2: oriented backwards; try to flip safely
        if D.has_edge(dn_id, up_id):
            flipped = safe_flip_edge(D, dn_id, up_id)
            if flipped:
                actions_taken["flipped"] += 1
                _ = _repair_affected()
            else:
                conflicts.append({
                    "edge": f"({u},{v},{k})",
                    "desired": f"({up_id}->{dn_id})",
                    "reason": "cycle_if_flipped"
                })
            continue

        # Case 3: neither direction present; try to add if cycle-safe
        # (only add if dn_id cannot already reach up_id)
        if nx.has_path(D, dn_id, up_id):
            conflicts.append({
                "edge": f"({u},{v},{k})",
                "desired": f"({up_id}->{dn_id})",
                "reason": "cycle_if_added"
            })
        else:
            D.add_edge(up_id, dn_id)
            actions_taken["added"] += 1
            _ = _repair_affected()

    print(f"Reliable direction enforcement: {actions_taken['flipped']} flipped, {actions_taken['added']} added, {actions_taken['skipped_correct']} already correct, {len(conflicts)} conflicts")
    return conflicts



def enforce_outlet_headwater_rules(G, D):
    """
    Enforce edge direction rules:
      - Flow TO outlet: neighbor -> Outlet
      - Flow FROM headwater: Head_water -> neighbor
    Returns list of conflicts if cannot flip due to cycles.
    """
    outlets = {v for v, d in G.nodes(data=True) if d.get("node_type") == "Outlet"}
    headwaters = {v for v, d in G.nodes(data=True) if d.get("node_type") == "Head_water"}
    conflicts = []
    actions = {"outlet_fixes": 0, "headwater_fixes": 0, "conflicts": 0}
    if isinstance(G, nx.MultiGraph):
        iterable = G.edges(keys=True, data=True)
    else:
        iterable = ((u, v, None, data) for u, v, data in G.edges(data=True))
    for u, v, k, data in iterable:
        u_type = G.nodes[u].get("node_type")
        v_type = G.nodes[v].get("node_type")
        u_is_outlet = (u in outlets) or (u_type == "Outlet")
        v_is_outlet = (v in outlets) or (v_type == "Outlet")
        u_is_head = (u in headwaters) or (u_type == "Head_water")
        v_is_head = (v in headwaters) or (v_type == "Head_water")
        # TO Outlet
        if u_is_outlet and D.has_edge(u, v):
            if safe_flip_edge(D, u, v): actions["outlet_fixes"] += 1
            else:
                conflicts.append({"edge": f"({u},{v},{k})","issue":"should point TO outlet","reason":"cycle_if_flipped_to_outlet"}); actions["conflicts"] += 1
        elif v_is_outlet and D.has_edge(v, u):
            if safe_flip_edge(D, v, u): actions["outlet_fixes"] += 1
            else:
                conflicts.append({"edge": f"({u},{v},{k})","issue":"should point TO outlet","reason":"cycle_if_flipped_to_outlet"}); actions["conflicts"] += 1
        # FROM Head_water
        if u_is_head and D.has_edge(v, u):
            if safe_flip_edge(D, v, u): actions["headwater_fixes"] += 1
            else:
                conflicts.append({"edge": f"({u},{v},{k})","issue":"should point FROM headwater","reason":"cycle_if_flipped_from_headwater"}); actions["conflicts"] += 1
        elif v_is_head and D.has_edge(u, v):
            if safe_flip_edge(D, u, v): actions["headwater_fixes"] += 1
            else:
                conflicts.append({"edge": f"({u},{v},{k})","issue":"should point FROM headwater","reason":"cycle_if_flipped_from_headwater"}); actions["conflicts"] += 1
    print(f"Outlet/headwater enforcement: {actions['outlet_fixes']} outlet fixes, {actions['headwater_fixes']} headwater fixes, {actions['conflicts']} conflicts")
    return conflicts


def enforce_junction_bidirectionality(D, dist, node_type_field="node_type", max_passes=3):
    """
    Ensure every Junction has >=1 incoming and >=1 outgoing edge by flipping
    incident edges when cycle-safe. Prefer flips with smallest |phi(u)-phi(v)|.
    HARD RULES:
      - Never create edges INTO a Head_water (all edges incident to Head_water must be Head_water -> neighbor)
      - Never create edges OUT OF an Outlet (all edges incident to Outlet must be neighbor -> Outlet)
    Returns: dict {'flips': int, 'unresolved_junctions': [nodes], 'passes': int}
    """
    def ntype(n): return D.nodes[n].get(node_type_field)
    def is_junction(n): return ntype(n) == "Junction"
    def is_headwater(n): return ntype(n) == "Head_water"
    def is_outlet(n): return ntype(n) == "Outlet"

    def candidate_flips_need_out(n):
        # Need an outgoing: flip (nbr->n) to (n->nbr); skip if nbr is Head_water (would aim into headwater)
        cands = []
        for nbr in D.predecessors(n):
            if is_headwater(nbr):
                continue
            du, dv = dist.get(n), dist.get(nbr)
            score = abs((du or 0.0) - (dv or 0.0))
            cands.append((score, nbr, n))  # flip src->dst (nbr->n) to (n->nbr)
        return sorted(cands, key=lambda t: t[0])

    def candidate_flips_need_in(n):
        # Need an incoming: flip (n->nbr) to (nbr->n); skip if nbr is Outlet (would create Outlet->n)
        cands = []
        for nbr in D.successors(n):
            if is_outlet(nbr):
                continue
            du, dv = dist.get(n), dist.get(nbr)
            score = abs((du or 0.0) - (dv or 0.0))
            cands.append((score, n, nbr))  # flip src->dst (n->nbr) to (nbr->n)
        return sorted(cands, key=lambda t: t[0])

    flips = 0
    unresolved = set()
    passes = 0

    for p in range(max_passes):
        changed = False
        unresolved.clear()
        for n in D.nodes():
            if not is_junction(n):
                continue
            need_in = (D.in_degree(n) == 0)
            need_out = (D.out_degree(n) == 0)

            if need_out:
                for _, src, dst in candidate_flips_need_out(n):
                    if safe_flip_edge(D, src, dst):
                        flips += 1; changed = True; break

            if need_in:
                for _, src, dst in candidate_flips_need_in(n):
                    if safe_flip_edge(D, src, dst):
                        flips += 1; changed = True; break

            if D.in_degree(n) == 0 or D.out_degree(n) == 0:
                unresolved.add(n)

        passes = p
        if not changed:
            break

    return {"flips": flips, "unresolved_junctions": list(unresolved), "passes": passes}


def enforce_no_local_extrema_step(label, D, dist):
    """Run the junction bidirectionality invariant and log results."""
    rep = enforce_junction_bidirectionality(D, dist)
    if rep["unresolved_junctions"]:
        print(f"[{label}] WARNING: Junctions still violating in/out rule (cannot fix without cycles): {rep['unresolved_junctions']}")
    print(f"[{label}] Junction enforcement: {rep['flips']} flip(s) across {rep['passes']+1} pass(es)")


def summarize(D, dist):
    """Compute diagnostics for the directed network."""
    num_nodes = D.number_of_nodes()
    num_edges = D.number_of_edges()
    num_bifurcations = sum(1 for n in D if D.out_degree(n) > 1)
    cycles = 0 if validate_acyclic(D) else 1
    equal_edges = sum(1 for e in D.edges() if D.edges[e].get("is_equal_level", False))
    unreachable = sum(1 for v in dist if dist[v] is None)
    return pd.DataFrame({
        "metric": ["nodes", "directed_edges", "bifurcation_nodes", "cycles", "equal_level_edges", "unreachable_nodes"],
        "value": [num_nodes, num_edges, num_bifurcations, cycles, equal_edges, unreachable]
    })

# -----------------------------
# I/O utilities
# -----------------------------
def to_geopackages(D, dist, outdir, crs="EPSG:4326", write_csv=True, suffix=""):
    """
    Export nodes and edges to GeoPackages with correct orientation.
    Nodes: node_id, node_type, subnetwork_id, phi, out_degree, in_degree, geometry
    Edges: u, v, delta_phi, is_equal_level, geometry
    """
    node_records = []
    for n, d in D.nodes(data=True):
        x = d.get("x", None); y = d.get("y", None)
        geom = Point(x, y) if (x is not None and y is not None) else None
        node_records.append({
            "node_id": n,
            "node_type": d.get("node_type"),
            "subnetwork_id": d.get("subnetwork_id"),
            "phi": dist.get(n),
            "out_degree": D.out_degree(n),
            "in_degree": D.in_degree(n),
            "geometry": geom
        })
    gdf_nodes = gpd.GeoDataFrame(node_records, geometry="geometry", crs=crs)

    edge_records = []
    for u, v, d in D.edges(data=True):
        nu = D.nodes[u]; nv = D.nodes[v]
        x1, y1 = nu.get("x"), nu.get("y"); x2, y2 = nv.get("x"), nv.get("y")
        geom = LineString([(x1, y1), (x2, y2)]) if (x1 is not None and y1 is not None and x2 is not None and y2 is not None) else None
        edge_records.append({
            "u": u, "v": v,
            "delta_phi": d.get("delta_phi"),
            "is_equal_level": d.get("is_equal_level"),
            "geometry": geom
        })
    gdf_edges = gpd.GeoDataFrame(edge_records, geometry="geometry", crs=crs)

    nodes_gpkg = os.path.join(outdir, f"river_nodes{suffix}.gpkg")
    edges_gpkg = os.path.join(outdir, f"river_edges{suffix}.gpkg")
    if os.path.exists(nodes_gpkg): os.remove(nodes_gpkg)
    if os.path.exists(edges_gpkg): os.remove(edges_gpkg)
    gdf_nodes.to_file(nodes_gpkg, layer="nodes", driver="GPKG")
    gdf_edges.to_file(edges_gpkg, layer="edges", driver="GPKG")

    if write_csv and suffix == "":
        gdf_nodes.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_nodes.csv"), index=False)
        gdf_edges.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_edges.csv"), index=False)

    return nodes_gpkg, edges_gpkg, gdf_nodes, gdf_edges

def to_pickle(D, outdir):
    """Save the directed graph D as a NetworkX pickle."""
    pkl_path = os.path.join(outdir, "river_directed_graph.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(D, f, protocol=pickle.HIGHEST_PROTOCOL)
    return pkl_path

def plot_diagnostics(gdf_nodes, gdf_edges, outdir):
    """Basic plot of nodes and edges; direction implied by geometry orientation."""
    png_path = os.path.join(outdir, "river_diagnostics.png")
    plt.figure(figsize=(10, 10))
    edges_plot = gdf_edges.dropna(subset=["geometry"])
    for line in edges_plot.geometry:
        x, y = line.xy
        plt.plot(x, y)
    nodes_plot = gdf_nodes.dropna(subset=["geometry"])
    plt.scatter(nodes_plot.geometry.x, nodes_plot.geometry.y, s=10)
    plt.title("Directed River Network (arrows implied: upstream → downstream)")
    plt.xlabel("X"); plt.ylabel("Y")
    plt.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close()
    return png_path

# -----------------------------
# Main workflow
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Build a directed, acyclic river network with hydrologic weights.")
    parser.add_argument("--input", required=True, help="Path to undirected NetworkX Graph pickle (e.g., G_test.pkl).")
    parser.add_argument("--outdir", required=True, help="Directory to write outputs.")
    parser.add_argument("--crs", default="EPSG:4326", help="CRS for GeoPackages (default: EPSG:4326).")
    parser.add_argument("--write_csv", action="store_true", help="Also export CSVs for nodes and edges.")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load the undirected graph
    with open(args.input, "rb") as f:
        G = pickle.load(f)
    if not isinstance(G, (nx.Graph, nx.MultiGraph)):
        raise TypeError("Input pickle must contain a NetworkX Graph or MultiGraph (undirected).")

    # Identify outlets
    outlets = {v for v, d in G.nodes(data=True) if d.get("node_type") == "Outlet"}
    if not outlets:
        raise ValueError("No nodes labeled 'Outlet' found. Cannot compute downstream distances.")

    # ---- Stage 0: initial φ (weighted) + orientation ----
    dist = compute_weighted_outlet_distances(G, outlets=outlets, weight_attr="distance")
    D = orient_edges_lexicographic(G, dist)

    # Invariant after orientation
    enforce_no_local_extrema_step("after_orientation", D, dist)

    # Snapshot of first-step (φ-only) result
    D_hop = D.copy()
    add_hydrologic_weights(D_hop, dist)
    nodes_gpkg_hop, edges_gpkg_hop, _, _ = to_geopackages(
        D_hop, dist, args.outdir, crs=args.crs, write_csv=False, suffix="_hop_only"
    )

    # ---- Stage 1: reliable directions ----
    conflicts_r = enforce_reliable_directions(G, D)

    # Recompute φ (Option B: stage-based) and re-enforce invariant
    dist = compute_weighted_outlet_distances(G, outlets=outlets, weight_attr="distance")
    enforce_no_local_extrema_step("after_reliable", D, dist)





    # ---- Stage 2: outlet & headwater rules ----
    conflicts_oh = enforce_outlet_headwater_rules(G, D)

    # Recompute φ again and re-enforce invariant
    dist = compute_weighted_outlet_distances(G, outlets=outlets, weight_attr="distance")
    enforce_no_local_extrema_step("after_outlet_headwater", D, dist)

    # Hydrologic weights, validation, final invariant
    add_hydrologic_weights(D, dist)
    if not validate_acyclic(D):
        raise RuntimeError("Directed graph contains a cycle after enforcement.")
    enforce_no_local_extrema_step("before_export", D, dist)

    # Conflicts CSV if any
    conflicts = conflicts_r + conflicts_oh
    conflicts_csv = os.path.join(args.outdir, "river_conflicts.csv")
    if conflicts:
        pd.DataFrame(conflicts).to_csv(conflicts_csv, index=False)
        print(f"WARNING: {len(conflicts)} edges could not be enforced without making a cycle.")
        print("Details written to:", os.path.abspath(conflicts_csv))

    # Diagnostics + exports
    summary_df = summarize(D, dist)
    summary_csv = os.path.join(args.outdir, "river_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    pkl_path = to_pickle(D, args.outdir)
    nodes_gpkg, edges_gpkg, gdf_nodes, gdf_edges = to_geopackages(
        D, dist, args.outdir, crs=args.crs, write_csv=args.write_csv
    )
    png_path = plot_diagnostics(gdf_nodes, gdf_edges, args.outdir)

    # Console summary
    print("\n=== Directed River Network: Summary ===")
    print(summary_df.to_string(index=False))
    print("\nOutputs written to:", os.path.abspath(args.outdir))
    print("\nWeighted-φ snapshot (after Junction invariant, before reliable enforcement):")
    print(" - Nodes GeoPackage:", os.path.abspath(nodes_gpkg_hop))
    print(" - Edges GeoPackage:", os.path.abspath(edges_gpkg_hop))
    print("\nFinal version (after reliable and outlet/headwater enforcement + invariants):")
    print(" - Directed graph (pickle):", os.path.abspath(pkl_path))
    print(" - Nodes GeoPackage (layer 'nodes'):", os.path.abspath(nodes_gpkg))
    print(" - Edges GeoPackage (layer 'edges'):", os.path.abspath(edges_gpkg))
    print(" - Diagnostics plot:", os.path.abspath(png_path))
    print(" - Metrics CSV:", os.path.abspath(summary_csv))
    if conflicts:
        print(" - Conflicts CSV:", os.path.abspath(conflicts_csv))
    if args.write_csv:
        print(" - Nodes CSV:", os.path.abspath(os.path.join(args.outdir, 'river_nodes.csv')))
        print(" - Edges CSV:", os.path.abspath(os.path.join(args.outdir, 'river_edges.csv')))

if __name__ == "__main__":
    main()

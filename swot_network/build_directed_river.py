#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_directed_river.py

Construct a directed, acyclic river network from an undirected graph with
labeled headwaters and outlets. Keeps equal-level edges by using a deterministic
tie-breaker to ensure acyclicity.

Outputs:
  - Directed NetworkX DiGraph (pickle)
  - GeoPackage for nodes (layer 'nodes')
  - GeoPackage for edges (layer 'edges'), edges are LineStrings oriented u -> v
  - Diagnostics PNG plot
  - CSV exports for nodes and edges (optional, default on)

Assumptions:
  - Input is a NetworkX undirected Graph pickle with node attributes:
      node['x'], node['y']     : coordinates (lon/lat or projected)
      node['node_type']        : one of {"Head_water", "Outlet", "Junction"} (case-sensitive)
      node['subnetwork_id']    : optional
  - Distances are unweighted hop counts (use Dijkstra with edge weights later if needed).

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
    raise SystemExit("This script requires GeoPandas and Shapely. Install with: pip install geopandas shapely\n"
                     f"Import error: {e}")

import matplotlib.pyplot as plt


# -----------------------------
# Core computations
# -----------------------------

def compute_outlet_distances(G, outlets):
    """
    Multi-source BFS hop distances to the nearest outlet.
    Returns dict dist[v] where dist[o] = 0 for o in outlets.
    Unreachable nodes will have dist[v] = None.
    """
    dist = {v: None for v in G}
    q = deque()

    for o in outlets:
        dist[o] = 0
        q.append(o)

    while q:
        u = q.popleft()
        for w in G.neighbors(u):
            if dist[w] is None:
                dist[w] = dist[u] + 1
                q.append(w)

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
        # Skip components not connected to any outlet
        if du is None or dv is None:
            continue

        if du < dv:
            # v is further from outlet than u, so v -> u (downstream moves to smaller dist)
            D.add_edge(v, u)
        elif dv < du:
            D.add_edge(u, v)
        else:
            # equal-level: orient deterministically by node id to avoid cycles
            if u < v:
                D.add_edge(u, v)
            else:
                D.add_edge(v, u)

    return D


def add_hydrologic_weights(D, dist):
    """
    Adds hydrologic weights to D:
      - Node attribute 'phi' = distance to nearest outlet (hop count)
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
    """
    Returns True if D is acyclic; False otherwise.
    """
    try:
        next(nx.simple_cycles(D))
        return False
    except StopIteration:
        return True


def summarize(D, dist):
    """
    Compute basic diagnostics for the directed river network.
    Returns a pandas DataFrame with metrics and values.
    """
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

def to_geopackages(D, dist, outdir, crs="EPSG:4326", write_csv=True):
    """
    Export nodes and edges to GeoPackages with correct orientation.

    Nodes layer fields:
      node_id, node_type, subnetwork_id, phi, out_degree, in_degree, geometry (Point)

    Edges layer fields:
      u, v, delta_phi, is_equal_level, geometry (LineString from u -> v)
    """
    # ----- Nodes GDF -----
    node_records = []
    for n, d in D.nodes(data=True):
        x = d.get("x", None)
        y = d.get("y", None)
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

    # ----- Edges GDF -----
    edge_records = []
    for u, v, d in D.edges(data=True):
        nu = D.nodes[u]
        nv = D.nodes[v]
        x1, y1 = nu.get("x"), nu.get("y")
        x2, y2 = nv.get("x"), nv.get("y")
        geom = LineString([(x1, y1), (x2, y2)]) if (x1 is not None and y1 is not None and x2 is not None and y2 is not None) else None
        edge_records.append({
            "u": u,
            "v": v,
            "delta_phi": d.get("delta_phi"),
            "is_equal_level": d.get("is_equal_level"),
            "geometry": geom
        })
    gdf_edges = gpd.GeoDataFrame(edge_records, geometry="geometry", crs=crs)

    nodes_gpkg = os.path.join(outdir, "river_nodes.gpkg")
    edges_gpkg = os.path.join(outdir, "river_edges.gpkg")

    if os.path.exists(nodes_gpkg):
        os.remove(nodes_gpkg)
    if os.path.exists(edges_gpkg):
        os.remove(edges_gpkg)

    gdf_nodes.to_file(nodes_gpkg, layer="nodes", driver="GPKG")
    gdf_edges.to_file(edges_gpkg, layer="edges", driver="GPKG")

    # Optional CSVs
    if write_csv:
        gdf_nodes.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_nodes.csv"), index=False)
        gdf_edges.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_edges.csv"), index=False)

    return nodes_gpkg, edges_gpkg, gdf_nodes, gdf_edges


def to_pickle(D, outdir):
    """
    Save the directed graph D as a NetworkX pickle.
    """
    pkl_path = os.path.join(outdir, "river_directed_graph.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(D, f, protocol=pickle.HIGHEST_PROTOCOL)
    return pkl_path


def plot_diagnostics(gdf_nodes, gdf_edges, outdir):
    """
    Create a simple plot of nodes and edges. No explicit coloring to keep dependencies light and
    follow constraints. The direction is implied by edge geometry orientation (u -> v).
    """
    png_path = os.path.join(outdir, "river_diagnostics.png")

    plt.figure(figsize=(10, 10))

    # Edges first
    edges_plot = gdf_edges.dropna(subset=["geometry"])
    for line in edges_plot.geometry:
        x, y = line.xy
        plt.plot(x, y)

    # Nodes on top
    nodes_plot = gdf_nodes.dropna(subset=["geometry"])
    plt.scatter(nodes_plot.geometry.x, nodes_plot.geometry.y, s=10)

    plt.title("Directed River Network (arrows implied: upstream → downstream)")
    plt.xlabel("X")
    plt.ylabel("Y")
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
    if not isinstance(G, (nx.Graph, nx.OrderedGraph)):
        raise TypeError("Input pickle must contain a NetworkX Graph (undirected).")

    # Identify outlets & headwaters
    outlets = {v for v, d in G.nodes(data=True) if d.get("node_type") == "Outlet"}
    headwaters = {v for v, d in G.nodes(data=True) if d.get("node_type") == "Head_water"}

    if not outlets:
        raise ValueError("No nodes labeled 'Outlet' found. Cannot compute downstream distances.")

    # 1) Distances (phi) to outlets
    dist = compute_outlet_distances(G, outlets=outlets)

    # 2) Direct edges with equal-level ties kept by lexicographic orientation
    D = orient_edges_lexicographic(G, dist)

    # 3) Hydrologic weights
    add_hydrologic_weights(D, dist)

    # 4) Validate acyclicity
    if not validate_acyclic(D):
        raise RuntimeError("Directed graph appears to contain a cycle; tie-breaking may need adjustment.")

    # 5) Produce diagnostics summary
    summary_df = summarize(D, dist)
    summary_csv = os.path.join(args.outdir, "river_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    # 6) Exports
    pkl_path = to_pickle(D, args.outdir)
    nodes_gpkg, edges_gpkg, gdf_nodes, gdf_edges = to_geopackages(D, dist, args.outdir, crs=args.crs, write_csv=args.write_csv)
    png_path = plot_diagnostics(gdf_nodes, gdf_edges, args.outdir)

    # 7) Print a nice summary for the console
    print("\n=== Directed River Network: Summary ===")
    print(summary_df.to_string(index=False))
    print("\nOutputs written to:", os.path.abspath(args.outdir))
    print(" - Directed graph (pickle):", os.path.abspath(pkl_path))
    print(" - Nodes GeoPackage (layer 'nodes'):", os.path.abspath(nodes_gpkg))
    print(" - Edges GeoPackage (layer 'edges'):", os.path.abspath(edges_gpkg))
    print(" - Diagnostics plot:", os.path.abspath(png_path))
    print(" - Metrics CSV:", os.path.abspath(summary_csv))
    if args.write_csv:
        print(" - Nodes CSV:", os.path.abspath(os.path.join(args.outdir, 'river_nodes.csv')))
        print(" - Edges CSV:", os.path.abspath(os.path.join(args.outdir, 'river_edges.csv')))


if __name__ == "__main__":
    main()

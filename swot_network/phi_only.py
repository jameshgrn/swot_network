#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a directed, acyclic river network using ONLY φ-potential from an undirected graph.

Rules enforced:
  - Edges flow toward decreasing φ (distance to outlet)
  - Deterministic tie-break for equal φ
  - Head_water => no incoming edges
  - Outlet => no outgoing edges
  - Junction => at least 1 in & 1 out if cycle-safe to enforce

Exports:
  - Directed NetworkX pickle
  - GeoPackages: nodes (layer 'nodes'), edges (layer 'edges')
  - CSV: nodes & edges

Requires node attributes:
  node['x'], node['y'], node['node_type'] in {"Head_water","Outlet","Junction"}
Requires edge attribute:
  edge['distance'] > 0

Author: (you)
"""

import os
import pickle
import argparse
from collections import deque

import networkx as nx
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
import matplotlib.pyplot as plt


# ================================================================
# Core φ-based Hydrology Functions
# ================================================================

def compute_weighted_outlet_distances(G, outlets, weight_attr="distance"):
    for u, v, d in G.edges(data=True):
        w = d.get(weight_attr)
        if w is None or w <= 0:
            raise ValueError(f"Edge ({u},{v}) missing positive '{weight_attr}'")
    dlen = nx.multi_source_dijkstra_path_length(G, outlets, weight=weight_attr)
    return {n: dlen.get(n, None) for n in G.nodes()}


def orient_edges_lexicographic(G, dist):
    """Downstream = toward OUTLET (lower φ)."""
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes(data=True))
    for u, v in G.edges():
        du, dv = dist[u], dist[v]
        if du is None or dv is None:
            continue
        if du > dv:
            D.add_edge(u, v)
        elif dv > du:
            D.add_edge(v, u)
        else:
            # Equal φ → deterministic tie-breaker
            if u < v:
                D.add_edge(u, v)
            else:
                D.add_edge(v, u)
    return D


def safe_flip_edge(D, u, v):
    """Flip u→v to v→u only if cycle-safe."""
    if not D.has_edge(u, v):
        return False
    D.remove_edge(u, v)
    if nx.has_path(D, v, u):  # would create cycle
        D.add_edge(u, v)
        return False
    D.add_edge(v, u)
    return True


def enforce_outlet_headwater_rules(G, D):
    actions = {"outlet": 0, "headwater": 0}
    for u, v in list(D.edges()):
        ut = G.nodes[u].get("node_type")
        vt = G.nodes[v].get("node_type")

        if ut == "Outlet" and D.has_edge(u, v):
            if safe_flip_edge(D, u, v):
                actions["outlet"] += 1

        if vt == "Head_water" and D.has_edge(u, v):
            if safe_flip_edge(D, u, v):
                actions["headwater"] += 1

    print(f"[Hard Rules] Fixed: {actions}")
    return actions

def enforce_junction_bidirectionality(G, D, dist, max_passes=3, debug_node=None):
    """
    Ensure every Junction has >=1 incoming and >=1 outgoing edge (cycle-safe),
    respecting hard rules:
      - Never create edges INTO a Head_water
      - Never create edges OUT OF an Outlet

    Returns: dict with flips (int) and final list of unresolved junction ids.
    """
    def is_junction(n):   return D.nodes[n].get("node_type") == "Junction"
    def is_headwater(n):  return D.nodes[n].get("node_type") == "Head_water"
    def is_outlet(n):     return D.nodes[n].get("node_type") == "Outlet"
    def phi_score(a, b):  return abs((dist.get(a) or 0.0) - (dist.get(b) or 0.0))

    flips = 0

    # Multiple repair passes
    for p in range(max_passes):
        changed = False

        for n in sorted(D.nodes()):  # deterministic
            if not is_junction(n): 
                continue

            need_in  = (D.in_degree(n)  == 0)
            need_out = (D.out_degree(n) == 0)
            if not (need_in or need_out):
                continue

            # Build candidates, smallest |Δφ| first
            candidates = []
            if need_in:
                # Need an incoming: flip (n->nbr) to (nbr->n), but not from Outlet
                for nbr in D.successors(n):
                    if is_outlet(nbr):
                        continue
                    candidates.append((phi_score(n, nbr), n, nbr))
            if need_out:
                # Need an outgoing: flip (nbr->n) to (n->nbr), but not into Head_water
                for nbr in D.predecessors(n):
                    if is_headwater(nbr):
                        continue
                    candidates.append((phi_score(n, nbr), nbr, n))

            for _, src, dst in sorted(candidates):
                if safe_flip_edge(D, src, dst):
                    flips += 1
                    changed = True
                    break  # one flip per node per pass

            if debug_node and n == debug_node:
                print("DEBUG junction state", n, "in/out =", D.in_degree(n), D.out_degree(n))

        if not changed:
            break

    # ===== Final verification on the *current* D (no flips) =====
    unresolved = []
    for n in D.nodes():
        if is_junction(n):
            if D.in_degree(n) == 0 or D.out_degree(n) == 0:
                unresolved.append(n)

    print(f"[Junc Invariant] flips={flips}, unresolved={len(unresolved)}")
    return {"flips": flips, "unresolved": unresolved}

def verify_degrees(D):
    """Return dict of violations in the current directed graph D."""
    bad = {"junctions": [], "headwaters": [], "outlets": []}
    for n, d in D.nodes(data=True):
        t = d.get("node_type")
        indeg, outdeg = D.in_degree(n), D.out_degree(n)
        if t == "Junction" and (indeg == 0 or outdeg == 0):
            bad["junctions"].append((n, indeg, outdeg))
        elif t == "Head_water" and indeg > 0:
            bad["headwaters"].append((n, indeg, outdeg))
        elif t == "Outlet" and outdeg > 0:
            bad["outlets"].append((n, indeg, outdeg))
    return bad


# ================================================================
# Export Utilities
# ================================================================

def add_hydrologic_weights(D, dist):
    nx.set_node_attributes(D, dist, "phi")
    for u, v in D.edges():
        phi_u, phi_v = dist[u], dist[v]
        D.edges[u, v]["delta_phi"] = phi_u - phi_v
        D.edges[u, v]["is_equal_level"] = (phi_u == phi_v)


def export_outputs(D, dist, outdir, crs="EPSG:4326"):
    # Nodes
    node_records = []
    for n, d in D.nodes(data=True):
        node_records.append({
            "node_id": n,
            "node_type": d.get("node_type"),
            "phi": dist.get(n),
            "in_deg": D.in_degree(n),
            "out_deg": D.out_degree(n),
            "geometry": Point(d.get("x"), d.get("y"))
        })
    gdf_nodes = gpd.GeoDataFrame(node_records, geometry="geometry", crs=crs)

    # Edges
    edge_records = []
    for u, v, d in D.edges(data=True):
        nu, nv = D.nodes[u], D.nodes[v]
        edge_records.append({
            "u": u, "v": v,
            "delta_phi": d.get("delta_phi"),
            "is_equal_level": d.get("is_equal_level"),
            "geometry": LineString([(nu.get("x"), nu.get("y")), (nv.get("x"), nv.get("y"))])
        })
    gdf_edges = gpd.GeoDataFrame(edge_records, geometry="geometry", crs=crs)

    # Write GeoPackages
    npth = os.path.join(outdir, "river_nodes.gpkg")
    epth = os.path.join(outdir, "river_edges.gpkg")
    for p in (npth, epth):
        if os.path.exists(p): os.remove(p)

    gdf_nodes.to_file(npth, layer="nodes", driver="GPKG")
    gdf_edges.to_file(epth, layer="edges", driver="GPKG")

    # CSVs
    gdf_nodes.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_nodes.csv"), index=False)
    gdf_edges.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_edges.csv"), index=False)

    # Pickle graph
    pkl = os.path.join(outdir, "river_directed.pkl")
    with open(pkl, "wb") as f: pickle.dump(D, f)

    print("\n✅ Exported:")
    print(" ", pkl)
    print(" ", npth)
    print(" ", epth)
    print(" ", "CSV versions")


# ================================================================
# Main Entry
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="Directed river (φ-only)")
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--crs", default="EPSG:4326")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    with open(args.input, "rb") as f:
        G = pickle.load(f)

    outlets = {n for n, d in G.nodes(data=True) if d.get("node_type") == "Outlet"}
    if not outlets:
        raise ValueError("No Outlet nodes found")

    # φ-potential
    dist = compute_weighted_outlet_distances(G, outlets)

    # Orientation from φ only
    D = orient_edges_lexicographic(G, dist)

    # Hard rules first
    enforce_outlet_headwater_rules(G, D)

    # Recompute φ (edges may have flipped)
    dist = compute_weighted_outlet_distances(G, outlets)

    # Junction invariant (with final verification baked in)
    rep = enforce_junction_bidirectionality(G, D, dist, max_passes=20, debug_node="82285000351-82285000361-82285000421")

    # Final, belt-and-suspenders verification on the very D we export
    viol = verify_degrees(D)
    if viol["junctions"] or viol["headwaters"] or viol["outlets"]:
        # Persist details if anything slipped through
        rows = []
        for n, i, o in viol["junctions"]:
            rows.append({"node_id": n, "node_type": "Junction", "in_deg": i, "out_deg": o})
        for n, i, o in viol["headwaters"]:
            rows.append({"node_id": n, "node_type": "Head_water", "in_deg": i, "out_deg": o})
        for n, i, o in viol["outlets"]:
            rows.append({"node_id": n, "node_type": "Outlet", "in_deg": i, "out_deg": o})

        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "degree_violations.csv"), index=False)
            print("⚠️ Degree-rule violations written to degree_violations.csv")

    # After junction enforcement, refresh φ again
    dist = compute_weighted_outlet_distances(G, outlets)

    # Only now attach final weights + equal-level tags
    add_hydrologic_weights(D, dist)

    # Now export the exact same D we just verified
    export_outputs(D, dist, args.outdir, args.crs)

    print("\n✅ φ-only directed network complete.")
    if rep["unresolved"]:
        print("⚠️ Unresolved junctions (post-pass verification):", len(rep["unresolved"]))

        export_outputs(D, dist, args.outdir, args.crs)
        print("\n✅ φ-only directed network complete.")


if __name__ == "__main__":
    main()

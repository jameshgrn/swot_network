#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Component-wise refinement of φ-only directed river networks using reliable upstream/downstream metadata.

Hard rules (cannot be violated):
  - Head_water: only outgoing edges
  - Outlet: only incoming edges
  - Junctions: >=1 incoming AND >=1 outgoing, IF feasible
  - DAG: enforced via topological rank constraints

Soft objective (weights adjustable):
  1) Minimize disagreement with R-metadata directions (strong penalty)
  2) Minimize flips of U-metadata vs φ-only direction (weaker penalty)
  3) Minimize φ-uphill flow (tiny tie-breaker)

Outputs:
  - river_directed_refined.pkl
  - river_nodes_refined.gpkg, river_edges_refined.gpkg
  - river_nodes_refined.csv, river_edges_refined.csv
  - r_direction_conflicts.csv (only edges where R requested a flip but hydrology prevented agreement)
  - degree_violations_refined.csv (only if any exist)
  - refine_report.txt

Solver:
  Prefers HiGHS (fast) if installed. Otherwise uses CBC automatically.
"""

import os
import math
import pickle
import argparse
from typing import Dict, Tuple, List, Hashable

import pandas as pd
import networkx as nx

try:
    import geopandas as gpd
    from shapely.geometry import Point, LineString
except ImportError:
    raise SystemExit("Requires: pip install geopandas shapely")

try:
    import pulp
    try:
        from pulp import HiGHS_CMD  # PuLP >= 2.7
        _HIGHS_AVAILABLE = True
    except Exception:
        _HIGHS_AVAILABLE = False
except ImportError:
    raise SystemExit("Requires: pip install pulp")


# ------------------------------------------------
# Helper utilities
# ------------------------------------------------

def build_undirected_skeleton(D: nx.DiGraph, weight_attr="distance") -> nx.Graph:
    """Simple G from D — min weight per pair, preserving node attributes."""
    G = nx.Graph()
    for n, nd in D.nodes(data=True):
        G.add_node(n, **nd)
    for u, v, ed in D.edges(data=True):
        w = ed.get(weight_attr)
        if not G.has_edge(u, v):
            G.add_edge(u, v, **({weight_attr: w} if w is not None else {}))
        else:
            old = G[u][v].get(weight_attr)
            if w is not None and (old is None or w < old):
                G[u][v][weight_attr] = w
    return G


def compute_phi_undirected(G: nx.Graph, weight_attr="distance") -> Dict[Hashable, float]:
    outlets = [n for n, d in G.nodes(data=True) if d.get("node_type") == "Outlet"]
    if not outlets:
        raise RuntimeError("No Outlet found → cannot compute φ")
    for u, v, d in G.edges(data=True):
        w = d.get(weight_attr)
        if w is None or not isinstance(w, (int, float)) or w <= 0:
            raise ValueError(f"Edge ({u},{v}) missing positive '{weight_attr}'")
    return nx.multi_source_dijkstra_path_length(G, outlets, weight=weight_attr)


# ------------------------------------------------
# MILP solve for a single component
# ------------------------------------------------

def solve_component(
    D_sub: nx.DiGraph,
    phi: Dict[Hashable, float],
    weight_attr="distance",
    wR=1000.0,
    wU=1.0,
    wUp=0.001,
    prefer_highs=True,
):
    """Solve global orientation for a single connected component."""

    nodes = list(D_sub.nodes())
    N = D_sub.number_of_nodes()
    M = N  # Big-M rank bound

    # Undirected edge pairs with sorted repr
    pairs = sorted({
        tuple(sorted((u, v), key=str)) for u, v in D_sub.edges()
    })

    # Neighborhood index
    nbrs = {n: set() for n in nodes}
    for a, b in pairs:
        nbrs[a].add(b)
        nbrs[b].add(a)

    # Node types
    ntype = nx.get_node_attributes(D_sub, "node_type")

    # Gather current φ-only directions and R metadata
    edge_info = {}
    for a, b in pairs:
        ed = D_sub.get_edge_data(a, b) or D_sub.get_edge_data(b, a)
        curr = 1 if D_sub.has_edge(a, b) else 0

        up = ed.get("upstream_node")
        dn = ed.get("downstream_node")
        conf = ed.get("confidence")

        desired = None
        has_prior = False
        if conf == "R" and up is not None and dn is not None \
           and isinstance(up, (str,int)) and isinstance(dn,(str,int)):
            su, sv = str(a), str(b)
            sup, sdn = str(up), str(dn)
            if sup == su and sdn == sv: desired = 1; has_prior = True
            elif sup == sv and sdn == su: desired = 0; has_prior = True

        pa, pb = phi.get(a, math.inf), phi.get(b, math.inf)
        edge_info[(a, b)] = dict(
            curr_u_to_v=curr,
            has_prior=has_prior,
            desired=desired,
            uphill_a2b=max(0, pb-pa),
            uphill_b2a=max(0, pa-pb),
        )

    # MILP
    m = pulp.LpProblem("refine_component", pulp.LpMinimize)

    x = { (a,b): pulp.LpVariable(f"x_{a}__{b}", 0, 1, cat="Binary")
          for a,b in pairs }
    r = { n: pulp.LpVariable(f"r_{n}", 0, N-1, cat="Integer")
          for n in nodes }

    terms = []
    for (a, b), info in edge_info.items():
        if info["has_prior"]:
            if info["desired"] == 1:
                terms.append(wR*(1 - x[(a,b)]))
            else:
                terms.append(wR*(x[(a,b)]))
        else:
            if info["curr_u_to_v"] == 1:
                terms.append(wU*(1 - x[(a,b)]))
            else:
                terms.append(wU*(x[(a,b)]))
        terms.append(wUp*( x[(a,b)]*info["uphill_a2b"]
                         + (1-x[(a,b)])*info["uphill_b2a"]))
    m += pulp.lpSum(terms)

    # DAG rank constraints
    for a,b in pairs:
        m += r[a] - r[b] >= 1 - M*(1 - x[(a,b)])
        m += r[b] - r[a] >= 1 - M*(x[(a,b)])

    # Hard hydrology rules
    for n,t in ntype.items():
        if t == "Head_water":
            for w in nbrs[n]:
                a,b = sorted((n,w), key=str)
                var = x[(a,b)]
                if n == a: m += var == 1
                else:      m += var == 0
        elif t == "Outlet":
            for w in nbrs[n]:
                a,b = sorted((n,w), key=str)
                var = x[(a,b)]
                if n == a: m += var == 0
                else:      m += var == 1
        elif t == "Junction":
            inc, out = [], []
            for w in nbrs[n]:
                a,b = sorted((n,w), key=str)
                var = x[(a,b)]
                if ntype.get(w) != "Outlet":
                    inc.append((var if n!=a else (1-var)))
                if ntype.get(w) != "Head_water":
                    out.append((var if n==a else (1-var)))
            if inc: m += pulp.lpSum(inc) >= 1
            if out: m += pulp.lpSum(out) >= 1

    solver = HiGHS_CMD(msg=False) if (prefer_highs and _HIGHS_AVAILABLE) \
             else pulp.PULP_CBC_CMD(msg=False)

    status_code = m.solve(solver)
    status = pulp.LpStatus[status_code]

    chosen = { (a,b): int(round(pulp.value(x[(a,b)]) or 0)) for a,b in pairs }

    return chosen, status, edge_info


# ------------------------------------------------
# Final build + export
# ------------------------------------------------

def build_refined_graph(Din, components, comp_results, phi):
    D = nx.DiGraph()
    D.add_nodes_from(Din.nodes(data=True))
    edge_flags = {}

    for comp_nodes, (chosen, _, _) in zip(components, comp_results):
        pairs = chosen.keys()
        for a,b in pairs:
            val = chosen[(a,b)]
            u,v = (a,b) if val==1 else (b,a)
            ed = Din.get_edge_data(a,b) or Din.get_edge_data(b,a) or {}
            D.add_edge(u, v, **ed.copy())
            edge_flags[(u,v)] = (a,b,val)

    # add phi and flags
    for (u,v) in D.edges():
        pu,pv = phi.get(u,math.inf), phi.get(v,math.inf)
        dp = None if math.isinf(pu) or math.isinf(pv) else pu-pv
        D.edges[u,v]["delta_phi"] = dp
        D.edges[u,v]["is_equal_level"] = (dp==0)

    return D


def export_outputs(D, outdir, phi, comp_results):
    # write nodes
    nrows=[]
    for n,nd in D.nodes(data=True):
        nrows.append({
            "node_id":n, "node_type":nd.get("node_type"),
            "phi":phi.get(n),
            "in_deg":D.in_degree(n),
            "out_deg":D.out_degree(n),
            "geometry":Point(nd.get("x"),nd.get("y"))
        })
    gdfn=gpd.GeoDataFrame(nrows,geometry="geometry",crs="EPSG:4326")
    gdfn.to_file(os.path.join(outdir,"river_nodes_refined.gpkg"),
                 layer="nodes",driver="GPKG")
    gdfn.drop(columns=["geometry"]).to_csv(
        os.path.join(outdir,"river_nodes_refined.csv"),index=False)

    # write edges
    erows=[]
    for u,v,ed in D.edges(data=True):
        nu,nv=D.nodes[u],D.nodes[v]
        geom=LineString([(nu.get("x"),nu.get("y")),(nv.get("x"),nv.get("y"))]) \
             if None not in (nu.get("x"),nu.get("y"),nv.get("x"),nv.get("y")) else None
        erows.append({
            "u":u,"v":v,
            "phi":phi.get(u),
            "delta_phi":ed.get("delta_phi"),
            "is_equal_level":ed.get("is_equal_level"),
            "upstream_node":ed.get("upstream_node"),
            "downstream_node":ed.get("downstream_node"),
            "confidence":ed.get("confidence"),
            "distance":ed.get("distance"),
            "geometry":geom,
            'section_id':ed.get("section_id"),
            'UD_slope':ed.get("UD_slope"),
            'DU_slope':ed.get("DU_slope"),
            'slopeP':ed.get("slopeP"),
            'slopeF':ed.get("slopeF"),
            'SE':ed.get("SE"),
            'convergence':ed.get("convergence")
        })
    gdfe=gpd.GeoDataFrame(erows,geometry="geometry",crs="EPSG:4326")
    gdfe.to_file(os.path.join(outdir,"river_edges_refined.gpkg"),
                 layer="edges",driver="GPKG")
    gdfe.drop(columns=["geometry"]).to_csv(
        os.path.join(outdir,"river_edges_refined.csv"),index=False)

    # write PKL
    with open(os.path.join(outdir,"river_directed_refined.pkl"),"wb") as f:
        pickle.dump(D,f)

    # report comp stats
    with open(os.path.join(outdir,"refine_report.txt"),"w") as f:
        for i,(chosen,status,_) in enumerate(comp_results):
            f.write(f"Component {i}: status={status}, edges={len(chosen)}\n")

    print("✅ Export complete")
    return gdfe


# ------------------------------------------------
# Main
# ------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_pkl",required=True)
    ap.add_argument("--outdir",required=True)
    ap.add_argument("--prefer_highs",action="store_true")
    ap.add_argument("--wR",type=float,default=1000.0)
    ap.add_argument("--wU",type=float,default=1.0)
    ap.add_argument("--wUp",type=float,default=0.001)
    args = ap.parse_args()
    os.makedirs(args.outdir,exist_ok=True)

    with open(args.input_pkl,"rb") as f:
        Din: nx.DiGraph = pickle.load(f)

    # skeleton + φ once for whole network
    G = build_undirected_skeleton(Din)
    phi = compute_phi_undirected(G)

    # components for solving
    components = list(nx.weakly_connected_components(Din))
    comp_results=[]

    for comp in components:
        D_sub = Din.subgraph(comp).copy()
        chosen,status,ein = solve_component(
            D_sub,phi,
            wR=args.wR,wU=args.wU,wUp=args.wUp,
            prefer_highs=args.prefer_highs)
        comp_results.append((chosen,status,ein))

    # assemble final D
    Dref = build_refined_graph(Din,components,comp_results,phi)

    # verify & export
    gdfe = export_outputs(Dref,args.outdir,phi,comp_results)

    # R-disagreement csv
    rows=[]
    for u,v,ed in Dref.edges(data=True):
        conf=ed.get("confidence")
        up,dn=ed.get("upstream_node"),ed.get("downstream_node")
        if conf=="R" and up is not None and dn is not None:
            if str(u)!=str(up) and str(v)!=str(up):
                # disagreement
                rows.append({
                    "u":u,"v":v,
                    "upstream_node":up,
                    "downstream_node":dn,
                    "confidence":conf,
                    "phi":ed.get("phi"),
                    "delta_phi":ed.get("delta_phi"),
                })
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir,
                                           "r_direction_conflicts.csv"),
                              index=False)

    print("✅ φ+R refinement complete!")
    print("Outputs in",args.outdir)

if __name__=="__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_directed_river_C1_STRICT.py

C1 STRICT (NO DELETIONS):
• Build a directed DAG from an undirected NetworkX Graph.
• Final hard rules:
    - Head_water: in==0, out>=1
    - Outlet    : in>=1, out==0
    - Junction  : in>=1, out>=1
• Weighted φ = multi-source Dijkstra (edge attr 'distance').
• Enforce reliable directions (confidence == 'R') where possible (U ignored).
• Robust cycle resolution:
    - cyclewise repair (normalize head/out incidence + flip one J→J)
    - locked-cycle breaker (headwater priority)
    - plateau SCC resolver (φ-equal components with tolerance)
• R-stickiness everywhere + restore_R_if_safe pass after cycle breaking.
• FINAL: hydrology repair pass to fix any lingering C1 node-degree violations
  (prefers U edges; allowed to flip R if that is the only cycle-safe choice).

I/O:
  Input: undirected Graph (not MultiGraph)
    Node attrs: node_type ∈ {"Head_water","Junction","Outlet"}, x, y (required)
    Edge attrs: distance (float>0), confidence ∈ {"R","U"}; for R, upstream_node, downstream_node
  Outputs:
    - river_nodes_hop_only.gpkg / river_edges_hop_only.gpkg
    - river_nodes.gpkg / river_edges.gpkg (+ optional CSVs)
    - river_directed_graph.pkl
    - river_summary.csv
    - river_conflicts.csv (if any R edges could not be enforced)
    - On validation failure: final_cycle_nodes/edges.csv (+ hard_rule_violators.csv)
    - On validation failure: final_state_nodes/edges.csv and .gpkg (exact failing state)
"""

import argparse
import math
import os
import pickle
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd

try:
    import geopandas as gpd
    from shapely.geometry import Point, LineString
except Exception as e:
    raise SystemExit(
        "GeoPandas/Shapely required. Install with: pip install geopandas shapely\n"
        f"Import error: {e}"
    )

import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────
# Basic helpers
# ─────────────────────────────────────────────────────────
def ntype(D: nx.DiGraph, n: Any) -> Optional[str]:
    return D.nodes[n].get("node_type")

def is_head(D: nx.DiGraph, n: Any) -> bool:
    return ntype(D, n) == "Head_water"

def is_out(D: nx.DiGraph, n: Any) -> bool:
    return ntype(D, n) == "Outlet"

def is_junc(D: nx.DiGraph, n: Any) -> bool:
    return ntype(D, n) == "Junction"

def valid(D: nx.DiGraph) -> bool:
    return nx.is_directed_acyclic_graph(D)

def _node_sig(D: nx.DiGraph, n: Any) -> Dict[str, Any]:
    return {
        "node": n,
        "type": D.nodes[n].get("node_type"),
        "in_deg": D.in_degree(n),
        "out_deg": D.out_degree(n),
    }

def hard_node_rule_ok(D: nx.DiGraph, n: Any) -> bool:
    t = ntype(D, n)
    indeg, outdeg = D.in_degree(n), D.out_degree(n)
    if t == "Head_water":
        return indeg == 0 and outdeg >= 1
    if t == "Outlet":
        return indeg >= 1 and outdeg == 0
    if t == "Junction":
        return indeg >= 1 and outdeg >= 1
    return True

def would_break_headwater_outlet(D: nx.DiGraph, src: Any, dst: Any) -> bool:
    """
    Considering flipping src->dst to dst->src:
      - forbid INTO Head_water
      - forbid OUT OF Outlet
    """
    if is_head(D, src):   # new dst->src would be ... -> Head_water (illegal)
        return True
    if is_out(D, dst):    # new dst->src would be Outlet -> ... (illegal)
        return True
    return False

def _is_nan(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# ─────────────────────────────────────────────────────────
# φ (weighted multi-source Dijkstra) + initial orientation
# ─────────────────────────────────────────────────────────
def compute_phi(G: nx.Graph, outlets: Set[Any], weight_attr="distance") -> Dict[Any, float]:
    for u, v, d in G.edges(data=True):
        w = d.get(weight_attr, None)
        if w is None or not isinstance(w, (int, float)) or w < 0:
            raise ValueError(f"Edge ({u},{v}) missing positive '{weight_attr}'")
    dlen = nx.multi_source_dijkstra_path_length(G, sources=list(outlets), weight=weight_attr)
    return {n: dlen.get(n, None) for n in G.nodes()}

def orient_all(G: nx.Graph, phi: Dict[Any, float]) -> nx.DiGraph:
    """
    Orient EVERY edge (no skipping). None φ is treated as +∞.
    Lower φ = closer to outlet = downstream.
    Ties (including None/None) -> lexicographic by node id.
    """
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes(data=True))
    INF = float("inf")
    for u, v in G.edges():
        du = phi.get(u, None); dv = phi.get(v, None)
        uval = INF if du is None else du
        vval = INF if dv is None else dv
        if uval < vval:
            D.add_edge(v, u)  # higher -> lower
        elif vval < uval:
            D.add_edge(u, v)
        else:
            D.add_edge(*( (u, v) if str(u) < str(v) else (v, u) ))
    return D


# ─────────────────────────────────────────────────────────
# R helpers (stickiness & metadata)
# ─────────────────────────────────────────────────────────
def _get_edge_data(G: nx.Graph, u: Any, v: Any) -> Optional[dict]:
    if G.has_edge(u, v):
        return G[u][v]
    if G.has_edge(v, u):
        return G[v][u]
    return None

def is_R_desired(G: nx.Graph, u: Any, v: Any) -> bool:
    """
    Does the undirected edge {u,v} have reliable metadata that desires u->v?
    """
    d = _get_edge_data(G, u, v)
    if not d:
        return False
    if d.get("confidence") != "R":
        return False
    up = d.get("upstream_node")
    dn = d.get("downstream_node")
    return (up == u and dn == v)

def is_R_any(G: nx.Graph, u: Any, v: Any) -> bool:
    """Does the undirected edge {u,v} have confidence == 'R'?"""
    d = _get_edge_data(G, u, v)
    return bool(d and d.get("confidence") == "R")

def is_R_correct_now(G: nx.Graph, D: nx.DiGraph, u: Any, v: Any) -> bool:
    """Is u->v currently present in D AND desired by R metadata?"""
    return D.has_edge(u, v) and is_R_desired(G, u, v)


# ─────────────────────────────────────────────────────────
# Flip primitives (no deletions)
# ─────────────────────────────────────────────────────────
def safe_flip(D: nx.DiGraph, src: Any, dst: Any) -> bool:
    """
    Flip src->dst to dst->src IF:
      • the flip won't create a cycle (classic test)
      • and it won't violate headwater/outlet rule
    """
    if not D.has_edge(src, dst):
        return False
    if would_break_headwater_outlet(D, src, dst):
        return False
    D.remove_edge(src, dst)
    # Would adding dst->src create a cycle? That’s equivalent to: is there a path src→dst already?
    if nx.has_path(D, src, dst):
        D.add_edge(src, dst)
        return False
    D.add_edge(dst, src)
    return True

def forced_flip(D: nx.DiGraph, src: Any, dst: Any) -> bool:
    """
    Flip src->dst to dst->src ignoring the cycle test, BUT still respecting head/out rules.
    Used inside SCC/cycle repair to make progress without deletions.
    """
    if not D.has_edge(src, dst):
        return False
    if would_break_headwater_outlet(D, src, dst):
        return False
    D.remove_edge(src, dst)
    D.add_edge(dst, src)
    return True


# ─────────────────────────────────────────────────────────
# Cycle breakers (R-stickiness aware)
# ─────────────────────────────────────────────────────────
def break_cycles_cyclewise(G: nx.Graph, D: nx.DiGraph, phi: Dict[Any, float], max_iters=5000) -> int:
    """
    Handle one simple cycle at a time:
      1) Normalize edges incident to Outlets (neighbor -> Outlet).
      2) Normalize edges incident to Headwaters (Headwater -> neighbor).
      3) Flip one Junction->Junction edge (min |Δφ|), preferring NON-R edges first.
    All flips avoid violating head/out; no deletions.
    """
    total_flips = 0
    iters = 0

    def _norm_pair(a, b) -> int:
        flips = 0
        # Outlet incidence
        if is_out(D, a) and D.has_edge(a, b):
            if not would_break_headwater_outlet(D, a, b):
                D.remove_edge(a, b); D.add_edge(b, a); flips += 1
        if is_out(D, b) and D.has_edge(b, a):
            if not would_break_headwater_outlet(D, b, a):
                D.remove_edge(b, a); D.add_edge(a, b); flips += 1
        # Headwater incidence
        if is_head(D, b) and D.has_edge(a, b):
            if not would_break_headwater_outlet(D, a, b):
                D.remove_edge(a, b); D.add_edge(b, a); flips += 1
        if is_head(D, a) and D.has_edge(b, a):
            if not would_break_headwater_outlet(D, b, a):
                D.remove_edge(b, a); D.add_edge(a, b); flips += 1
        return flips

    while iters < max_iters:
        iters += 1
        try:
            cyc = nx.find_cycle(D, orientation='original')
        except nx.NetworkXNoCycle:
            break
        nodes = [cyc[0][0]] + [e[1] for e in cyc]
        changed = False

        # Step 1 & 2: normalize head/out incidence along this cycle
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i+1]
            f = _norm_pair(a, b)
            total_flips += f
            if f > 0:
                changed = True

        # Step 3: pick best Junction->Junction flip
        nonR = []
        yesR = []
        for i in range(len(nodes) - 1):
            u, v = nodes[i], nodes[i+1]
            if not D.has_edge(u, v):  # may have been normalized
                continue
            if is_junc(D, u) and is_junc(D, v) and not would_break_headwater_outlet(D, u, v):
                du, dv = phi.get(u, 0.0), phi.get(v, 0.0)
                tup = (abs((du or 0.0) - (dv or 0.0)), str(u), str(v), u, v)
                if is_R_correct_now(G, D, u, v):
                    yesR.append(tup)   # flipping this would break an R-correct edge; avoid
                else:
                    nonR.append(tup)
        pick = None
        if nonR:
            nonR.sort(key=lambda t: (t[0], t[1], t[2]))
            pick = nonR[0]
        elif yesR:
            yesR.sort(key=lambda t: (t[0], t[1], t[2]))
            pick = yesR[0]

        if pick:
            _, _, _, u, v = pick
            D.remove_edge(u, v); D.add_edge(v, u)
            total_flips += 1
            changed = True

        if not changed:
            break
    print(f"[cyclewise] iters={iters}, flips={total_flips}")
    return total_flips


def break_fully_locked_cycles(G: nx.Graph, D: nx.DiGraph, phi: Dict[Any, float], max_iters=4000) -> int:
    """
    Break cycles that are 'locked' by hard rules, with Headwater priority:
      • normalize outlet/headwater incidence along the cycle
      • if still cyclic, flip best Junction->Junction edge (prefer NON-R; fallback to R if needed)
      • if none available, try head->...->out rotation
    No deletions; never creates Outlet->* or *->Head_water.
    """
    total = 0
    iters = 0

    def _norm_cycle(nodes) -> int:
        flips = 0
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i+1]
            # Outlet incidence
            if is_out(D, a) and D.has_edge(a, b):
                if not would_break_headwater_outlet(D, a, b):
                    D.remove_edge(a, b); D.add_edge(b, a); flips += 1
            if is_out(D, b) and D.has_edge(b, a):
                if not would_break_headwater_outlet(D, b, a):
                    D.remove_edge(b, a); D.add_edge(a, b); flips += 1
            # Headwater incidence
            if is_head(D, b) and D.has_edge(a, b):
                if not would_break_headwater_outlet(D, a, b):
                    D.remove_edge(a, b); D.add_edge(b, a); flips += 1
            if is_head(D, a) and D.has_edge(b, a):
                if not would_break_headwater_outlet(D, b, a):
                    D.remove_edge(b, a); D.add_edge(a, b); flips += 1
        return flips

    while iters < max_iters:
        iters += 1
        try:
            cyc = nx.find_cycle(D, orientation='original')
        except nx.NetworkXNoCycle:
            break

        cyc_nodes = [cyc[0][0]] + [e[1] for e in cyc]
        changed = False

        f1 = _norm_cycle(cyc_nodes)
        if f1:
            total += f1
            changed = True

        # try a best J->J flip (prefer NON-R)
        nonR, yesR = [], []
        for i in range(len(cyc_nodes) - 1):
            u, v = cyc_nodes[i], cyc_nodes[i+1]
            if not D.has_edge(u, v):
                continue
            if is_junc(D, u) and is_junc(D, v) and not would_break_headwater_outlet(D, u, v):
                du, dv = phi.get(u, 0.0), phi.get(v, 0.0)
                tup = (abs((du or 0.0) - (dv or 0.0)), str(u), str(v), u, v)
                if is_R_correct_now(G, D, u, v):
                    yesR.append(tup)
                else:
                    nonR.append(tup)
        pick = None
        if nonR:
            nonR.sort(key=lambda t: (t[0], t[1], t[2]))
            pick = nonR[0]
        elif yesR:
            yesR.sort(key=lambda t: (t[0], t[1], t[2]))
            pick = yesR[0]

        if pick:
            _, _, _, u, v = pick
            D.remove_edge(u, v); D.add_edge(v, u)
            total += 1
            changed = True
        else:
            # rotate along Headwater -> ... -> Outlet path if both exist
            heads = [n for n in cyc_nodes if is_head(D, n)]
            outs = [n for n in cyc_nodes if is_out(D, n)]
            if heads and outs:
                h = heads[0]
                start_idx = cyc_nodes.index(h)
                o = None
                for k in range(1, len(cyc_nodes)):
                    n = cyc_nodes[(start_idx + k) % (len(cyc_nodes) - 1)]
                    if is_out(D, n):
                        o = n; break
                if o is not None:
                    idx = start_idx
                    while cyc_nodes[idx] != o:
                        u = cyc_nodes[idx]; v = cyc_nodes[idx + 1]
                        # want u -> v
                        if D.has_edge(v, u) and not would_break_headwater_outlet(D, v, u):
                            D.remove_edge(v, u); D.add_edge(u, v)
                            total += 1; changed = True

        if not changed:
            break

    print(f"[locked_cycle_fix] iters={iters}, flips={total}")
    return total


# ─────────────────────────────────────────────────────────
# Plateau SCC resolver (φ-equal components, R-stickiness aware)
# ─────────────────────────────────────────────────────────
def resolve_plateau_sccs(
    G: nx.Graph,
    D: nx.DiGraph,
    phi: Dict[Any, float],
    tol: float = 1e-6,
    max_rounds: int = 4
) -> int:
    """
    Break SCCs whose nodes lie on a flat φ plateau (max-min <= tol).
    Strategy (NO DELETIONS):
      • For each such SCC:
          - Build undirected view U on component.
          - Choose a root: an Outlet in the SCC if present; else node with minimal φ (tie: str()).
          - BFS on U to get a tree toward root.
          - Desired orientation for tree edges is child -> parent (drain to root),
            BUT never produce Outlet->* or *->Head_water.
          - Prefer NOT to flip edges that are currently R-correct.
          - For NON-tree edges: orient along decreasing BFS depth (toward root) with same head/out guard and R-stickiness.
    Returns number of flips performed.
    """
    total_flips = 0
    rounds = 0
    INF = float("inf")

    def _phi(n): 
        v = phi.get(n, None)
        return INF if v is None else v

    while rounds < max_rounds:
        rounds += 1
        changed_any = False

        # Find SCCs
        comps = [set(c) for c in nx.strongly_connected_components(D) if len(c) > 1]
        if not comps:
            break

        for comp in comps:
            vals = [_phi(n) for n in comp]
            if any(v == INF for v in vals):
                continue
            if (max(vals) - min(vals)) > tol:
                continue

            # Undirected view
            U = nx.Graph()
            U.add_nodes_from(comp)
            for u in comp:
                for v in D.successors(u):
                    if v in comp:
                        U.add_edge(u, v)

            # Choose root: prefer an Outlet, else argmin φ (tie → str())
            outlets_in = [n for n in comp if is_out(D, n)]
            if outlets_in:
                root = sorted(outlets_in, key=lambda x: str(x))[0]
            else:
                root = min(comp, key=lambda x: (_phi(x), str(x)))

            # BFS tree to root
            parent = {root: None}
            order = [root]
            q = [root]
            while q:
                a = q.pop(0)
                for b in U.neighbors(a):
                    if b not in parent:
                        parent[b] = a
                        order.append(b)
                        q.append(b)

            # Depths
            depth = {}
            for n in order:
                depth[n] = 0 if parent[n] is None else depth[parent[n]] + 1

            # Tree edges (child -> parent), but honor R-stickiness when choosing to flip
            for n in order:
                p = parent[n]
                if p is None:
                    continue
                child, par = n, p
                desired = (child, par)
                if would_break_headwater_outlet(D, desired[0], desired[1]):
                    desired = (par, child)
                    if would_break_headwater_outlet(D, desired[0], desired[1]):
                        continue
                u, v = desired
                if D.has_edge(v, u) and not D.has_edge(u, v):
                    # avoid flipping if current v->u is R-correct
                    if is_R_correct_now(G, D, v, u):
                        continue
                    if safe_flip(D, v, u) or forced_flip(D, v, u):
                        total_flips += 1
                        changed_any = True

            # Non-tree edges: orient higher-depth -> lower-depth
            for u, v in U.edges():
                is_tree = (parent.get(u, None) == v) or (parent.get(v, None) == u)
                if is_tree:
                    continue
                if depth[u] > depth[v]:
                    desired = (u, v)
                elif depth[v] > depth[u]:
                    desired = (v, u)
                else:
                    desired = ( (u, v) if str(u) < str(v) else (v, u) )

                if would_break_headwater_outlet(D, desired[0], desired[1]):
                    desired = (desired[1], desired[0])
                    if would_break_headwater_outlet(D, desired[0], desired[1]):
                        continue
                a, b = desired
                if D.has_edge(b, a) and not D.has_edge(a, b):
                    if is_R_correct_now(G, D, b, a):
                        continue
                    if safe_flip(D, b, a) or forced_flip(D, b, a):
                        total_flips += 1
                        changed_any = True

        if not changed_any:
            break

    print(f"[plateau_scc] rounds={rounds}, flips={total_flips}, tol={tol}")
    return total_flips


# ─────────────────────────────────────────────────────────
# Junction bidirectionality (no deletions, R-stickiness aware)
# ─────────────────────────────────────────────────────────
def enforce_junction_bidirectionality(G: nx.Graph, D: nx.DiGraph, phi: Dict[Any, float], max_passes=4) -> Dict[str, Any]:
    flips = 0
    unresolved = set()
    for _ in range(max_passes):
        changed = False
        unresolved.clear()
        for n in D.nodes():
            if not is_junc(D, n):
                continue

            # need out: flip (nbr->n) -> (n->nbr) if legal, prefer NON-R flips
            if D.out_degree(n) == 0:
                nonR, yesR = [], []
                for nbr in list(D.predecessors(n)):
                    if is_head(D, nbr):  # would create INTO headwater after flip
                        continue
                    if D.has_edge(nbr, n):
                        if is_R_correct_now(G, D, nbr, n):
                            yesR.append(nbr)
                        else:
                            nonR.append(nbr)
                tried = False
                for nbr in nonR + yesR:
                    if safe_flip(D, nbr, n) or forced_flip(D, nbr, n):
                        flips += 1; changed = True; tried = True; break
                if not tried:
                    unresolved.add(n)

            # need in: flip (n->nbr) -> (nbr->n) if legal, prefer NON-R flips
            if D.in_degree(n) == 0:
                nonR, yesR = [], []
                for nbr in list(D.successors(n)):
                    if is_out(D, nbr):  # would create OUT OF outlet after flip
                        continue
                    if D.has_edge(n, nbr):
                        if is_R_correct_now(G, D, n, nbr):
                            yesR.append(nbr)
                        else:
                            nonR.append(nbr)
                tried = False
                for nbr in nonR + yesR:
                    if safe_flip(D, n, nbr) or forced_flip(D, n, nbr):
                        flips += 1; changed = True; tried = True; break
                if not tried:
                    unresolved.add(n)

            if D.in_degree(n) == 0 or D.out_degree(n) == 0:
                unresolved.add(n)

        if not changed:
            break
    print(f"[junction] passes={max_passes}, flips={flips}, unresolved={len(unresolved)}")
    return {"flips": flips, "unresolved": list(unresolved)}


# ─────────────────────────────────────────────────────────
# Hard rules & Reliable enforcement (R)
# ─────────────────────────────────────────────────────────
def fix_hard_rules(D: nx.DiGraph, phi: Dict[Any, float]) -> None:
    """
    Enforce:
      - no OUT OF Outlet
      - no INTO Head_water
    via flips only (safe or forced). No deletions.
    """
    total = 0
    changed = True
    while changed:
        changed = False
        for u, v in list(D.edges()):
            if is_out(D, u) and D.has_edge(u, v):
                if safe_flip(D, u, v) or forced_flip(D, u, v):
                    total += 1; changed = True
            if is_head(D, v) and D.has_edge(u, v):
                if safe_flip(D, u, v) or forced_flip(D, u, v):
                    total += 1; changed = True
    print(f"[hard_rules] total_fixes={total}")

def enforce_R(G: nx.Graph, D: nx.DiGraph, phi: Dict[Any, float]) -> List[dict]:
    """
    Enforce reliable (confidence == 'R') edge directions via flips only.
    Never deletes, never adds. 'U' edges ignored.
    Hydrology is prioritized over R when they conflict.
    """
    conflicts = []
    flips = 0
    ok = 0
    it = ((u, v, None, d) for u, v, d in G.edges(data=True))
    for u, v, k, d in it:
        if d.get("confidence") != "R":
            continue
        up = d.get("upstream_node"); dn = d.get("downstream_node")
        if _is_nan(up) or _is_nan(dn) or up not in D or dn not in D:
            continue
        # sanity wrt hard rules (desired)
        if is_out(D, up) or is_head(D, dn):
            conflicts.append({"edge": f"({u},{v})", "desired": f"{up}->{dn}", "reason": "violates_hard_rules"})
            continue
        # already ok?
        if D.has_edge(up, dn):
            ok += 1
            continue
        # opposite exists?
        if D.has_edge(dn, up):
            if safe_flip(D, dn, up) or forced_flip(D, dn, up):
                flips += 1
            else:
                conflicts.append({"edge": f"({u},{v})", "desired": f"{up}->{dn}", "reason": "blocked"})
            continue
        # neither direction present (should not happen; we oriented all edges)
        conflicts.append({"edge": f"({u},{v})", "desired": f"{up}->{dn}", "reason": "missing_edge_in_D"})
    print(f"[R] flips={flips}, ok={ok}, conflicts={len(conflicts)}")
    return conflicts

def restore_R_if_safe(G: nx.Graph, D: nx.DiGraph) -> int:
    """
    Post-cycle-fix repair: for each R edge, if current D has it backwards and
    flipping back to (up->dn) is cycle-safe and doesn't violate head/out, do it.
    """
    flips = 0
    for u, v, d in G.edges(data=True):
        if d.get("confidence") != "R":
            continue
        up = d.get("upstream_node"); dn = d.get("downstream_node")
        if _is_nan(up) or _is_nan(dn) or up not in D or dn not in D:
            continue
        if D.has_edge(up, dn):
            continue
        if D.has_edge(dn, up):
            if not would_break_headwater_outlet(D, dn, up):
                D.remove_edge(dn, up)
                if not nx.has_path(D, up, dn):
                    D.add_edge(up, dn)
                    flips += 1
                else:
                    D.add_edge(dn, up)
    if flips:
        print(f"[restore_R] flipped_back={flips}")
    return flips


# ─────────────────────────────────────────────────────────
# FINAL: Hydrology degree repair (no deletions; R-aware; DAG-safe)
# ─────────────────────────────────────────────────────────
def _violating_nodes(D: nx.DiGraph) -> List[Any]:
    bad = []
    for n in D.nodes():
        if not hard_node_rule_ok(D, n):
            bad.append(n)
    return bad

def _best_flip_for_need_out(G: nx.Graph, D: nx.DiGraph, phi: Dict[Any, float], n: Any) -> Optional[Tuple[Any, Any, Tuple]]:
    """
    n needs an outgoing edge; consider flipping (nbr->n) -> (n->nbr)
    Scored by:
        (breaks_R_now, improves_R_now, |Δφ|, lex)
    Prefer: does NOT break existing R; DOES satisfy R if desired; small |Δφ|
    """
    cands = []
    for nbr in D.predecessors(n):
        if not D.has_edge(nbr, n):
            continue
        if is_head(D, nbr):
            continue  # would aim INTO headwater after flip
        # current edge is nbr->n; flipping to n->nbr
        breaks_R = 1 if is_R_correct_now(G, D, nbr, n) else 0
        improves_R = 0 if is_R_desired(G, n, nbr) else 1
        du, dv = phi.get(n, 0.0), phi.get(nbr, 0.0)
        score = (breaks_R, improves_R, abs((du or 0.0) - (dv or 0.0)), str(n), str(nbr))
        if not would_break_headwater_outlet(D, nbr, n):
            cands.append((score, nbr, n))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    score, src, dst = cands[0]
    return (src, dst, score)

def _best_flip_for_need_in(G: nx.Graph, D: nx.DiGraph, phi: Dict[Any, float], n: Any) -> Optional[Tuple[Any, Any, Tuple]]:
    """
    n needs an incoming edge; consider flipping (n->nbr) -> (nbr->n)
    Score like above.
    """
    cands = []
    for nbr in D.successors(n):
        if not D.has_edge(n, nbr):
            continue
        if is_out(D, nbr):
            continue  # would create OUT OF outlet after flip
        breaks_R = 1 if is_R_correct_now(G, D, n, nbr) else 0
        improves_R = 0 if is_R_desired(G, nbr, n) else 1
        du, dv = phi.get(n, 0.0), phi.get(nbr, 0.0)
        score = (breaks_R, improves_R, abs((du or 0.0) - (dv or 0.0)), str(n), str(nbr))
        if not would_break_headwater_outlet(D, n, nbr):
            cands.append((score, n, nbr))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    score, src, dst = cands[0]
    return (src, dst, score)

def final_hydrology_repair(G: nx.Graph, D: nx.DiGraph, phi: Dict[Any, float], max_passes: int = 10) -> Dict[str, int]:
    """
    Fix all remaining C1 node-degree violations WITHOUT adding/removing edges (flips only).
    - Prefer U edges; allow R flips if needed (user chose A).
    - Never violate headwater/outlet rules.
    - Only use cycle-safe flips to keep DAG property.
    Returns counts of flips and passes.
    """
    total_flips = 0
    passes = 0
    for p in range(max_passes):
        passes = p + 1
        changed = False
        viols = _violating_nodes(D)
        if not viols:
            break

        for n in viols:
            t = ntype(D, n)
            indeg, outdeg = D.in_degree(n), D.out_degree(n)

            # Headwater: in==0, out>=1
            if t == "Head_water":
                # If out==0, must create out by flipping (nbr->n) -> (n->nbr)
                if outdeg == 0:
                    pick = _best_flip_for_need_out(G, D, phi, n)
                    if pick:
                        src, dst, _ = pick
                        if safe_flip(D, src, dst):
                            total_flips += 1; changed = True
                # in must be 0; if there is any in-edge, flip it away (cycle-safe)
                for nbr in list(D.predecessors(n)):
                    if safe_flip(D, nbr, n):
                        total_flips += 1; changed = True

            # Outlet: in>=1, out==0
            elif t == "Outlet":
                # If any out-edges exist, flip them toward outlet
                for nbr in list(D.successors(n)):
                    if safe_flip(D, n, nbr):
                        total_flips += 1; changed = True
                # If in==0, try to get an in-edge by flipping (n->nbr) -> (nbr->n)
                if indeg == 0:
                    pick = _best_flip_for_need_in(G, D, phi, n)
                    if pick:
                        src, dst, _ = pick
                        if safe_flip(D, src, dst):
                            total_flips += 1; changed = True

            # Junction: in>=1, out>=1
            elif t == "Junction":
                # Need OUT?
                if outdeg == 0:
                    pick = _best_flip_for_need_out(G, D, phi, n)
                    if pick:
                        src, dst, _ = pick
                        if safe_flip(D, src, dst):
                            total_flips += 1; changed = True
                # Need IN?
                if indeg == 0:
                    pick = _best_flip_for_need_in(G, D, phi, n)
                    if pick:
                        src, dst, _ = pick
                        if safe_flip(D, src, dst):
                            total_flips += 1; changed = True

        if not changed:
            break

        # keep DAG (safe_flip guarantees this, but be defensive)
        if not valid(D):
            raise RuntimeError("final_hydrology_repair created a cycle unexpectedly.")

    print(f"[final_hydrology_repair] passes={passes}, flips={total_flips}, remaining_violators={len(_violating_nodes(D))}")
    return {"passes": passes, "flips": total_flips}


# ─────────────────────────────────────────────────────────
# Exports & diagnostics
# ─────────────────────────────────────────────────────────
def add_phi_attrs(D: nx.DiGraph, phi: Dict[Any, float]) -> None:
    nx.set_node_attributes(D, phi, "phi")
    for u, v in D.edges():
        du, dv = phi.get(u), phi.get(v)
        dp = None if (du is None or dv is None) else (du - dv)
        D[u][v]["delta_phi"] = dp
        D[u][v]["is_equal_level"] = (dp == 0 if dp is not None else False)

def save_geopackages(D: nx.DiGraph, phi: Dict[Any, float], outdir: str, crs="EPSG:4326", write_csv=True, suffix=""):
    node_rows = []
    for n, d in D.nodes(data=True):
        x, y = d.get("x"), d.get("y")
        geom = Point(x, y) if (x is not None and y is not None) else None
        node_rows.append({
            "node_id": n,
            "node_type": d.get("node_type"),
            "phi": phi.get(n),
            "in_degree": D.in_degree(n),
            "out_degree": D.out_degree(n),
            "geometry": geom
        })
    gdf_nodes = gpd.GeoDataFrame(node_rows, geometry="geometry", crs=crs)

    edge_rows = []
    for u, v in D.edges():
        nu, nv = D.nodes[u], D.nodes[v]
        x1, y1 = nu.get("x"), nu.get("y")
        x2, y2 = nv.get("x"), nv.get("y")
        geom = LineString([(x1, y1), (x2, y2)]) if None not in (x1, y1, x2, y2) else None
        edge_rows.append({
            "u": u, "v": v,
            "delta_phi": D[u][v].get("delta_phi"),
            "is_equal_level": D[u][v].get("is_equal_level"),
            "geometry": geom
        })
    gdf_edges = gpd.GeoDataFrame(edge_rows, geometry="geometry", crs=crs)

    nodes_gpkg = os.path.join(outdir, f"river_nodes{suffix}.gpkg")
    edges_gpkg = os.path.join(outdir, f"river_edges{suffix}.gpkg")
    if os.path.exists(nodes_gpkg): os.remove(nodes_gpkg)
    if os.path.exists(edges_gpkg): os.remove(edges_gpkg)
    gdf_nodes.to_file(nodes_gpkg, layer="nodes", driver="GPKG")
    gdf_edges.to_file(edges_gpkg, layer="edges", driver="GPKG")

    if write_csv and suffix == "":
        gdf_nodes.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_nodes.csv"), index=False)
        gdf_edges.drop(columns=["geometry"]).to_csv(os.path.join(outdir, "river_edges.csv"), index=False)
    return nodes_gpkg, edges_gpkg

def save_pickle(D: nx.DiGraph, outdir: str) -> str:
    p = os.path.join(outdir, "river_directed_graph.pkl")
    with open(p, "wb") as f:
        pickle.dump(D, f, pickle.HIGHEST_PROTOCOL)
    return p

def save_summary(D: nx.DiGraph, phi: Dict[Any, float], outdir: str) -> str:
    df = pd.DataFrame({
        "metric": ["nodes", "directed_edges", "bifurcation_nodes", "cycles", "equal_level_edges"],
        "value": [
            D.number_of_nodes(),
            D.number_of_edges(),
            sum(1 for n in D if D.out_degree(n) > 1),
            0 if valid(D) else 1,
            sum(1 for e in D.edges() if D.edges[e].get("is_equal_level", False)),
        ],
    })
    p = os.path.join(outdir, "river_summary.csv")
    df.to_csv(p, index=False)
    return p

def _cycle_as_lists(D: nx.DiGraph):
    try:
        cyc = nx.find_cycle(D, orientation="original")
    except nx.NetworkXNoCycle:
        return [], []
    nodes = [cyc[0][0]] + [e[1] for e in cyc]
    edges = [(e[0], e[1]) for e in cyc]
    return nodes, edges

def debug_dump_cycle_and_rules(D: nx.DiGraph, outdir: str, tag="final_cycle"):
    os.makedirs(outdir, exist_ok=True)
    # cycle dump
    cnodes, cedges = _cycle_as_lists(D)
    if cnodes:
        pd.DataFrame([_node_sig(D, n) for n in cnodes]).to_csv(
            os.path.join(outdir, f"{tag}_nodes.csv"), index=False
        )
        pd.DataFrame([{"u": u, "v": v} for u, v in cedges]).to_csv(
            os.path.join(outdir, f"{tag}_edges.csv"), index=False
        )
    # hard-rule violators
    bad = []
    for n in D:
        if not hard_node_rule_ok(D, n):
            bad.append(_node_sig(D, n))
    if bad:
        pd.DataFrame(bad).to_csv(
            os.path.join(outdir, f"{tag}_hard_rule_violators.csv"), index=False
        )

def plot_diagnostics(gdf_nodes: gpd.GeoDataFrame, gdf_edges: gpd.GeoDataFrame, outdir: str) -> str:
    png_path = os.path.join(outdir, "river_diagnostics.png")
    plt.figure(figsize=(10, 10))
    for line in gdf_edges.dropna(subset=["geometry"]).geometry:
        x, y = line.xy
        plt.plot(x, y)
    nodes_plot = gdf_nodes.dropna(subset=["geometry"])
    plt.scatter(nodes_plot.geometry.x, nodes_plot.geometry.y, s=10)
    plt.title("Directed River Network (upstream φ high → downstream φ low)")
    plt.xlabel("X"); plt.ylabel("Y")
    plt.savefig(png_path, dpi=160, bbox_inches="tight"); plt.close()
    return png_path

def dump_final_state_csvs(D: nx.DiGraph, outdir: str, tag="final_state"):
    os.makedirs(outdir, exist_ok=True)
    nodes = []
    for n, d in D.nodes(data=True):
        nodes.append({
            "node_id": n,
            "node_type": d.get("node_type"),
            "in_degree": D.in_degree(n),
            "out_degree": D.out_degree(n),
        })
    pd.DataFrame(nodes).to_csv(os.path.join(outdir, f"{tag}_nodes.csv"), index=False)
    pd.DataFrame([{"u": u, "v": v} for u, v in D.edges()]).to_csv(
        os.path.join(outdir, f"{tag}_edges.csv"), index=False
    )

def dump_final_state_gpkg(D: nx.DiGraph, outdir: str, crs="EPSG:4326", tag="final_state"):
    # requires x,y on nodes to build geometries
    node_rows, edge_rows = [], []
    for n, d in D.nodes(data=True):
        node_rows.append({
            "node_id": n,
            "node_type": d.get("node_type"),
            "in_degree": D.in_degree(n),
            "out_degree": D.out_degree(n),
            "geometry": Point(d.get("x"), d.get("y")) if (d.get("x") is not None and d.get("y") is not None) else None
        })
    gdf_nodes = gpd.GeoDataFrame(node_rows, geometry="geometry", crs=crs)

    for u, v in D.edges():
        nu, nv = D.nodes[u], D.nodes[v]
        geom = LineString([(nu.get("x"), nu.get("y")), (nv.get("x"), nv.get("y"))]) if None not in (nu.get("x"), nu.get("y"), nv.get("x"), nv.get("y")) else None
        edge_rows.append({"u": u, "v": v, "geometry": geom})
    gdf_edges = gpd.GeoDataFrame(edge_rows, geometry="geometry", crs=crs)

    nodes_path = os.path.join(outdir, f"{tag}_nodes.gpkg")
    edges_path = os.path.join(outdir, f"{tag}_edges.gpkg")
    if os.path.exists(nodes_path): os.remove(nodes_path)
    if os.path.exists(edges_path): os.remove(edges_path)
    gdf_nodes.to_file(nodes_path, layer="nodes", driver="GPKG")
    gdf_edges.to_file(edges_path, layer="edges", driver="GPKG")
    return nodes_path, edges_path


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="C1 STRICT: directed river DAG (no deletions), φ-weighted orientation, reliable enforcement (R-stickiness) + final hydrology repair.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--crs", default="EPSG:4326")
    ap.add_argument("--write_csv", action="store_true")
    ap.add_argument("--plateau_tol", type=float, default=1e-6, help="Tolerance for φ equality in plateau SCCs")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load undirected G (Graph, not MultiGraph)
    with open(args.input, "rb") as f:
        G = pickle.load(f)
    if not isinstance(G, nx.Graph):
        raise TypeError("Input pickle must be a NetworkX Graph (undirected).")

    outlets = {n for n, d in G.nodes(data=True) if d.get("node_type") == "Outlet"}
    if not outlets:
        raise ValueError("No nodes labeled 'Outlet' found.")

    # Stage 0: φ + orientation, cycle breaking (no deletions)
    phi = compute_phi(G, outlets)
    D = orient_all(G, phi)
    break_cycles_cyclewise(G, D, phi)
    break_fully_locked_cycles(G, D, phi)
    resolve_plateau_sccs(G, D, phi, tol=args.plateau_tol)

    # Enforce hard rules + junction invariant (pre-snapshot)
    fix_hard_rules(D, phi)
    rep = enforce_junction_bidirectionality(G, D, phi)
    # Hop-only snapshot (after cycle fixes so it’s meaningful)
    phi = compute_phi(G, outlets)
    add_phi_attrs(D, phi)
    nodes_gpkg_hop, edges_gpkg_hop = save_geopackages(D, phi, args.outdir, crs=args.crs, write_csv=False, suffix="_hop_only")
    print(f"[snapshot] hop_only written: {nodes_gpkg_hop}, {edges_gpkg_hop}")

    # Enforce reliable directions (R only), then cycle cleanup again
    conflicts_r = enforce_R(G, D, phi)

    phi = compute_phi(G, outlets)
    break_cycles_cyclewise(G, D, phi)
    break_fully_locked_cycles(G, D, phi)
    resolve_plateau_sccs(G, D, phi, tol=args.plateau_tol)
    # restore R if safe (avoid the a→b turned into b→a scenario)
    restore_R_if_safe(G, D)
    fix_hard_rules(D, phi)
    rep = enforce_junction_bidirectionality(G, D, phi)

    # Final tidy (belt & suspenders)
    phi = compute_phi(G, outlets)
    break_cycles_cyclewise(G, D, phi)
    break_fully_locked_cycles(G, D, phi)
    resolve_plateau_sccs(G, D, phi, tol=args.plateau_tol)
    restore_R_if_safe(G, D)
    fix_hard_rules(D, phi)
    rep = enforce_junction_bidirectionality(G, D, phi)

    # FINAL: hydrology degree repair (allow R flips if needed, DAG-safe)
    phi = compute_phi(G, outlets)
    final_hydrology_repair(G, D, phi, max_passes=10)

    # FINAL VALIDATION — DAG
    if not valid(D):
        print("ERROR: Graph is not acyclic at end — dumping cycle and violators.")
        debug_dump_cycle_and_rules(D, args.outdir, tag="final_cycle")
        dump_final_state_csvs(D, args.outdir, tag="final_state")
        try:
            dump_final_state_gpkg(D, args.outdir, crs=args.crs, tag="final_state")
            print("Wrote final_state_nodes.gpkg / final_state_edges.gpkg (this is the state that failed).")
        except Exception as e:
            print(f"Note: could not write final_state_* GPKG: {e}")
        raise RuntimeError("Not acyclic at end (see final_cycle_* and final_state_* dumps).")

    # FINAL VALIDATION — C1 strict
    bad = [n for n in D if not hard_node_rule_ok(D, n)]
    if bad:
        debug_dump_cycle_and_rules(D, args.outdir, tag="final_cycle")
        pd.DataFrame([_node_sig(D, n) for n in bad]).to_csv(
            os.path.join(args.outdir, "final_hard_rule_violations.csv"), index=False
        )
        raise RuntimeError("C1 strict: Node hard-rule violations remain (see CSV dumps).")

    # Exports
    phi = compute_phi(G, outlets)
    add_phi_attrs(D, phi)
    nodes_gpkg, edges_gpkg = save_geopackages(D, phi, args.outdir, crs=args.crs, write_csv=args.write_csv)
    pkl_path = save_pickle(D, args.outdir)
    summary_csv = save_summary(D, phi, args.outdir)

    # Diagnostics PNG (re-read to ensure layers exist)
    nodes_df = gpd.read_file(nodes_gpkg, layer="nodes")
    edges_df = gpd.read_file(edges_gpkg, layer="edges")
    png_path = plot_diagnostics(nodes_df, edges_df, args.outdir)

    # Conflicts CSV (R edges we could not enforce)
    if conflicts_r:
        conflicts_csv = os.path.join(args.outdir, "river_conflicts.csv")
        pd.DataFrame(conflicts_r).to_csv(conflicts_csv, index=False)
        print(f"WARNING: {len(conflicts_r)} reliable edges could not be enforced. See {conflicts_csv}")

    # Console summary
    print("\n=== Directed River Network: Summary (C1 STRICT) ===")
    print(pd.read_csv(summary_csv).to_string(index=False))
    print("\nOutputs:")
    print(" - Snapshot (hop_only):", nodes_gpkg_hop, edges_gpkg_hop)
    print(" - Directed DAG pickle:", os.path.abspath(pkl_path))
    print(" - Nodes GPKG:", os.path.abspath(nodes_gpkg))
    print(" - Edges GPKG:", os.path.abspath(edges_gpkg))
    print(" - Diagnostics PNG:", os.path.abspath(png_path))
    print(" - Metrics CSV:", os.path.abspath(summary_csv))
    if conflicts_r:
        print(" - Conflicts CSV:", os.path.abspath(os.path.join(args.outdir, "river_conflicts.csv")))

if __name__ == "__main__":
    main()

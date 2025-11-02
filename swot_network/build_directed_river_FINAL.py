#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_directed_river_C1_v2.py
(STRICT — NO EDGE DELETION)
Final output must satisfy ALL:
  • Graph is a DAG
  • Head_water: in==0, out>=1
  • Outlet   : in>=1, out==0
  • Junction : in>=1, out>=1

Differences from v1:
  • SCC breaker upgraded: allows temporary Junction violations ONLY inside SCC unbraiding
  • SCC breaker checks effect: must reduce SCC size → else rollback
  • Hard rules still respected for Headwater & Outlet (no violations even temporarily)
  • hop_only export fixed to never be empty
"""

import argparse, os, pickle
from typing import Any, Dict, List, Set, Tuple, Optional
import networkx as nx
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
import matplotlib.pyplot as plt
import math

### ─────────────────────────────────────────────────────────
###  Utility helpers
### ─────────────────────────────────────────────────────────

def ntype(D,n): return D.nodes[n].get("node_type")
def is_head(D,n): return ntype(D,n)=="Head_water"
def is_out(D,n): return ntype(D,n)=="Outlet"
def is_junc(D,n): return ntype(D,n)=="Junction"
def valid(D): return nx.is_directed_acyclic_graph(D)

def hard_node_rule_ok(D,n):
    if is_head(D,n): return D.in_degree(n)==0 and D.out_degree(n)>=1
    if is_out(D,n): return D.in_degree(n)>=1 and D.out_degree(n)==0
    if is_junc(D,n): return D.in_degree(n)>=1 and D.out_degree(n)>=1
    return True

def any_hard_violation(D):
    for n in D:
        if not hard_node_rule_ok(D,n):
            return True
    return False

def would_break_headwater_outlet(D,src,dst):
    # flipping src->dst to dst->src:
    # new: dst -> src
    if is_head(D,src): return True  # INTO headwater forbidden
    if is_out(D,dst): return True   # OUT_OF outlet forbidden
    return False

### ─────────────────────────────────────────────────────────
### Orientation + φ
### ─────────────────────────────────────────────────────────

def compute_phi(G, outlets, attr="distance"):
    for u,v,d in G.edges(data=True):
        if not isinstance(d.get(attr), (int,float)):
            raise ValueError("Bad distance")
    dlen = nx.multi_source_dijkstra_path_length(G,list(outlets),weight=attr)
    return {n:dlen.get(n,None) for n in G.nodes()}

def orient_all(G, phi):
    INF=float('inf')
    D=nx.DiGraph()
    D.add_nodes_from(G.nodes(data=True))
    for u,v in G.edges():
        du = phi[u] if phi[u] is not None else INF
        dv = phi[v] if phi[v] is not None else INF
        if du<dv: D.add_edge(v,u)
        elif dv<du: D.add_edge(u,v)
        else: D.add_edge(*( (u,v) if str(u)<str(v) else (v,u) ))
    return D

### ─────────────────────────────────────────────────────────
### Safe & forced flips
### ─────────────────────────────────────────────────────────

def safe_flip(D,src,dst):
    if not D.has_edge(src,dst): return False
    if would_break_headwater_outlet(D,src,dst): return False
    # test cycle-safe classic
    D.remove_edge(src,dst)
    if nx.has_path(D,src,dst):
        D.add_edge(src,dst)
        return False
    D.add_edge(dst,src)
    return True

def forced_flip(D,src,dst):
    """Force flip inside SCC ignoring cycle test, BUT still no headwater/outlet violation."""
    if not D.has_edge(src,dst): return False
    if would_break_headwater_outlet(D,src,dst): return False
    D.remove_edge(src,dst)
    D.add_edge(dst,src)
    return True

### ─────────────────────────────────────────────────────────
### SCC Breaker v2
### ─────────────────────────────────────────────────────────

def break_SCC_v2(D, phi, max_rounds=600):
    """Break cycles by flipping edges inside SCCs, allowing
    TEMPORARY junction violations, but NO permanent head/out violations.
    Must reduce SCC size each time, otherwise rollback."""
    total=0
    rnd=0
    while rnd<max_rounds:
        rnd+=1
        sccs=[set(c) for c in nx.strongly_connected_components(D) if len(c)>1]
        if not sccs: break
        changed=False

        for comp in sccs:
            # pick best edge to flip by |Δφ|
            cands=[]
            for u in comp:
                for v in D.successors(u):
                    if v not in comp: continue
                    if would_break_headwater_outlet(D,u,v): continue
                    du,dv=phi.get(u,0.0),phi.get(v,0.0)
                    score=(abs((du or 0)-(dv or 0)),str(u),str(v))
                    cands.append((score,u,v))
            if not cands: continue
            cands.sort(key=lambda t:t[0])
            _,u,v=cands[0]

            # attempt forced flip with rollback safety
            old_edges=list(D.edges())
            if forced_flip(D,u,v):
                # must reduce SCC size
                if len(max(nx.strongly_connected_components(D), key=len)) < len(comp):
                    changed=True; total+=1
                else:
                    # rollback
                    D.clear()
                    D.add_nodes_from((n,d) for n,d in D._node.items())
                    for a,b in old_edges: D.add_edge(a,b)

        if not changed: break
    print(f"[SCC_v2] rounds={rnd}, flips={total}")
    return total

### ─────────────────────────────────────────────────────────
### Hard rules fixer
### ─────────────────────────────────────────────────────────

def fix_hard_rules(D,phi):
    """Fix all headwater/outlet edges by flips only."""
    changed=True; total=0
    while changed:
        changed=False
        for u,v in list(D.edges()):
            if is_out(D,u) and D.has_edge(u,v):
                if safe_flip(D,u,v) or forced_flip(D,u,v):
                    changed=True; total+=1
            if is_head(D,v) and D.has_edge(u,v):
                if safe_flip(D,u,v) or forced_flip(D,u,v):
                    changed=True; total+=1
    print(f"[hard_rules] total_fixes={total}")


import itertools

def break_cycles_cyclewise(D: nx.DiGraph, phi: Dict[Any, float], max_iters=5000) -> int:
    """
    Break cycles by handling one simple cycle at a time:
      1) For any Outlet on the cycle, force both incident cycle edges to point -> Outlet.
      2) For any Head_water on the cycle, force both incident cycle edges to point Head_water -> neighbor.
      3) Flip exactly one remaining Junction->Junction cycle edge (min |Δφ|).
    All flips are done WITHOUT cycle checks but NEVER create Outlet->* or *->Head_water.
    Returns the total number of flips performed.
    """
    total_flips = 0
    iters = 0

    def _force_edge_dir(u, v) -> bool:
        """Force the direction of edge (u,v) to the legal one if it is illegal."""
        # legal directions:
        # - into Outlet: * -> Outlet
        # - from Head_water: Head_water -> *
        if is_out(D, u) and D.has_edge(u, v):
            # want v -> u
            if would_break_headwater_outlet(D, u, v):  # flipping u->v to v->u is fine (new is v->Outlet)
                return False
            D.remove_edge(u, v); D.add_edge(v, u); return True
        if is_out(D, v) and D.has_edge(v, u):
            if would_break_headwater_outlet(D, v, u):
                return False
            D.remove_edge(v, u); D.add_edge(u, v); return True
        if is_head(D, v) and D.has_edge(u, v):
            # want v -> u (Head_water -> neighbor)
            if would_break_headwater_outlet(D, u, v):  # flipping u->v to v->u yields Head->*
                return False
            D.remove_edge(u, v); D.add_edge(v, u); return True
        if is_head(D, u) and D.has_edge(v, u):
            if would_break_headwater_outlet(D, v, u):
                return False
            D.remove_edge(v, u); D.add_edge(u, v); return True
        return False

    while iters < max_iters:
        iters += 1
        # quick exit if already DAG
        try:
            cyc_edges = nx.find_cycle(D, orientation='original')
        except nx.NetworkXNoCycle:
            break

        # Extract the cycle as node sequence
        cyc_nodes = [cyc_edges[0][0]] + [e[1] for e in cyc_edges]
        # Step 1 & 2: fix Outlet/Headwater incidence along the cycle
        changed = True
        while changed:
            changed = False
            for (a, b) in zip(cyc_nodes, cyc_nodes[1:]):
                # enforce legal incidence on this cycle edge pair
                # (we check both orientations present on the cycle)
                if _force_edge_dir(a, b):
                    total_flips += 1; changed = True
                if _force_edge_dir(b, a):
                    total_flips += 1; changed = True

        # Step 3: break the remaining purely-junction cycle by flipping one J->J edge
        # Choose the edge with smallest |Δφ|
        jj_cands = []
        for (a, b) in zip(cyc_nodes, cyc_nodes[1:]):
            if not D.has_edge(a, b):  # direction may have been adjusted
                continue
            if is_out(D, a) or is_head(D, b):
                # These should already be legal and we don't flip them here
                continue
            if is_junc(D, a) and is_junc(D, b):
                da, db = phi.get(a, 0.0), phi.get(b, 0.0)
                jj_cands.append((abs((da or 0.0) - (db or 0.0)), str(a), str(b), a, b))

        if not jj_cands:
            # If no junction-junction candidate remains on this cycle, advance to next cycle
            # (Cycle might already be broken by head/out adjustments.)
            continue

        jj_cands.sort(key=lambda t: (t[0], t[1], t[2]))
        _, _, _, u, v = jj_cands[0]

        # Flip u->v to v->u (forced, but still legal wrt head/out)
        if not would_break_headwater_outlet(D, u, v):
            D.remove_edge(u, v); D.add_edge(v, u)
            total_flips += 1
        else:
            # If even the best J->J edge would “become illegal” by our definition, move on; try the next cycle
            # (Very rare under hydrologic labeling)
            pass

        # Continue; we'll find another cycle (if any) on next iteration
    print(f"[cyclewise] iters={iters}, flips={total_flips}")
    return total_flips



### ─────────────────────────────────────────────────────────
### Reliable enforcement
### ─────────────────────────────────────────────────────────

def enforce_R(G,D,phi):
    conflicts=[]
    flipc=0; ok=0
    it=(G.edges(keys=True,data=True) if isinstance(G,nx.MultiGraph)
         else ((u,v,None,d) for u,v,d in G.edges(data=True)))
    for u,v,k,d in it:
        if d.get("confidence")!="R": continue
        up=d.get("upstream_node"); dn=d.get("downstream_node")
        if up not in D or dn not in D: continue
        if is_out(D,up) or is_head(D,dn):
            conflicts.append({"edge":f"{u}->{v}","reason":"hard_rule_target"})
            continue
        if D.has_edge(up,dn):
            ok+=1; continue
        if D.has_edge(dn,up):
            if safe_flip(D,dn,up) or forced_flip(D,dn,up):
                flipc+=1; continue
            conflicts.append({"edge":f"{u}->{v}","reason":"blocked"})
    print(f"[R] flips={flipc}, ok={ok}, conflicts={len(conflicts)}")
    return conflicts

### ─────────────────────────────────────────────────────────
### Export helpers
### ─────────────────────────────────────────────────────────

def add_phi(D,phi):
    nx.set_node_attributes(D,phi,"phi")
    for u,v in D.edges():
        du,dv=phi.get(u),phi.get(v)
        dp=None if du is None or dv is None else du-dv
        D[u][v]["delta_phi"]=dp

def save(D,phi,out,crs,write_csv,suffix=""):
    nodes=[{"node_id":n,
            "node_type":D.nodes[n].get("node_type"),
            "in":D.in_degree(n),"out":D.out_degree(n),
            "phi":phi.get(n),
            "geometry":Point(D.nodes[n]["x"],D.nodes[n]["y"])
            } for n in D]
    edges=[]
    for u,v in D.edges():
        nu,nv=D.nodes[u],D.nodes[v]
        edges.append({"u":u,"v":v,
                      "geometry":LineString([(nu["x"],nu["y"]),(nv["x"],nv["y"])])})
    gnodes=gpd.GeoDataFrame(nodes,geometry="geometry",crs=crs)
    gedges=gpd.GeoDataFrame(edges,geometry="geometry",crs=crs)

    ng=os.path.join(out,f"river_nodes{suffix}.gpkg")
    eg=os.path.join(out,f"river_edges{suffix}.gpkg")
    if os.path.exists(ng): os.remove(ng)
    if os.path.exists(eg): os.remove(eg)
    gnodes.to_file(ng,driver="GPKG")
    gedges.to_file(eg,driver="GPKG")
    if write_csv and suffix=="":
        gnodes.drop(columns=["geometry"]).to_csv(os.path.join(out,"river_nodes.csv"))
        gedges.drop(columns=["geometry"]).to_csv(os.path.join(out,"river_edges.csv"))
    return ng,eg

### ─────────────────────────────────────────────────────────
### Main
### ─────────────────────────────────────────────────────────

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--outdir",required=True)
    p.add_argument("--crs",default="EPSG:4326")
    p.add_argument("--write_csv",action="store_true")
    a=p.parse_args()

    os.makedirs(a.outdir,exist_ok=True)
    G=pickle.load(open(a.input,"rb"))
    outs={n for n,d in G.nodes(data=True) if d.get("node_type")=="Outlet"}

    # Stage0
    phi=compute_phi(G,outs)
    D=orient_all(G,phi)
    # break_SCC_v2(D,phi)
    # 🔹 NEW: break simple cycles early (no edge removals)
    break_cycles_cyclewise(D, phi)

    save(D,phi,a.outdir,a.crs,a.write_csv,suffix="_hop_only")

    # Hard rules
    fix_hard_rules(D,phi)

    # Reliable
    conf_R=enforce_R(G,D,phi)

    # Final SCC cleanup + Junction repair
    phi=compute_phi(G,outs)
    # break_SCC_v2(D,phi)
    break_cycles_cyclewise(D, phi)
    fix_hard_rules(D,phi)

    # Validate C1
    if not valid(D): raise RuntimeError("Not acyclic at end")
    bad=[n for n in D if not hard_node_rule_ok(D,n)]
    if bad: raise RuntimeError(f"Hard rule violations remain: {bad[:10]}...")

    # Export final
    phi=compute_phi(G,outs)
    add_phi(D,phi)
    ng,eg=save(D,phi,a.outdir,a.crs,a.write_csv,"")
    pd.DataFrame({"metric":["nodes","edges"],
                  "value":[D.number_of_nodes(),D.number_of_edges()]}
                  ).to_csv(os.path.join(a.outdir,"river_summary.csv"),index=False)
    pickle.dump(D,open(os.path.join(a.outdir,"river_directed_graph.pkl"),"wb"))

    if conf_R:
        pd.DataFrame(conf_R).to_csv(os.path.join(a.outdir,"river_conflicts.csv"),index=False)
    print("✅ Success: C1 Strict Directed River Network built.")

if __name__=="__main__":
    main()

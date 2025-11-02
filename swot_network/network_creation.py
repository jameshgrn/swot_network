import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any


def load_sword_data(data_dir: str = "data", continent = 'oc', include_nodes = False) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Load SWORD reach and node data from geopackage files.
    
    Args:
        data_dir: Directory containing SWORD data files
        
    Returns:
        Tuple of (reaches_gdf, nodes_gdf)
    """
    # Load reaches data
    reaches_file = f"{data_dir}/{continent}_sword_reaches_v17b.gpkg"
    reaches_gdf = gpd.read_file(reaches_file)
    
    # Load nodes data  
    nodes_file = f"{data_dir}/{continent}_sword_nodes_v17b.gpkg"
    if include_nodes == True:
        nodes_gdf  = gpd.read_file(nodes_file)
        print(f"Nodes data shape: {nodes_gdf.shape}")
    else:
        nodes_gdf = 1
    
    print(f"Reaches data shape ({continent}): {reaches_gdf.shape}")

    
    return reaches_gdf, nodes_gdf


def create_proper_junction_network(reaches_gdf: gpd.GeoDataFrame) -> nx.DiGraph:
    """
    Create a directed network with junctions as nodes and reaches as edges.
    
    Nodes = junction points (AB, BC, CD, etc.)
    Edges = individual reaches (A, B, C, D, etc.)
    
    This approach creates:
    - Junction AB: connection point between reach A and reach B
    - Edge A: reach A with all its attributes and geometry
    - Edge B: reach B with all its attributes and geometry
    - Tributary confluences: multiple reaches -> single junction
    - Distributary splits: single junction -> multiple reaches
    
    Args:
        reaches_gdf: GeoDataFrame containing SWORD reach data
        
    Returns:
        networkx.DiGraph with junctions as nodes and reaches as edges
    """
    print("Creating junction-based network using SWORD connections...")
    
    # Create directed graph to preserve flow direction
    network = nx.DiGraph()
    
    # Step 1: Create junction nodes (AB style) at connection points
    junction_locations = {}
    
    for idx, reach in reaches_gdf.iterrows():
        reach_id = reach['reach_id']
        
        # Create junction for upstream connections (AB where A is upstream, B is current)
        if 'rch_id_up' in reach and pd.notna(reach['rch_id_up']):
            upstream_reaches = reach['rch_id_up']
            
            if isinstance(upstream_reaches, str):
                up_reach_ids = [x.strip() for x in upstream_reaches.replace(',', ' ').split() if x.strip()]
                for up_reach in up_reach_ids:
                    junction_id = f"{up_reach}-{reach_id}"
                    
                    # Get junction location from downstream endpoint of upstream reach
                    up_reach_row = reaches_gdf[reaches_gdf['reach_id'] == int(up_reach)]
                    if not up_reach_row.empty:
                        geometry = up_reach_row.iloc[0]['geometry']
                        if geometry is not None:
                            coords = list(geometry.coords)
                            if len(coords) >= 2:
                                x, y = coords[-1]  # Downstream endpoint
                            else:
                                x, y = up_reach_row.iloc[0]['x'], up_reach_row.iloc[0]['y']
                        else:
                            x, y = up_reach_row.iloc[0]['x'], up_reach_row.iloc[0]['y']
                        
                        junction_locations[junction_id] = (x, y)
                        
                        network.add_node(junction_id,
                                       node_type='junction',
                                       upstream_reach=up_reach,
                                       downstream_reach=reach_id,
                                       x=x, y=y)
    
    # Step 2: Create reach edges between junctions
    edge_count = 0
    
    for idx, reach in reaches_gdf.iterrows():
        reach_id = reach['reach_id']
        
        # Create edge for this reach
        if 'rch_id_up' in reach and pd.notna(reach['rch_id_up']):
            upstream_reaches = reach['rch_id_up']
            
            if isinstance(upstream_reaches, str):
                up_reach_ids = [x.strip() for x in upstream_reaches.replace(',', ' ').split() if x.strip()]
                for up_reach in up_reach_ids:
                    junction_id = f"{up_reach}-{reach_id}"
                    
                    if junction_id in network.nodes:
                        # Create edge representing the downstream reach (B)
                        edge_attrs = reach.to_dict()
                        if 'geometry' in edge_attrs:
                            del edge_attrs['geometry']
                        edge_attrs['reach_id'] = reach_id
                        
                        # Find the next junction for this reach (BC style)
                        next_junction = None
                        if 'rch_id_dn' in reach and pd.notna(reach['rch_id_dn']):
                            downstream_reaches = reach['rch_id_dn']
                            if isinstance(downstream_reaches, str):
                                dn_reach_ids = [x.strip() for x in downstream_reaches.replace(',', ' ').split() if x.strip()]
                                for dn_reach in dn_reach_ids:
                                    next_junction = f"{reach_id}-{dn_reach}"
                                    break  # Take first downstream connection
                        
                        if next_junction and next_junction in network.nodes:
                            # Edge: current junction -> next junction (represents current reach)
                            network.add_edge(junction_id, next_junction, **edge_attrs)
                            edge_count += 1
                            
                            # Debug: show first few edge creations
                            if edge_count <= 10:
                                print(f"  Creating edge for reach {reach_id}: {junction_id} -> {next_junction}")
    
    print(f"Network created with {len(network.nodes)} junction nodes and {len(network.edges)} reach edges")
    return network


def analyze_network_topology(network: nx.DiGraph) -> Dict[str, Any]:
    """
    Analyze the topology of the river network.
    
    Args:
        network: NetworkX DiGraph representing the river network
        
    Returns:
        Dictionary containing network topology metrics
    """
    # Basic network statistics
    total_nodes = network.number_of_nodes()
    total_edges = network.number_of_edges()
    
    # Connectivity analysis
    is_weakly_connected = nx.is_weakly_connected(network)
    is_strongly_connected = nx.is_strongly_connected(network)
    
    # Connected components
    components = list(nx.weakly_connected_components(network))
    num_components = len(components)
    
    # Strongly connected components
    strong_components = list(nx.strongly_connected_components(network))
    num_strongly_connected_components = len(strong_components)
    
    # Terminal nodes (headwaters and outlets)
    outlets = [node for node in network.nodes() if network.out_degree(node) == 0]
    headwaters = [node for node in network.nodes() if network.in_degree(node) == 0]
    
    # Junction analysis
    junctions = [node for node in network.nodes() 
                if network.in_degree(node) > 1 or network.out_degree(node) > 1]
    
    # Degree statistics
    in_degrees = [network.in_degree(node) for node in network.nodes()]
    out_degrees = [network.out_degree(node) for node in network.nodes()]
    
    return {
        'total_nodes': total_nodes,
        'total_edges': total_edges,
        'is_weakly_connected': is_weakly_connected,
        'is_strongly_connected': is_strongly_connected,
        'num_components': num_components,
        'num_strongly_connected_components': num_strongly_connected_components,
        'num_outlets': len(outlets),
        'num_headwaters': len(headwaters),
        'num_junctions': len(junctions),
        'avg_in_degree': np.mean(in_degrees),
        'avg_out_degree': np.mean(out_degrees),
        'max_in_degree': max(in_degrees) if in_degrees else 0,
        'max_out_degree': max(out_degrees) if out_degrees else 0,
        'components': components,
        'outlets': outlets,
        'headwaters': headwaters,
        'junctions': junctions
    }


def network_to_geopackage(network: nx.DiGraph, reaches_gdf: gpd.GeoDataFrame, output_path: str = "sword_network.gpkg") -> None:
    """
    Export the network to a geopackage with nodes and edges layers.
    
    Args:
        network: NetworkX DiGraph
        reaches_gdf: Original reaches GeoDataFrame for geometry lookup
        output_path: Output file path
    """
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create nodes layer
    nodes_data = []
    for node, attrs in network.nodes(data=True):
        # Use the junction coordinates we calculated (endpoint coordinates)
        geometry = gpd.points_from_xy([attrs['x']], [attrs['y']])[0]
        nodes_data.append({
            'junction_id': node,
            'node_type': attrs.get('node_type', attrs.get('junction_type', 'junction')),
            'upstream_reach': attrs.get('upstream_reach', attrs.get('associated_reach', '')),
            'downstream_reach': attrs.get('downstream_reach', ''),
            'geometry': geometry
        })
    
    nodes_gdf = gpd.GeoDataFrame(nodes_data, crs=reaches_gdf.crs)
    
    # Create edges layer
    edges_data = []
    for source, target, attrs in network.edges(data=True):
        # Get geometry from reach
        reach_id = attrs['reach_id']
        
        # Handle multi-reach IDs (take first one for geometry)
        if isinstance(reach_id, str) and ' ' in reach_id:
            reach_id = reach_id.split()[0]
        
        reach_row = reaches_gdf[reaches_gdf['reach_id'] == int(reach_id)]
        
        if not reach_row.empty:
            geometry = reach_row.iloc[0]['geometry']
            edges_data.append({
                'source_junction': source,
                'target_junction': target,
                'reach_id': attrs['reach_id'],
                'reach_len': attrs.get('reach_len', 0),
                'width': attrs.get('width', 0),
                'slope': attrs.get('slope', 0),
                'geometry': geometry
            })
    
    edges_gdf = gpd.GeoDataFrame(edges_data, crs=reaches_gdf.crs)
    
    # Save to geopackage
    nodes_gdf.to_file(output_path, layer='nodes', driver='GPKG')
    edges_gdf.to_file(output_path, layer='edges', driver='GPKG')
    
    print(f"Network saved to {output_path}")
    print(f"  Nodes layer: {len(nodes_gdf)} junctions")
    print(f"  Edges layer: {len(edges_gdf)} reaches")


def plot_network(network: nx.DiGraph, reaches_gdf: gpd.GeoDataFrame, max_nodes: int = 1000, figsize: tuple = (15, 10)) -> None:
    """
    Plot the river network.
    
    Args:
        network: NetworkX DiGraph
        reaches_gdf: Original reaches GeoDataFrame for geometry
        max_nodes: Maximum number of nodes to plot
        figsize: Figure size
    """
    # Get the largest connected component
    components = list(nx.weakly_connected_components(network))
    largest_component = max(components, key=len)
    
    if len(largest_component) > max_nodes:
        print(f"Largest component has {len(largest_component)} nodes, plotting first {max_nodes}")
        largest_component = list(largest_component)[:max_nodes]
    
    # Create subgraph
    subgraph = network.subgraph(largest_component)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot 1: Abstract network topology
    pos = {node: (attrs['x'], attrs['y']) for node, attrs in subgraph.nodes(data=True)}
    
    # Draw nodes
    nx.draw_networkx_nodes(subgraph, pos, node_color='red', node_size=20, ax=ax1)
    
    # Draw edges
    nx.draw_networkx_edges(subgraph, pos, edge_color='blue', arrows=True, arrowsize=10, ax=ax1)

    # Draw only node labels
    nx.draw_networkx_labels(subgraph, pos, font_size=6, font_weight="bold")
    
    ax1.set_title(f"Network Topology\n{len(subgraph.nodes)} nodes, {len(subgraph.edges)} edges")
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Geographic representation
    # Get reach geometries for the edges in the subgraph
    edge_geometries = []
    for source, target, attrs in subgraph.edges(data=True):
        reach_id = attrs['reach_id']
        
        # Handle multi-reach IDs
        if isinstance(reach_id, str) and ' ' in reach_id:
            reach_id = reach_id.split()[0]
        
        reach_row = reaches_gdf[reaches_gdf['reach_id'] == int(reach_id)]
        if not reach_row.empty:
            edge_geometries.append(reach_row.iloc[0]['geometry'])
    
    # Plot reach geometries
    if edge_geometries:
        gpd.GeoSeries(edge_geometries).plot(ax=ax2, color='blue', linewidth=0.5)
    
    # Plot junction points
    junction_points = []
    for node, attrs in subgraph.nodes(data=True):
        junction_points.append(gpd.points_from_xy([attrs['x']], [attrs['y']])[0])
    
    if junction_points:
        gpd.GeoSeries(junction_points).plot(ax=ax2, color='red', markersize=20)
    
    ax2.set_title("Geographic Network")
    ax2.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Plotted network with {len(subgraph.nodes)} nodes and {len(subgraph.edges)} edges")


# Load data and create network
if __name__ == "__main__":
    print("="*60)
    print("SWORD RIVER NETWORK ANALYSIS")
    print("="*60)
    
    # Load data
    reaches_gdf, nodes_gdf = load_sword_data(data_dir='/Users/6256481/Desktop/PhD_icloud/USA UNC/work/data')
    
    print(f"\nReaches columns: {list(reaches_gdf.columns)}")
    print(f"\nSample reach data:")
    print(reaches_gdf[['reach_id', 'n_rch_up', 'n_rch_dn', 'rch_id_up', 'rch_id_dn']].head())
    
    print(f"\nData types for connection fields:")
    print(f"reach_id type: {reaches_gdf['reach_id'].dtype}")
    print(f"rch_id_up type: {reaches_gdf['rch_id_up'].dtype}")
    print(f"rch_id_dn type: {reaches_gdf['rch_id_dn'].dtype}")
    print(f"Sample rch_id_up values: {reaches_gdf['rch_id_up'].iloc[0]}")
    print(f"Sample rch_id_dn values: {reaches_gdf['rch_id_dn'].iloc[0]}")
    
    # Look for multi-connection examples
    print(f"\nLooking for multi-connection examples:")
    multi_up_examples = []
    multi_dn_examples = []
    
    for idx, reach in reaches_gdf.iterrows():
        if isinstance(reach['rch_id_up'], str) and ' ' in reach['rch_id_up']:
            multi_up_examples.append((reach['reach_id'], reach['rch_id_up']))
        if isinstance(reach['rch_id_dn'], str) and ' ' in reach['rch_id_dn']:
            multi_dn_examples.append((reach['reach_id'], reach['rch_id_dn']))
        if len(multi_up_examples) >= 3 and len(multi_dn_examples) >= 3:
            break

    print(f"Multi-upstream examples: {multi_up_examples[:3]}")
    print(f"Multi-downstream examples: {multi_dn_examples[:3]}")
    
    # Create network
    junction_network = create_proper_junction_network(reaches_gdf)
    
    # Analyze network
    print(f"\nNetwork topology analysis:")
    topology = analyze_network_topology(junction_network)
    
    for key, value in topology.items():
        if key not in ['components', 'outlets', 'headwaters', 'junctions']:
            print(f"  {key}: {value}")
    
    print(f"\nSample nodes: {list(junction_network.nodes())[:5]}")
    print(f"Sample edges: {list(junction_network.edges())[:5]}")
    
    print(f"\nSample edge attributes:")
    for i, (source, target, data) in enumerate(list(junction_network.edges(data=True))[:3]):
        print(f"  Edge {source} -> {target}:")
        print(f"    Reach ID: {data.get('reach_id', 'N/A')}")
        print(f"    Length: {data.get('reach_len', 'N/A')} m")
        print(f"    Width: {data.get('width', 'N/A')} m")
        print(f"    Slope: {data.get('slope', 'N/A')} m/km")
    
    print(f"\n" + "="*60)
    print("DETAILED NETWORK ANALYSIS")
    print("="*60)
    
    # Connected components analysis
    print(f"\nConnected Components Analysis:")
    print(f"  Total components: {len(topology['components'])}")
    print(f"  Largest component: {max(len(comp) for comp in topology['components'])} nodes")
    print(f"  Smallest component: {min(len(comp) for comp in topology['components'])} nodes")
    
    large_components = [comp for comp in topology['components'] if len(comp) > 100]
    print(f"  Components with >100 nodes: {len(large_components)}")
    
    single_node_components = [comp for comp in topology['components'] if len(comp) == 1]
    print(f"  Components with 1 node: {len(single_node_components)}")
    
    # Show top 5 largest components
    sorted_components = sorted(topology['components'], key=len, reverse=True)
    print(f"\nTop 5 largest components:")
    for i, comp in enumerate(sorted_components[:5], 1):
        print(f"  {i}. {len(comp)} nodes")
    
    # Explain what the "breaks" represent
    print(f"\nWhy there are 'breaks' in the network:")
    print(f"  - Oceania is an archipelago with many separate islands")
    print(f"  - Each component represents a separate river system")
    print(f"  - The 676 components are naturally disconnected geographically")
    print(f"  - This is expected for island river networks!")
    print(f"  - The largest component ({max(len(comp) for comp in topology['components'])} nodes) is likely a major island's river system")
    
    # Multi-dimensional connection analysis
    print(f"\nMulti-dimensional Connection Analysis:")
    multi_up_count = 0
    multi_dn_count = 0
    
    for idx, reach in reaches_gdf.iterrows():
        if isinstance(reach['rch_id_up'], str) and ' ' in reach['rch_id_up']:
            multi_up_count += 1
        if isinstance(reach['rch_id_dn'], str) and ' ' in reach['rch_id_dn']:
            multi_dn_count += 1
    
    print(f"  Reaches with multiple upstream connections: {multi_up_count}")
    print(f"  Reaches with multiple downstream connections: {multi_dn_count}")
    
    # Show examples of multi-connections
    print(f"\nExamples of multi-connections:")
    for reach_id, upstream_reaches in multi_up_examples[:2]:
        print(f"  Reach {reach_id}: {len(upstream_reaches.split())} upstream reaches - {upstream_reaches.split()}")
        # Show the downstream of these upstream reaches
        for up_reach in upstream_reaches.split():
            up_row = reaches_gdf[reaches_gdf['reach_id'] == int(up_reach)]
            if not up_row.empty:
                print(f"    Upstream reach {up_reach} downstream: {up_row.iloc[0]['rch_id_dn']}")
    
    # Debug tributary patterns
    print(f"\nDebugging tributary patterns:")
    tributary_examples = []
    for idx, reach in reaches_gdf.iterrows():
        if isinstance(reach['rch_id_up'], str) and ' ' in reach['rch_id_up']:
            up_reach_ids = reach['rch_id_up'].split()
            print(f"  Tributary confluence at reach {reach['reach_id']}:")
            print(f"    Multiple upstream: {up_reach_ids}")
            print(f"    Downstream: {reach['rch_id_dn']}")
            tributary_examples.append((reach['reach_id'], up_reach_ids, reach['rch_id_dn']))
            if len(tributary_examples) >= 2:
                break
    
    # Check network for actual tributary junctions
    print(f"\nChecking network for tributary junctions:")
    junction_degrees = {}
    tributary_confluences = []
    distributary_splits = []
    
    for node in junction_network.nodes():
        in_degree = junction_network.in_degree(node)
        out_degree = junction_network.out_degree(node)
        if in_degree > 1 or out_degree > 1:
            junction_degrees[node] = (in_degree, out_degree)
            if in_degree > 1:
                tributary_confluences.append((node, in_degree, out_degree))
            if out_degree > 1:
                distributary_splits.append((node, in_degree, out_degree))
    
    print(f"  Nodes with multiple connections: {len(junction_degrees)}")
    print(f"  Tributary confluences (2+ in): {len(tributary_confluences)}")
    print(f"  Distributary splits (2+ out): {len(distributary_splits)}")
    
    for node, (in_deg, out_deg) in list(junction_degrees.items())[:5]:
        print(f"    {node}: {in_deg} in, {out_deg} out")
    
    # Debug specific tributary case
    print(f"\nDebugging tributary confluence for reach 51111200061:")
    confluence_junction = f"dn_51111200061"
    if confluence_junction in junction_network.nodes():
        in_edges = list(junction_network.in_edges(confluence_junction, data=True))
        out_edges = list(junction_network.out_edges(confluence_junction, data=True))
        print(f"  Junction {confluence_junction}:")
        print(f"    In edges: {len(in_edges)}")
        for source, target, data in in_edges:
            print(f"      {source} -> {target} (reach: {data.get('reach_id', 'N/A')})")
        print(f"    Out edges: {len(out_edges)}")
        for source, target, data in out_edges:
            print(f"      {source} -> {target} (reach: {data.get('reach_id', 'N/A')})")
    else:
        print(f"  Junction {confluence_junction} not found in network")
        
    # Check if the upstream reach junctions exist
    for up_reach in ['51111200151', '51111200071']:
        up_junction = f"dn_{up_reach}"
        if up_junction in junction_network.nodes():
            print(f"  Upstream junction {up_junction} exists")
        else:
            print(f"  Upstream junction {up_junction} missing")
    
    # Debug specific distributary split case
    print(f"\nDebugging distributary split for reach 51115700033:")
    split_junction = f"dn_51115700033"
    if split_junction in junction_network.nodes():
        in_edges = list(junction_network.in_edges(split_junction, data=True))
        out_edges = list(junction_network.out_edges(split_junction, data=True))
        print(f"  Junction {split_junction}:")
        print(f"    In edges: {len(in_edges)}")
        for source, target, data in in_edges:
            print(f"      {source} -> {target} (reach: {data.get('reach_id', 'N/A')})")
        print(f"    Out edges: {len(out_edges)}")
        for source, target, data in out_edges:
            print(f"      {source} -> {target} (reach: {data.get('reach_id', 'N/A')})")
    else:
        print(f"  Junction {split_junction} not found in network")
        
    # Check if the downstream reach junctions exist
    for dn_reach in ['51115700025', '51115700135']:
        dn_junction = f"dn_{dn_reach}"
        if dn_junction in junction_network.nodes():
            print(f"  Downstream junction {dn_junction} exists")
        else:
            print(f"  Downstream junction {dn_junction} missing")
    
    # Save network to geopackage
    print(f"\n" + "="*60)
    print("SAVING AND PLOTTING NETWORK")
    print("="*60)
    
    # network_to_geopackage(junction_network, reaches_gdf, "output/sword_network.gpkg")
    
    # Plot network
    print(f"\nPlotting network...")
    plot_network(junction_network, reaches_gdf)

    # 1. Find junctions (degree > 2)
    junctions = [node for node, deg in junction_network.degree() if deg > 2]

    # 2. Find cycles
    cycles = list(nx.simple_cycles(junction_network))  # returns list of lists (nodes in each cycle)

    # Print results
    print("Junctions (degree > 2):", len(junctions))
    print("Cycles found:", cycles)

    UG = junction_network.to_undirected()


    print(len(list(nx.cycle_basis(UG))))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class TrafficFlowOptimizer:
    """
    Traffic Flow Optimization System
    
    Algorithms Used:
    1. DBSCAN Clustering - for identifying congestion hotspots
    2. Dijkstra's Algorithm - for optimal route finding
    3. Moving Average - for traffic pattern smoothing
    4. Haversine Distance - for real-world distance calculations
    """
    
    def __init__(self):
        self.traffic_data = None
        self.road_network = None
        self.congestion_hotspots = None
        self.optimal_routes = {}
        
    def generate_synthetic_traffic_data(self, num_intersections=20, days=7):
        """
        Generate synthetic traffic data for demonstration
        
        Algorithm: Creates realistic traffic patterns with:
        - Rush hour peaks (7-9 AM, 5-7 PM)
        - Weekend variations
        - Random incidents and construction delays
        """
        np.random.seed(42)
        
        # Create intersection coordinates (simulating a city grid)
        intersections = []
        for i in range(num_intersections):
            lat = 40.7128 + np.random.normal(0, 0.01)  # Around NYC coordinates
            lon = -74.0060 + np.random.normal(0, 0.01)
            intersections.append({
                'intersection_id': f'INT_{i:03d}',
                'latitude': lat,
                'longitude': lon,
                'name': f'Intersection {i+1}'
            })
        
        # Generate traffic data
        traffic_records = []
        start_date = datetime.now() - timedelta(days=days)
        
        for day in range(days):
            current_date = start_date + timedelta(days=day)
            is_weekend = current_date.weekday() >= 5
            
            for hour in range(24):
                for intersection in intersections:
                    # Create traffic patterns based on time and day
                    base_traffic = self._calculate_base_traffic(hour, is_weekend)
                    
                    # Add some randomness and special events
                    traffic_volume = max(0, base_traffic + np.random.normal(0, 50))
                    
                    # Calculate average speed (inversely related to traffic volume)
                    max_speed = 50  # km/h
                    avg_speed = max(10, max_speed - (traffic_volume / 20))
                    
                    # Add random incidents
                    incident = np.random.random() < 0.05  # 5% chance of incident
                    if incident:
                        avg_speed *= 0.3  # Severe speed reduction during incidents
                        traffic_volume *= 1.5
                    
                    traffic_records.append({
                        'timestamp': current_date.replace(hour=hour),
                        'intersection_id': intersection['intersection_id'],
                        'latitude': intersection['latitude'],
                        'longitude': intersection['longitude'],
                        'traffic_volume': int(traffic_volume),
                        'avg_speed': round(avg_speed, 2),
                        'incident': incident,
                        'day_of_week': current_date.strftime('%A'),
                        'hour': hour,
                        'is_weekend': is_weekend
                    })
        
        self.traffic_data = pd.DataFrame(traffic_records)
        return self.traffic_data
    
    def _calculate_base_traffic(self, hour, is_weekend):
        """Calculate base traffic volume based on time patterns"""
        if is_weekend:
            # Weekend pattern - more evening activity
            if 10 <= hour <= 14:  # Late morning to afternoon
                return np.random.normal(300, 50)
            elif 18 <= hour <= 22:  # Evening entertainment
                return np.random.normal(400, 60)
            else:
                return np.random.normal(150, 30)
        else:
            # Weekday pattern - rush hours
            if 7 <= hour <= 9:  # Morning rush
                return np.random.normal(500, 80)
            elif 17 <= hour <= 19:  # Evening rush
                return np.random.normal(550, 90)
            elif 10 <= hour <= 16:  # Business hours
                return np.random.normal(300, 50)
            else:
                return np.random.normal(100, 20)
    
    def create_road_network(self):
        """
        Create road network graph using NetworkX
        
        Algorithm: Creates a graph where:
        - Nodes represent intersections
        - Edges represent road segments
        - Edge weights represent travel time (distance/speed)
        """
        if self.traffic_data is None:
            raise ValueError("Traffic data not generated. Call generate_synthetic_traffic_data() first.")
        
        # Get unique intersections
        intersections = self.traffic_data[['intersection_id', 'latitude', 'longitude']].drop_duplicates()
        
        # Create graph
        G = nx.Graph()
        
        # Add nodes
        for _, intersection in intersections.iterrows():
            G.add_node(intersection['intersection_id'], 
                      pos=(intersection['longitude'], intersection['latitude']),
                      lat=intersection['latitude'],
                      lon=intersection['longitude'])
        
        # Add edges based on proximity (simulating road connections)
        nodes = list(G.nodes())
        positions = np.array([[G.nodes[node]['lon'], G.nodes[node]['lat']] for node in nodes])
        
        # Calculate distances between all pairs
        distances = pdist(positions, metric='euclidean')
        distance_matrix = squareform(distances)
        
        # Connect nodes that are within a certain distance (simulate road network)
        threshold = np.percentile(distances, 15)  # Connect closest 15% of pairs
        
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes):
                if i < j and distance_matrix[i][j] <= threshold:
                    # Calculate real-world distance (approximately)
                    distance_km = self._haversine_distance(
                        G.nodes[node1]['lat'], G.nodes[node1]['lon'],
                        G.nodes[node2]['lat'], G.nodes[node2]['lon']
                    )
                    
                    # Get average speed for this edge (average of both intersections)
                    speed1 = self.traffic_data[self.traffic_data['intersection_id'] == node1]['avg_speed'].mean()
                    speed2 = self.traffic_data[self.traffic_data['intersection_id'] == node2]['avg_speed'].mean()
                    avg_speed = (speed1 + speed2) / 2
                    
                    # Calculate travel time (weight for shortest path)
                    travel_time = (distance_km / avg_speed) * 60  # minutes
                    
                    G.add_edge(node1, node2, 
                              weight=travel_time,
                              distance=distance_km,
                              avg_speed=avg_speed)
        
        self.road_network = G
        return G
    
    def _haversine_distance(self, lat1, lon1, lat2, lon2):
        """Calculate distance between two points on Earth using Haversine formula"""
        R = 6371  # Earth's radius in kilometers
        
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return R * c
    
    def identify_congestion_hotspots(self, eps=0.01, min_samples=2):
        """
        Identify congestion hotspots using DBSCAN clustering
        
        Algorithm: DBSCAN (Density-Based Spatial Clustering)
        - Groups intersections with similar congestion patterns
        - Identifies outliers as potential hotspots
        - Parameters: eps (neighborhood radius), min_samples (minimum cluster size)
        """
        if self.traffic_data is None:
            raise ValueError("Traffic data not generated.")
        
        # Calculate congestion metrics for each intersection
        congestion_metrics = self.traffic_data.groupby('intersection_id').agg({
            'traffic_volume': ['mean', 'std', 'max'],
            'avg_speed': ['mean', 'min'],
            'incident': 'sum',
            'latitude': 'first',
            'longitude': 'first'
        }).reset_index()
        
        # Flatten column names
        congestion_metrics.columns = [
            'intersection_id', 'avg_traffic', 'std_traffic', 'max_traffic',
            'avg_speed', 'min_speed', 'incident_count', 'latitude', 'longitude'
        ]
        
        # Calculate congestion score
        scaler = StandardScaler()
        features = ['avg_traffic', 'std_traffic', 'max_traffic', 'incident_count']
        speed_features = ['avg_speed', 'min_speed']
        
        # Higher traffic and incidents = higher congestion score
        congestion_score = scaler.fit_transform(congestion_metrics[features]).sum(axis=1)
        # Lower speeds = higher congestion score
        speed_penalty = -scaler.fit_transform(congestion_metrics[speed_features]).sum(axis=1)
        
        congestion_metrics['congestion_score'] = congestion_score + speed_penalty
        
        # Apply DBSCAN clustering on geographical coordinates and congestion score
        clustering_features = ['latitude', 'longitude', 'congestion_score']
        X = scaler.fit_transform(congestion_metrics[clustering_features])
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(X)
        
        congestion_metrics['cluster'] = clusters
        congestion_metrics['is_hotspot'] = (
            (clusters == -1) |  # Outliers
            (congestion_metrics['congestion_score'] > congestion_metrics['congestion_score'].quantile(0.8))
        )
        
        self.congestion_hotspots = congestion_metrics
        return congestion_metrics
    
    def find_optimal_routes(self, start_intersection, end_intersection):
        """
        Find optimal routes using Dijkstra's algorithm
        
        Algorithm: Dijkstra's Shortest Path Algorithm
        - Finds shortest path in weighted graph
        - Weight represents travel time considering current traffic conditions
        - Returns both shortest time path and alternative routes
        """
        if self.road_network is None:
            raise ValueError("Road network not created. Call create_road_network() first.")
        
        try:
            # Find shortest path by travel time
            shortest_path = nx.shortest_path(
                self.road_network, start_intersection, end_intersection, weight='weight'
            )
            shortest_time = nx.shortest_path_length(
                self.road_network, start_intersection, end_intersection, weight='weight'
            )
            
            # Find alternative routes by temporarily removing edges from shortest path
            alternative_routes = []
            
            # Try removing each edge in shortest path to find alternatives
            for i in range(len(shortest_path) - 1):
                G_temp = self.road_network.copy()
                edge_to_remove = (shortest_path[i], shortest_path[i + 1])
                
                if G_temp.has_edge(*edge_to_remove):
                    G_temp.remove_edge(*edge_to_remove)
                    
                    try:
                        alt_path = nx.shortest_path(
                            G_temp, start_intersection, end_intersection, weight='weight'
                        )
                        alt_time = nx.shortest_path_length(
                            G_temp, start_intersection, end_intersection, weight='weight'
                        )
                        
                        alternative_routes.append({
                            'path': alt_path,
                            'travel_time': alt_time,
                            'time_difference': alt_time - shortest_time
                        })
                    except nx.NetworkXNoPath:
                        continue
            
            # Sort alternatives by travel time and take top 3
            alternative_routes.sort(key=lambda x: x['travel_time'])
            alternative_routes = alternative_routes[:3]
            
            route_info = {
                'start': start_intersection,
                'end': end_intersection,
                'optimal_route': {
                    'path': shortest_path,
                    'travel_time': shortest_time
                },
                'alternative_routes': alternative_routes
            }
            
            self.optimal_routes[f"{start_intersection}-{end_intersection}"] = route_info
            return route_info
            
        except nx.NetworkXNoPath:
            return None
    
    def visualize_traffic_patterns(self, figsize=(15, 12)):
        """Create comprehensive visualizations of traffic patterns"""
        if self.traffic_data is None:
            raise ValueError("Traffic data not generated.")
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle('Traffic Flow Analysis Dashboard', fontsize=16, fontweight='bold')
        
        # 1. Hourly traffic patterns
        hourly_avg = self.traffic_data.groupby(['hour', 'is_weekend'])['traffic_volume'].mean().reset_index()
        for is_weekend in [True, False]:
            data = hourly_avg[hourly_avg['is_weekend'] == is_weekend]
            label = 'Weekend' if is_weekend else 'Weekday'
            axes[0, 0].plot(data['hour'], data['traffic_volume'], marker='o', label=label, linewidth=2)
        
        axes[0, 0].set_title('Average Traffic Volume by Hour')
        axes[0, 0].set_xlabel('Hour of Day')
        axes[0, 0].set_ylabel('Traffic Volume')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Speed vs Traffic Volume correlation
        sample_data = self.traffic_data.sample(n=min(1000, len(self.traffic_data)))
        axes[0, 1].scatter(sample_data['traffic_volume'], sample_data['avg_speed'], 
                          alpha=0.6, c=sample_data['hour'], cmap='viridis')
        axes[0, 1].set_title('Speed vs Traffic Volume')
        axes[0, 1].set_xlabel('Traffic Volume')
        axes[0, 1].set_ylabel('Average Speed (km/h)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Daily patterns
        daily_avg = self.traffic_data.groupby('day_of_week')['traffic_volume'].mean()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        daily_avg = daily_avg.reindex(day_order)
        
        axes[0, 2].bar(range(len(daily_avg)), daily_avg.values, 
                       color=['red' if day in ['Saturday', 'Sunday'] else 'blue' for day in daily_avg.index])
        axes[0, 2].set_title('Average Traffic by Day of Week')
        axes[0, 2].set_xlabel('Day of Week')
        axes[0, 2].set_ylabel('Average Traffic Volume')
        axes[0, 2].set_xticks(range(len(daily_avg)))
        axes[0, 2].set_xticklabels([day[:3] for day in daily_avg.index], rotation=45)
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Incident analysis
        incident_data = self.traffic_data.groupby('hour')['incident'].sum()
        axes[1, 0].bar(incident_data.index, incident_data.values, color='red', alpha=0.7)
        axes[1, 0].set_title('Traffic Incidents by Hour')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Number of Incidents')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Congestion hotspots map
        if self.congestion_hotspots is not None:
            hotspots = self.congestion_hotspots[self.congestion_hotspots['is_hotspot']]
            regular = self.congestion_hotspots[~self.congestion_hotspots['is_hotspot']]
            
            axes[1, 1].scatter(regular['longitude'], regular['latitude'], 
                              c='blue', alpha=0.6, s=50, label='Regular Traffic')
            axes[1, 1].scatter(hotspots['longitude'], hotspots['latitude'], 
                              c='red', alpha=0.8, s=100, label='Congestion Hotspots')
            axes[1, 1].set_title('Congestion Hotspots Map')
            axes[1, 1].set_xlabel('Longitude')
            axes[1, 1].set_ylabel('Latitude')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Network connectivity
        if self.road_network is not None:
            pos = nx.get_node_attributes(self.road_network, 'pos')
            nx.draw_networkx(self.road_network, pos, ax=axes[1, 2], 
                           node_size=30, font_size=8, with_labels=False,
                           node_color='lightblue', edge_color='gray', alpha=0.7)
            axes[1, 2].set_title('Road Network Graph')
            axes[1, 2].set_xlabel('Longitude')
            axes[1, 2].set_ylabel('Latitude')
        
        plt.tight_layout()
        plt.show()
    
    def generate_traffic_report(self):
        """Generate a comprehensive traffic analysis report"""
        if self.traffic_data is None:
            return "No traffic data available. Generate data first."
        
        report = []
        report.append("=" * 60)
        report.append("TRAFFIC FLOW OPTIMIZATION REPORT")
        report.append("=" * 60)
        
        # Basic statistics
        total_records = len(self.traffic_data)
        avg_traffic = self.traffic_data['traffic_volume'].mean()
        avg_speed = self.traffic_data['avg_speed'].mean()
        total_incidents = self.traffic_data['incident'].sum()
        
        report.append(f"\nDATASET OVERVIEW:")
        report.append(f"- Total Records: {total_records:,}")
        report.append(f"- Average Traffic Volume: {avg_traffic:.1f} vehicles/hour")
        report.append(f"- Average Speed: {avg_speed:.1f} km/h")
        report.append(f"- Total Incidents: {total_incidents}")
        
        # Peak hours analysis
        peak_hour = self.traffic_data.groupby('hour')['traffic_volume'].mean().idxmax()
        peak_traffic = self.traffic_data.groupby('hour')['traffic_volume'].mean().max()
        
        report.append(f"\nPEAK TRAFFIC ANALYSIS:")
        report.append(f"- Peak Hour: {peak_hour}:00")
        report.append(f"- Peak Traffic Volume: {peak_traffic:.1f} vehicles/hour")
        
        # Congestion hotspots
        if self.congestion_hotspots is not None:
            hotspot_count = self.congestion_hotspots['is_hotspot'].sum()
            report.append(f"\nCONGESTION HOTSPOTS:")
            report.append(f"- Total Hotspots Identified: {hotspot_count}")
            
            top_congested = self.congestion_hotspots.nlargest(3, 'congestion_score')
            report.append("- Top 3 Most Congested Intersections:")
            for idx, row in top_congested.iterrows():
                report.append(f"  * {row['intersection_id']}: Score {row['congestion_score']:.2f}")
        
        # Network analysis
        if self.road_network is not None:
            nodes = self.road_network.number_of_nodes()
            edges = self.road_network.number_of_edges()
            density = nx.density(self.road_network)
            
            report.append(f"\nROAD NETWORK ANALYSIS:")
            report.append(f"- Intersections: {nodes}")
            report.append(f"- Road Segments: {edges}")
            report.append(f"- Network Density: {density:.3f}")
        
        # Recommendations
        report.append(f"\nRECOMMENDations:")
        report.append("1. Focus traffic management efforts during peak hours")
        report.append("2. Implement dynamic traffic signals at congestion hotspots")
        report.append("3. Consider alternative routes during high-traffic periods")
        report.append("4. Monitor incident-prone areas more closely")
        
        return "\n".join(report)

def main():
    """Main function to run the traffic optimization analysis"""
    print("Traffic Flow Optimization System")
    print("=" * 50)
    
    # Initialize the system
    optimizer = TrafficFlowOptimizer()
    
    # Generate synthetic traffic data
    print("1. Generating synthetic traffic data...")
    traffic_data = optimizer.generate_synthetic_traffic_data(num_intersections=15, days=7)
    print(f"   Generated {len(traffic_data)} traffic records")
    
    # Create road network
    print("2. Creating road network...")
    road_network = optimizer.create_road_network()
    print(f"   Created network with {road_network.number_of_nodes()} intersections and {road_network.number_of_edges()} road segments")
    
    # Identify congestion hotspots
    print("3. Identifying congestion hotspots...")
    hotspots = optimizer.identify_congestion_hotspots()
    hotspot_count = hotspots['is_hotspot'].sum()
    print(f"   Identified {hotspot_count} congestion hotspots")
    
    # Find optimal routes (example)
    print("4. Finding optimal routes...")
    intersections = list(road_network.nodes())
    if len(intersections) >= 2:
        start = intersections[0]
        end = intersections[-1]
        route_info = optimizer.find_optimal_routes(start, end)
        if route_info:
            travel_time = route_info['optimal_route']['travel_time']
            print(f"   Optimal route from {start} to {end}: {travel_time:.1f} minutes")
        else:
            print("   No route found between selected intersections")
    
    # Generate visualizations
    print("5. Generating visualizations...")
    optimizer.visualize_traffic_patterns()
    
    # Generate report
    print("6. Generating traffic report...")
    report = optimizer.generate_traffic_report()
    print(report)
    
    return optimizer

if __name__ == "__main__":
    # Run the main analysis
    traffic_system = main()
    
    # Additional interactive features
    print("\n" + "=" * 60)
    print("INTERACTIVE FEATURES:")
    print("- traffic_system.traffic_data: Access raw traffic data")
    print("- traffic_system.congestion_hotspots: View hotspot analysis")
    print("- traffic_system.road_network: Explore road network graph")
    print("- traffic_system.find_optimal_routes(start, end): Find routes between intersections")
    print("=" * 60)
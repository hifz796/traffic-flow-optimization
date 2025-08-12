# example_usage.py
"""
Traffic Flow Optimization - Example Usage
This script demonstrates how to use the traffic optimization system
"""

from traffic_optimizer import TrafficFlowOptimizer
import pandas as pd

def basic_analysis_example():
    """Basic traffic analysis workflow"""
    print("=== BASIC TRAFFIC ANALYSIS EXAMPLE ===")
    
    # Initialize the optimizer
    optimizer = TrafficFlowOptimizer()
    
    # Generate sample data (you can replace this with real data)
    print("Generating traffic data...")
    traffic_data = optimizer.generate_synthetic_traffic_data(
        num_intersections=10,  # Number of intersections to analyze
        days=5                 # Days of historical data
    )
    
    print(f"Generated {len(traffic_data)} traffic records")
    print(f"Time range: {traffic_data['timestamp'].min()} to {traffic_data['timestamp'].max()}")
    
    # Show sample data
    print("\nSample traffic data:")
    print(traffic_data.head())
    
    return optimizer

def congestion_analysis_example():
    """Demonstrate congestion hotspot identification"""
    print("\n=== CONGESTION HOTSPOT ANALYSIS ===")
    
    optimizer = TrafficFlowOptimizer()
    optimizer.generate_synthetic_traffic_data(num_intersections=12, days=7)
    
    # Identify congestion hotspots
    hotspots = optimizer.identify_congestion_hotspots(
        eps=0.01,        # Clustering sensitivity
        min_samples=2    # Minimum cluster size
    )
    
    print(f"Total intersections analyzed: {len(hotspots)}")
    print(f"Congestion hotspots identified: {hotspots['is_hotspot'].sum()}")
    
    # Show top congested intersections
    top_congested = hotspots.nlargest(5, 'congestion_score')
    print("\nTop 5 Most Congested Intersections:")
    for idx, row in top_congested.iterrows():
        print(f"- {row['intersection_id']}: "
              f"Score {row['congestion_score']:.2f}, "
              f"Avg Traffic: {row['avg_traffic']:.0f}, "
              f"Incidents: {row['incident_count']}")
    
    return optimizer, hotspots

def route_optimization_example():
    """Demonstrate optimal route finding"""
    print("\n=== ROUTE OPTIMIZATION EXAMPLE ===")
    
    optimizer = TrafficFlowOptimizer()
    optimizer.generate_synthetic_traffic_data(num_intersections=8, days=3)
    
    # Create road network
    network = optimizer.create_road_network()
    print(f"Road network created: {network.number_of_nodes()} intersections, "
          f"{network.number_of_edges()} road segments")
    
    # Find optimal routes between different intersection pairs
    intersections = list(network.nodes())
    
    print("\nOptimal route examples:")
    for i in range(min(3, len(intersections)-1)):
        start = intersections[i]
        end = intersections[-(i+1)]
        
        route_info = optimizer.find_optimal_routes(start, end)
        
        if route_info:
            optimal = route_info['optimal_route']
            alternatives = route_info['alternative_routes']
            
            print(f"\nRoute from {start} to {end}:")
            print(f"  Optimal path: {' -> '.join(optimal['path'])}")
            print(f"  Travel time: {optimal['travel_time']:.1f} minutes")
            
            if alternatives:
                print(f"  Alternative routes available: {len(alternatives)}")
                for j, alt in enumerate(alternatives[:2]):
                    extra_time = alt['time_difference']
                    print(f"    Alt {j+1}: +{extra_time:.1f} min ({alt['travel_time']:.1f} total)")
        else:
            print(f"No route found from {start} to {end}")
    
    return optimizer

def custom_analysis_example():
    """Show how to perform custom analysis on the data"""
    print("\n=== CUSTOM ANALYSIS EXAMPLE ===")
    
    optimizer = TrafficFlowOptimizer()
    optimizer.generate_synthetic_traffic_data(num_intersections=15, days=7)
    
    # Access the raw data for custom analysis
    data = optimizer.traffic_data
    
    # Example 1: Find intersections with highest speed variance
    speed_variance = data.groupby('intersection_id')['avg_speed'].var().sort_values(ascending=False)
    print("Intersections with highest speed variance (inconsistent traffic):")
    print(speed_variance.head())
    
    # Example 2: Identify peak traffic hours by day of week
    print("\nPeak traffic hours by day:")
    for day in data['day_of_week'].unique():
        day_data = data[data['day_of_week'] == day]
        peak_hour = day_data.groupby('hour')['traffic_volume'].mean().idxmax()
        peak_volume = day_data.groupby('hour')['traffic_volume'].mean().max()
        print(f"  {day}: {peak_hour}:00 ({peak_volume:.0f} vehicles/hour)")
    
    # Example 3: Correlation analysis
    print(f"\nCorrelation between traffic volume and speed: "
          f"{data['traffic_volume'].corr(data['avg_speed']):.3f}")
    
    # Example 4: Incident impact analysis
    normal_speed = data[~data['incident']]['avg_speed'].mean()
    incident_speed = data[data['incident']]['avg_speed'].mean()
    speed_reduction = ((normal_speed - incident_speed) / normal_speed) * 100
    print(f"Average speed reduction during incidents: {speed_reduction:.1f}%")
    
    return optimizer

def visualization_example():
    """Demonstrate different visualization options"""
    print("\n=== VISUALIZATION EXAMPLE ===")
    
    optimizer = TrafficFlowOptimizer()
    optimizer.generate_synthetic_traffic_data(num_intersections=12, days=7)
    optimizer.create_road_network()
    optimizer.identify_congestion_hotspots()
    
    print("Generating comprehensive traffic dashboard...")
    print("(Charts will appear in separate windows)")
    
    # Generate the main dashboard
    optimizer.visualize_traffic_patterns(figsize=(16, 10))
    
    # You can also create custom visualizations using the data
    import matplotlib.pyplot as plt
    
    # Custom visualization example: Incident frequency by intersection
    incident_freq = optimizer.traffic_data.groupby('intersection_id')['incident'].sum().sort_values(ascending=False)
    
    plt.figure(figsize=(12, 6))
    incident_freq.head(10).plot(kind='bar', color='red', alpha=0.7)
    plt.title('Top 10 Intersections by Incident Frequency')
    plt.xlabel('Intersection ID')
    plt.ylabel('Number of Incidents')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    
    return optimizer

def main():
    """Run all examples"""
    print("Traffic Flow Optimization - Example Usage")
    print("=" * 60)
    
    # Run examples
    try:
        # Basic analysis
        optimizer1 = basic_analysis_example()
        
        # Congestion analysis
        optimizer2, hotspots = congestion_analysis_example()
        
        # Route optimization
        optimizer3 = route_optimization_example()
        
        # Custom analysis
        optimizer4 = custom_analysis_example()
        
        # Visualizations
        optimizer5 = visualization_example()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        
        # Interactive tips
        print("\nINTERACTIVE USAGE TIPS:")
        print("1. Access data: optimizer.traffic_data")
        print("2. View hotspots: optimizer.congestion_hotspots")
        print("3. Explore network: optimizer.road_network")
        print("4. Find routes: optimizer.find_optimal_routes('INT_001', 'INT_005')")
        print("5. Generate report: print(optimizer.generate_traffic_report())")
        
        return optimizer5
        
    except Exception as e:
        print(f"Error running examples: {e}")
        print("Make sure all required libraries are installed:")
        print("pip install numpy pandas matplotlib seaborn networkx scikit-learn scipy")
        return None

if __name__ == "__main__":
    # Run the examples
    traffic_system = main()
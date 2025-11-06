import ezdxf
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MPLPolygon
from shapely.geometry import Point, Polygon, LineString, MultiPolygon
from shapely.ops import unary_union, linemerge, polygonize
import matplotlib.patches as mpatches
from scipy.interpolate import griddata

# IMPORTANT: This script assumes the DXF file uses MICROMETERS as units
# All internal calculations are done in MILLIMETERS
# Conversion: 1 μm = 0.001 mm

def extract_chevron_electrode(msp, scale_factor=0.001):
    """
    Extract chevron electrode geometry from various DXF entities.
    Specifically designed to handle chevron shapes made of arcs and lines.
    
    scale_factor: conversion factor from DXF units to mm
                  default 0.001 means DXF is in micrometers (1μm = 0.001mm)
    """
    all_lines = []
    all_arcs = []
    
    print(f"Using scale factor: {scale_factor} (DXF units to mm)")
    
    # Process different entity types
    for entity in msp:
        try:
            if entity.dxftype() == 'LINE':
                print(f"Processing LINE...")
                start = entity.dxf.start
                end = entity.dxf.end
                # Apply scale factor to convert to mm
                line = LineString([(float(start[0]) * scale_factor, float(start[1]) * scale_factor), 
                                 (float(end[0]) * scale_factor, float(end[1]) * scale_factor)])
                all_lines.append(line)
                print(f"  From ({start[0]:.4f}, {start[1]:.4f}) to ({end[0]:.4f}, {end[1]:.4f}) [DXF units]")
                
            elif entity.dxftype() == 'ARC':
                print(f"Processing ARC...")
                # Get arc properties
                center = entity.dxf.center
                radius = float(entity.dxf.radius)
                start_angle_deg = float(entity.dxf.start_angle)
                end_angle_deg = float(entity.dxf.end_angle)
                
                print(f"  Center: ({center[0]:.4f}, {center[1]:.4f}) [DXF units]")
                print(f"  Radius: {radius:.4f} [DXF units]")
                print(f"  Angles: {start_angle_deg:.2f}° to {end_angle_deg:.2f}°")
                
                # Convert to radians
                start_angle = np.radians(start_angle_deg)
                end_angle = np.radians(end_angle_deg)
                
                # Handle angle wrapping
                if end_angle < start_angle:
                    end_angle += 2 * np.pi
                    
                # Create arc with more points for smooth curves
                num_points = 50
                theta = np.linspace(start_angle, end_angle, num_points)
                # Apply scale factor to convert to mm
                arc_points = [(float(center[0] * scale_factor + radius * scale_factor * np.cos(t)), 
                              float(center[1] * scale_factor + radius * scale_factor * np.sin(t))) for t in theta]
                
                arc_line = LineString(arc_points)
                all_arcs.append(arc_line)
                
        except Exception as e:
            print(f"Error processing {entity.dxftype()}: {e}")
            continue
    
    print(f"\nFound {len(all_lines)} lines and {len(all_arcs)} arcs")
    
    # Combine all geometries
    all_geometries = all_lines + all_arcs
    
    if len(all_geometries) == 0:
        raise ValueError("No valid geometric entities found in DXF file")
    
    # Method 1: Try to create polygon using buffer and union
    print("\nCreating chevron shape using buffer method...")
    
    # Create a small buffer around all lines to ensure they connect
    # Buffer size should be proportional to the scale
    buffer_size = 0.001  # 1μm buffer for micrometer-scale features
    buffered_geoms = [geom.buffer(buffer_size) for geom in all_geometries]
    
    # Union all buffered geometries
    union_geom = unary_union(buffered_geoms)
    
    # Get the outer boundary and create a clean polygon
    if hasattr(union_geom, 'exterior'):
        electrode_polygon = Polygon(union_geom.exterior.coords)
    else:
        # If it's a MultiPolygon, take the largest one
        if hasattr(union_geom, 'geoms'):
            largest = max(union_geom.geoms, key=lambda p: p.area)
            electrode_polygon = Polygon(largest.exterior.coords)
        else:
            electrode_polygon = union_geom
    
    # Simplify the polygon to remove artifacts from buffering
    electrode_polygon = electrode_polygon.simplify(0.00001)  # 0.01μm tolerance
    
    # Alternative Method 2: If buffer method gives poor results, try polygonize
    if electrode_polygon.area < 0.01:  # If area is suspiciously small (less than 0.01 mm²)
        print("Buffer method gave small area, trying polygonize method...")
        
        # Merge all lines
        merged = unary_union(all_geometries)
        
        # Try to create polygons from the lines
        polygons = list(polygonize(merged))
        
        if polygons:
            # Take the largest polygon
            electrode_polygon = max(polygons, key=lambda p: p.area)
            print(f"Polygonize created {len(polygons)} polygons, using largest")
    
    # Validate the final polygon
    if not electrode_polygon.is_valid:
        print("Warning: Polygon is not valid, attempting to fix...")
        electrode_polygon = electrode_polygon.buffer(0)  # Often fixes self-intersections
    
    # Get boundary points for plotting
    boundary_coords = list(electrode_polygon.exterior.coords)
    
    print(f"\nFinal electrode polygon:")
    print(f"  Valid: {electrode_polygon.is_valid}")
    print(f"  Area: {electrode_polygon.area:.6f} mm² ({electrode_polygon.area*1e6:.2f} μm²)")
    print(f"  Bounds: {electrode_polygon.bounds}")
    width_mm = electrode_polygon.bounds[2] - electrode_polygon.bounds[0]
    height_mm = electrode_polygon.bounds[3] - electrode_polygon.bounds[1]
    print(f"  Dimensions: {width_mm:.3f} x {height_mm:.3f} mm ({width_mm*1000:.1f} x {height_mm*1000:.1f} μm)")
    print(f"  Vertices: {len(boundary_coords)-1}")
    
    # Create a cleaner representation if needed
    if len(boundary_coords) > 200:
        print(f"  Simplifying from {len(boundary_coords)} to fewer vertices...")
        electrode_polygon = electrode_polygon.simplify(0.00005, preserve_topology=True)  # 0.05μm tolerance
        boundary_coords = list(electrode_polygon.exterior.coords)
        print(f"  Simplified to {len(boundary_coords)} vertices")
    
    return electrode_polygon, boundary_coords

def find_optimal_droplet_on_chevron(electrode_polygon, target_ratio=0.5, droplet_radius=0.025):
    """
    Find the optimal droplet position on the chevron electrode.
    For chevrons, the droplet should be positioned to bridge across the chevron arms.
    """
    # Get electrode bounds and centroid
    bounds = electrode_polygon.bounds
    centroid = electrode_polygon.centroid
    
    # Find the chevron tip - for a chevron pointing left, this is typically the leftmost point
    coords = list(electrode_polygon.exterior.coords)
    leftmost = min(coords, key=lambda p: p[0])
    
    # For a chevron, we also need to understand its orientation
    # Find the approximate centerline by looking at y-coordinates at different x positions
    x_min, y_min, x_max, y_max = bounds
    
    print(f"Chevron bounds: x=[{x_min:.4f}, {x_max:.4f}], y=[{y_min:.4f}, {y_max:.4f}] mm")
    print(f"Chevron tip at x={leftmost[0]:.4f} mm")
    
    # Create search grid focused on the centerline of the chevron
    # For a typical chevron, droplets are placed along the central axis
    
    # Sample x positions from near the tip toward the base
    # Start a bit away from the very tip to ensure droplet can bridge the arms
    x_start = x_min + droplet_radius * 0.8  # Start where droplet can fit
    x_end = x_min + (x_max - x_min) * 0.7   # Go up to 70% of chevron length
    x_positions = np.linspace(x_start, x_end, 40)
    
    best_position = None
    best_ratio_error = float('inf')
    best_values = None
    best_gap_distance = None
    
    # Store all valid results
    results = []
    valid_positions = 0
    
    # For each x position, find the y-center of the chevron at that location
    for x in x_positions:
        # Create a vertical line at this x position
        vertical_line = LineString([(x, y_min - 1), (x, y_max + 1)])
        
        # Find where this line intersects the chevron electrode boundary
        boundary = electrode_polygon.boundary
        intersections = vertical_line.intersection(boundary)
        
        # For a chevron, we expect 2 intersection points (top and bottom arms)
        y_intersections = []
        
        if hasattr(intersections, 'geoms'):
            # Multiple intersection points
            for geom in intersections.geoms:
                if hasattr(geom, 'y'):
                    y_intersections.append(geom.y)
                elif hasattr(geom, 'coords'):
                    y_intersections.extend([p[1] for p in geom.coords])
        elif hasattr(intersections, 'y'):
            # Single point
            y_intersections.append(intersections.y)
        elif hasattr(intersections, 'coords'):
            # LineString
            y_intersections.extend([p[1] for p in intersections.coords])
        
        # If we have at least 2 intersections, find the center
        if len(y_intersections) >= 2:
            y_intersections.sort()
            # For chevron, take the middle between the outermost points
            y_center = (y_intersections[0] + y_intersections[-1]) / 2
            
            # Test droplet at this centered position
            droplet = Point(x, y_center).buffer(droplet_radius)
            
            # Calculate areas
            electrode_intersection = droplet.intersection(electrode_polygon)
            
            if not electrode_intersection.is_empty:
                A1 = electrode_intersection.area
                A2 = droplet.area - A1
                
                # Only consider positions where droplet properly overlaps
                if A2 > 0 and A1 > 0 and A1 > droplet.area * 0.1:
                    ratio = A1 / A2
                    ratio_error = abs(ratio - target_ratio)
                    
                    # Calculate gap distance
                    gap_dist = calculate_electrode_gap_distance((x, y_center), 
                                                              droplet_radius, electrode_polygon)[0]
                    
                    results.append({
                        'position': (x, y_center),
                        'A1': A1,
                        'A2': A2,
                        'ratio': ratio,
                        'error': ratio_error,
                        'gap_distance': gap_dist
                    })
                    
                    valid_positions += 1
                    
                    # Check if this is the best position so far
                    if ratio_error < best_ratio_error:
                        best_ratio_error = ratio_error
                        best_position = (x, y_center)
                        best_values = (A1, A2, ratio)
                        best_gap_distance = gap_dist
    
    print(f"Evaluated {len(x_positions)} positions along chevron centerline, found {valid_positions} valid ones")
    
    # If centerline search didn't find good positions, do a grid search
    if valid_positions < 5 or best_ratio_error > 0.1:
        print("Performing additional grid search...")
        
        # Create search grid focused on the chevron electrode itself
        x_min, y_min, x_max, y_max = bounds
        
        # Focus on the chevron area
        margin = droplet_radius * 0.5
        x_search_min = x_min - margin
        x_search_max = x_min + (x_max - x_min) * 0.7  # Focus on left 70%
        y_search_min = y_min - margin
        y_search_max = y_max + margin
        
        # Create grid
        grid_size = 30
        x_grid = np.linspace(x_search_min, x_search_max, grid_size)
        y_grid = np.linspace(y_search_min, y_search_max, grid_size)
        
        for x in x_grid:
            for y in y_grid:
                # Create droplet at this position
                droplet = Point(x, y).buffer(droplet_radius)
                
                # Calculate areas
                intersection = droplet.intersection(electrode_polygon)
                
                if not intersection.is_empty:
                    A1 = intersection.area
                    A2 = droplet.area - A1
                    
                    # Only consider positions with significant overlap
                    if A2 > 0 and A1 > 0 and A1 > droplet.area * 0.2:
                        ratio = A1 / A2
                        ratio_error = abs(ratio - target_ratio)
                        
                        # Calculate gap distance
                        gap_dist = calculate_electrode_gap_distance((x, y), 
                                                                  droplet_radius, electrode_polygon)[0]
                        
                        results.append({
                            'position': (x, y),
                            'A1': A1,
                            'A2': A2,
                            'ratio': ratio,
                            'error': ratio_error,
                            'gap_distance': gap_dist
                        })
                        
                        valid_positions += 1
                        
                        # Check if this is the best position so far
                        if ratio_error < best_ratio_error:
                            best_ratio_error = ratio_error
                            best_position = (x, y)
                            best_values = (A1, A2, ratio)
                            best_gap_distance = gap_dist
        
        print(f"Grid search evaluated {grid_size*grid_size} additional positions")
    
    if best_position is None:
        print("No optimal position found in search")
        # Use the leftmost point (tip) as fallback
        best_position = leftmost
        droplet = Point(best_position).buffer(droplet_radius)
        intersection = droplet.intersection(electrode_polygon)
        A1 = intersection.area if not intersection.is_empty else 0
        A2 = droplet.area - A1
        ratio = A1 / A2 if A2 > 0 else float('inf')
        best_values = (A1, A2, ratio)
        best_gap_distance = 0
    print(f"\nTotal valid positions found: {valid_positions}")
    
    if best_position:
        print(f"\nOptimal position found:")
        print(f"  Position: ({best_position[0]:.4f}, {best_position[1]:.4f}) mm")
        print(f"  A1: {best_values[0]:.6f} mm² ({best_values[0]*1e6:.2f} μm²)")
        print(f"  A2: {best_values[1]:.6f} mm² ({best_values[1]*1e6:.2f} μm²)")
        print(f"  A1/A2 ratio: {best_values[2]:.4f} (target: {target_ratio})")
        print(f"  Gap distance: {best_gap_distance*1000:.1f} μm")
    
    return best_position, best_values, results, best_gap_distance

def calculate_electrode_gap_distance(droplet_center, droplet_radius, electrode_polygon):
    """
    Calculate the minimum distance from the electrode edge to the droplet edge
    in the non-electrode area.
    """
    # Create the droplet
    droplet = Point(droplet_center).buffer(droplet_radius)
    
    # Get the part of the droplet that's NOT overlapping the electrode
    non_electrode_part = droplet.difference(electrode_polygon)
    
    if non_electrode_part.is_empty:
        return 0, None, None
    
    # Find the closest point on the electrode boundary to the non-electrode part
    electrode_boundary = electrode_polygon.boundary
    
    try:
        # For the gap measurement, we want the minimum distance between
        # the electrode edge and the droplet edge in the non-electrode region
        min_distance = electrode_boundary.distance(non_electrode_part)
        
        # Find the actual points for visualization
        from shapely.ops import nearest_points
        pts = nearest_points(electrode_boundary, non_electrode_part)
        closest_electrode_point = pts[0]
        closest_droplet_point = pts[1]
        
    except:
        min_distance = 0
        closest_electrode_point = None
        closest_droplet_point = None
    
    return min_distance, closest_electrode_point, closest_droplet_point

def visualize_chevron_analysis(dxf_path, droplet_radius=0.025):
    """
    Complete visualization for chevron electrode analysis.
    Default radius = 0.025mm = 25μm radius = 50μm diameter droplet
    """
    print(f"Opening DXF file: {dxf_path}")
    print(f"Analyzing chevron electrode geometry")
    print(f"Target: A1:A2 = 1:2 (A1/A2 = 0.5) for 2:1 capacitance ratio")
    print(f"Interpreting DXF units as MICROMETERS (μm)\n")
    
    # Read DXF file
    try:
        doc = ezdxf.readfile(dxf_path)
        msp = doc.modelspace()
    except Exception as e:
        print(f"Error reading DXF file: {e}")
        return
    
    # Extract electrode geometry with proper scaling
    # Assume DXF is in micrometers, convert to millimeters
    try:
        electrode_polygon, electrode_points = extract_chevron_electrode(msp, scale_factor=0.001)
    except Exception as e:
        print(f"Error extracting electrode geometry: {e}")
        return
    
    # Find optimal droplet position
    optimal_pos, (A1, A2, ratio), all_results, gap_distance = find_optimal_droplet_on_chevron(
        electrode_polygon, target_ratio=0.5, droplet_radius=droplet_radius
    )
    
    # Calculate detailed gap information
    gap_dist, electrode_pt, droplet_pt = calculate_electrode_gap_distance(
        optimal_pos, droplet_radius, electrode_polygon
    )
    
    # Create figure with 3 subplots
    fig = plt.figure(figsize=(20, 8))
    
    # Plot 1: Zoomed view around droplet
    ax_zoom = plt.subplot(131)
    
    # Plot electrode (zoomed region)
    electrode_x = [p[0] for p in electrode_points]
    electrode_y = [p[1] for p in electrode_points]
    ax_zoom.fill(electrode_x, electrode_y, color='lightcoral', alpha=0.5, 
                 edgecolor='red', linewidth=2)
    
    # Plot optimal droplet
    droplet = Point(optimal_pos).buffer(droplet_radius)
    droplet_x, droplet_y = droplet.exterior.xy
    
    # Color-code the droplet regions
    # A1 part (overlapping electrode)
    intersection = droplet.intersection(electrode_polygon)
    if not intersection.is_empty:
        if hasattr(intersection, 'exterior'):
            ix, iy = intersection.exterior.xy
            ax_zoom.fill(ix, iy, color='darkred', alpha=0.7, 
                        label=f'A1 = {A1:.6f} mm²')
        elif hasattr(intersection, 'geoms'):
            for geom in intersection.geoms:
                if hasattr(geom, 'exterior'):
                    ix, iy = geom.exterior.xy
                    ax_zoom.fill(ix, iy, color='darkred', alpha=0.7)
    
    # Droplet outline
    ax_zoom.plot(droplet_x, droplet_y, 'b-', linewidth=2, 
                label='Droplet outline')
    ax_zoom.plot(optimal_pos[0], optimal_pos[1], 'b+', markersize=15, 
                markeredgewidth=3, label='Droplet center')
    
    # Draw and label the gap distance if applicable
    if gap_dist > 0 and electrode_pt and droplet_pt:
        ax_zoom.plot([electrode_pt.x, droplet_pt.x], 
                    [electrode_pt.y, droplet_pt.y], 
                    'k--', linewidth=2, label=f'Gap = {gap_dist*1000:.0f} μm')
        ax_zoom.plot(electrode_pt.x, electrode_pt.y, 'ko', markersize=8)
        ax_zoom.plot(droplet_pt.x, droplet_pt.y, 'ko', markersize=8)
    
    # Zoom in on droplet region
    zoom_margin = droplet_radius * 3
    ax_zoom.set_xlim(optimal_pos[0] - zoom_margin, optimal_pos[0] + zoom_margin)
    ax_zoom.set_ylim(optimal_pos[1] - zoom_margin, optimal_pos[1] + zoom_margin)
    
    # Add info box
    info_text = f'Position: ({optimal_pos[0]:.3f}, {optimal_pos[1]:.3f}) mm\n'
    info_text += f'A1/A2 = {ratio:.3f} (target: 0.5)\n'
    info_text += f'Gap distance: {gap_dist*1000:.0f} μm\n'
    info_text += f'Droplet radius: {droplet_radius*1000:.0f} μm'
    
    ax_zoom.text(0.02, 0.98, info_text, transform=ax_zoom.transAxes,
                verticalalignment='top', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax_zoom.set_title('Droplet on Chevron (Zoomed)', fontsize=14)
    ax_zoom.legend(loc='lower right', fontsize=9)
    ax_zoom.axis('equal')
    ax_zoom.grid(True, alpha=0.3)
    ax_zoom.set_xlabel('x (mm)')
    ax_zoom.set_ylabel('y (mm)')
    
    # Plot 2: Full chevron view with droplet location
    ax_full = plt.subplot(132)
    
    # Plot full electrode
    ax_full.fill(electrode_x, electrode_y, color='lightcoral', alpha=0.5, 
                label='Chevron Electrode', edgecolor='red', linewidth=2)
    
    # Plot droplet (will be very small)
    circle = plt.Circle(optimal_pos, droplet_radius, color='blue', 
                       fill=True, alpha=0.8, label='Droplet')
    ax_full.add_patch(circle)
    
    # Mark droplet location with larger marker
    ax_full.plot(optimal_pos[0], optimal_pos[1], 'b*', markersize=15, 
                label='Droplet position')
    
    # Add rectangle showing zoom region
    zoom_rect = plt.Rectangle((optimal_pos[0] - zoom_margin, optimal_pos[1] - zoom_margin),
                             2*zoom_margin, 2*zoom_margin, 
                             fill=False, edgecolor='green', linewidth=2, 
                             linestyle='--', label='Zoom region')
    ax_full.add_patch(zoom_rect)
    
    ax_full.set_title('Full Chevron View', fontsize=14)
    ax_full.legend(loc='upper right')
    ax_full.axis('equal')
    ax_full.grid(True, alpha=0.3)
    ax_full.set_xlabel('x (mm)')
    ax_full.set_ylabel('y (mm)')
    
    # Plot 3: Heat map
    ax_heat = plt.subplot(133)
    
    # Extract positions and ratios
    if all_results:
        positions = [r['position'] for r in all_results]
        ratios = [r['ratio'] for r in all_results]
        
        x_pos = [p[0] for p in positions]
        y_pos = [p[1] for p in positions]
        
        # Create scatter plot with ratio values
        scatter = ax_heat.scatter(x_pos, y_pos, c=ratios, s=20, 
                                 cmap='RdYlGn_r', alpha=0.6, 
                                 vmin=0, vmax=1.0)
        
        # Plot electrode outline
        ax_heat.fill(electrode_x, electrode_y, color='none', 
                    edgecolor='black', linewidth=2)
        
        # Mark optimal position
        ax_heat.plot(optimal_pos[0], optimal_pos[1], 'b*', markersize=20,
                    markeredgecolor='white', markeredgewidth=1, 
                    label='Optimal position')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax_heat)
        cbar.set_label('A1/A2 Ratio', fontsize=11)
        cbar.ax.axhline(y=0.5, color='blue', linestyle='--', linewidth=2)
        
        ax_heat.set_title('A1/A2 Ratio Distribution', fontsize=14)
        ax_heat.axis('equal')
        ax_heat.grid(True, alpha=0.3)
        ax_heat.set_xlabel('x (mm)')
        ax_heat.set_ylabel('y (mm)')
        ax_heat.legend()
    else:
        ax_heat.text(0.5, 0.5, 'No valid positions found\nfor heat map', 
                    transform=ax_heat.transAxes, ha='center', va='center')
        ax_heat.set_title('A1/A2 Ratio Distribution', fontsize=14)
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed results
    print(f"\n{'='*60}")
    print(f"RESULTS: Droplet on Chevron Electrode")
    print(f"{'='*60}")
    print(f"Droplet radius: {droplet_radius*1000:.0f} μm ({droplet_radius*2000:.0f} μm diameter)")
    print(f"Optimal position: ({optimal_pos[0]:.4f}, {optimal_pos[1]:.4f}) mm")
    print(f"\nArea Analysis:")
    print(f"  A1 (over electrode):     {A1:.6f} mm²")
    print(f"  A2 (over non-electrode): {A2:.6f} mm²")
    print(f"  Total droplet area:      {A1+A2:.6f} mm²")
    if A2 > 0:
        print(f"  A1:A2 ratio = 1:{A2/A1:.2f}")
        print(f"  A1/A2 = {ratio:.4f} (target: 0.500)")
        print(f"  Error from target: {abs(ratio-0.5)/0.5*100:.1f}%")
    print(f"\nGap Distance:")
    print(f"  Minimum electrode-to-droplet gap: {gap_dist*1000:.0f} μm")

if __name__ == "__main__":
    # Replace with your chevron electrode DXF file path
    dxf_path = "CHEVRON_75.DXF"
    
    # 50 μm diameter droplet = 25 μm radius = 0.025 mm
    droplet_radius = 0.025  # in mm
    
    # Note: The script assumes DXF file units are in micrometers (μm)
    # and converts them to millimeters for calculations
    
    try:
        visualize_chevron_analysis(dxf_path, droplet_radius)
    except FileNotFoundError:
        print(f"Error: Could not find DXF file '{dxf_path}'")
        print("Please update the dxf_path variable with the correct file path")
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()
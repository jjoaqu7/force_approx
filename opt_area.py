import ezdxf
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MPLPolygon
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union, linemerge, nearest_points
import matplotlib.patches as mpatches
from scipy.interpolate import griddata

def extract_c_shape_from_arcs(msp):
    """
    Extract the C-shaped electrode from 4 ARC entities.
    This function carefully orders and connects the arcs to form a closed polygon.
    """
    arcs = []
    
    # First, collect all arc data
    for entity in msp:
        if entity.dxftype() == 'ARC':
            center = entity.dxf.center
            radius = entity.dxf.radius
            start_angle = np.radians(entity.dxf.start_angle)
            end_angle = np.radians(entity.dxf.end_angle)
            
            # Handle angle wrapping
            if end_angle < start_angle:
                end_angle += 2 * np.pi
            
            # Calculate start and end points
            start_point = (center[0] + radius * np.cos(start_angle),
                          center[1] + radius * np.sin(start_angle))
            end_point = (center[0] + radius * np.cos(end_angle),
                          center[1] + radius * np.sin(end_angle))
            
            # Create points along the arc
            num_points = 30  # Enough points for smooth curves
            theta = np.linspace(start_angle, end_angle, num_points)
            arc_points = [(center[0] + radius * np.cos(t), 
                          center[1] + radius * np.sin(t)) for t in theta]
            
            arcs.append({
                'points': arc_points,
                'start': start_point,
                'end': end_point,
                'center': center,
                'radius': radius,
                'start_angle': start_angle,
                'end_angle': end_angle
            })
    
    print(f"Found {len(arcs)} arcs")
    
    # Now we need to connect these arcs in the right order
    ordered_points = []
    
    # Start with the first arc
    current_arc = arcs[0]
    ordered_points.extend(current_arc['points'])
    used_arcs = [0]
    
    # Find and connect remaining arcs
    while len(used_arcs) < len(arcs):
        current_end = ordered_points[-1]
        
        # Find the arc that starts closest to our current end point
        best_arc_idx = None
        best_distance = float('inf')
        reverse_arc = False
        
        for i, arc in enumerate(arcs):
            if i in used_arcs:
                continue
                
            # Check distance to start point
            dist_to_start = np.sqrt((arc['start'][0] - current_end[0])**2 + 
                                   (arc['start'][1] - current_end[1])**2)
            # Check distance to end point (in case arc needs reversing)
            dist_to_end = np.sqrt((arc['end'][0] - current_end[0])**2 + 
                                 (arc['end'][1] - current_end[1])**2)
            
            if dist_to_start < best_distance:
                best_distance = dist_to_start
                best_arc_idx = i
                reverse_arc = False
            
            if dist_to_end < best_distance:
                best_distance = dist_to_end
                best_arc_idx = i
                reverse_arc = True
        
        # Add the best matching arc
        if best_arc_idx is not None:
            arc_points = arcs[best_arc_idx]['points']
            if reverse_arc:
                arc_points = arc_points[::-1]
            
            # Skip the first point to avoid duplication
            if best_distance < 0.001:  # If points are very close
                ordered_points.extend(arc_points[1:])
            else:
                ordered_points.extend(arc_points)
            
            used_arcs.append(best_arc_idx)
    
    # Close the polygon if needed
    if np.sqrt((ordered_points[0][0] - ordered_points[-1][0])**2 + 
               (ordered_points[0][1] - ordered_points[-1][1])**2) > 0.001:
        ordered_points.append(ordered_points[0])
    
    # Create the polygon
    electrode_polygon = Polygon(ordered_points[:-1])  # Remove duplicate closing point
    
    # Verify the polygon
    print(f"Created Shapely geometry: {type(electrode_polygon).__name__}")
    print(f"Geometry is valid: {electrode_polygon.is_valid}")
    print(f"Geometry bounds: {electrode_polygon.bounds}")
    
    return electrode_polygon, ordered_points

def find_c_shape_opening(electrode_polygon):
    """
    Find the approximate center of the C-shape opening.
    This helps us position the droplet inside the C rather than outside.
    """
    bounds = electrode_polygon.bounds
    
    # The C-shape opening is typically where there's the largest gap
    # Let's analyze the polygon to find this
    coords = list(electrode_polygon.exterior.coords)
    
    # Find the centroid of the electrode
    centroid = electrode_polygon.centroid
    
    # For a C-shape, the opening center is typically offset from the centroid
    # in the direction where the C "opens"
    
    # Let's find the approximate opening by looking for the largest gap
    # between vertices
    max_gap = 0
    gap_center = None
    
    for i in range(len(coords) - 1):
        # Calculate distance between non-adjacent vertices
        for j in range(i + 2, len(coords) - 1):
            if abs(i - j) > len(coords) // 3:  # Only consider vertices far apart
                dist = np.sqrt((coords[i][0] - coords[j][0])**2 + 
                              (coords[i][1] - coords[j][1])**2)
                if dist > max_gap:
                    max_gap = dist
                    gap_center = ((coords[i][0] + coords[j][0]) / 2,
                                 (coords[i][1] + coords[j][1]) / 2)
    
    # If we found a gap center, use it; otherwise estimate
    if gap_center:
        # Move slightly inward from the gap center
        direction_to_centroid = (centroid.x - gap_center[0], 
                                centroid.y - gap_center[1])
        norm = np.sqrt(direction_to_centroid[0]**2 + direction_to_centroid[1]**2)
        if norm > 0:
            offset = 0.045  # Move 50 micrometers inward
            opening_center = (gap_center[0] + offset * direction_to_centroid[0] / norm,
                            gap_center[1] + offset * direction_to_centroid[1] / norm)
        else:
            opening_center = gap_center
    else:
        # Fallback: use centroid with offset
        opening_center = (centroid.x, centroid.y)
    
    return opening_center

def calculate_electrode_gap_distance(droplet_center, droplet_radius, electrode_polygon):
    """
    Calculate the minimum distance from the electrode edge to the droplet edge
    in the non-electrode area. This tells us how far the droplet extends beyond
    the electrode into the substrate region.
    """
    # Create the droplet
    droplet = Point(droplet_center).buffer(droplet_radius)
    
    # Get the part of the droplet that's NOT overlapping the electrode
    non_electrode_part = droplet.difference(electrode_polygon)
    
    if non_electrode_part.is_empty:
        return 0, None, None
    
    # Find the closest point on the electrode boundary to the non-electrode part
    min_distance = float('inf')
    closest_electrode_point = None
    closest_droplet_point = None
    
    # Sample points along the electrode boundary
    electrode_boundary = electrode_polygon.boundary
    
    # For the non-electrode part of the droplet, find its boundary points
    if hasattr(non_electrode_part, 'boundary'):
        # Use Shapely's nearest_points function
        nearest_pts = nearest_points(electrode_boundary, non_electrode_part.boundary)
        closest_electrode_point = nearest_pts[0]
        closest_droplet_point = nearest_pts[1]
        min_distance = closest_electrode_point.distance(closest_droplet_point)
    
    return min_distance, closest_electrode_point, closest_droplet_point

def find_optimal_droplet_inside_c(electrode_polygon, target_ratio=0.5, droplet_radius=0.045):
    """
    Find the droplet position INSIDE the C-shape opening that achieves A1:A2 = 1:2.
    """
    # Find the C-shape opening center
    opening_center = find_c_shape_opening(electrode_polygon)
    
    # Create a search grid centered on the opening
    search_range = 0.08  # Search within 80 micrometers
    grid_density = 30    # Number of points in each direction
    
    x_range = np.linspace(opening_center[0] - search_range, 
                         opening_center[0] + search_range, grid_density)
    y_range = np.linspace(opening_center[1] - search_range, 
                         opening_center[1] + search_range, grid_density)
    
    best_position = None
    best_ratio_error = float('inf')
    best_values = None
    best_gap_distance = None
    
    # Store all results for visualization
    results = []
    
    for x in x_range:
        for y in y_range:
            # Create droplet at this position
            droplet = Point(x, y).buffer(droplet_radius)
            
            # Calculate areas
            A1 = droplet.intersection(electrode_polygon).area
            A2 = droplet.area - A1
            
            # Only consider positions where the droplet is partially inside the C
            # (not completely inside the electrode)
            if A2 > 0 and A1 > 0:
                ratio = A1 / A2
                ratio_error = abs(ratio - target_ratio)
                
                # Calculate gap distance
                gap_dist, _, _ = calculate_electrode_gap_distance((x, y), 
                                                                 droplet_radius, 
                                                                 electrode_polygon)
                
                results.append({
                    'position': (x, y),
                    'A1': A1,
                    'A2': A2,
                    'ratio': ratio,
                    'error': ratio_error,
                    'gap_distance': gap_dist
                })
                
                if ratio_error < best_ratio_error:
                    best_ratio_error = ratio_error
                    best_position = (x, y)
                    best_values = (A1, A2, ratio)
                    best_gap_distance = gap_dist
    
    return best_position, best_values, results, best_gap_distance

def visualize_inside_c_analysis(dxf_path, droplet_radius=0.045):
    """
    Complete visualization with droplet INSIDE the C-shape and gap distance measurement.
    """
    print(f"Opening DXF file: {dxf_path}")
    print(f"\nSearching for optimal position INSIDE the C-shape opening")
    print(f"Target: A1:A2 = 1:2 (A1/A2 = 0.5) for 2:1 capacitance ratio\n")
    
    # Read DXF file
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()
    
    # Extract electrode geometry
    electrode_polygon, electrode_points = extract_c_shape_from_arcs(msp)
    
    # Find optimal position inside the C
    optimal_pos, (A1, A2, ratio), all_results, gap_distance = find_optimal_droplet_inside_c(
        electrode_polygon, target_ratio=0.5, droplet_radius=droplet_radius
    )
    
    # Calculate detailed gap information
    gap_dist, electrode_pt, droplet_pt = calculate_electrode_gap_distance(
        optimal_pos, droplet_radius, electrode_polygon
    )
    
    # Create figure
    fig = plt.figure(figsize=(18, 10))
    
    # Main plot: Detailed view with measurements
    ax_main = plt.subplot(121)
    
    # Plot electrode
    electrode_x = [p[0] for p in electrode_points]
    electrode_y = [p[1] for p in electrode_points]
    ax_main.fill(electrode_x, electrode_y, color='red', alpha=0.3, 
                label='C-shaped Electrode')
    ax_main.plot(electrode_x, electrode_y, 'r-', linewidth=3)
    
    # Plot optimal droplet
    droplet = Point(optimal_pos).buffer(droplet_radius)
    droplet_x, droplet_y = droplet.exterior.xy
    
    # Color-code the droplet regions
    # A1 part (overlapping electrode)
    intersection = droplet.intersection(electrode_polygon)
    if not intersection.is_empty:
        if hasattr(intersection, 'exterior'):
            ix, iy = intersection.exterior.xy
            ax_main.fill(ix, iy, color='darkred', alpha=0.6, 
                        label=f'A1 = {A1:.4f} mm²')
    
    # A2 part (non-electrode)
    difference = droplet.difference(electrode_polygon)
    if not difference.is_empty:
        if hasattr(difference, 'exterior'):
            dx, dy = difference.exterior.xy
            ax_main.fill(dx, dy, color='green', alpha=0.6,
                        label=f'A2 = {A2:.4f} mm²')
    
    # Droplet outline
    ax_main.plot(droplet_x, droplet_y, 'b-', linewidth=2, 
                label='Droplet outline')
    ax_main.plot(optimal_pos[0], optimal_pos[1], 'b+', markersize=15, 
                markeredgewidth=3, label='Droplet center')
    
    # Draw and label the gap distance
    if electrode_pt and droplet_pt:
        # Draw the measurement line
        ax_main.plot([electrode_pt.x, droplet_pt.x], 
                    [electrode_pt.y, droplet_pt.y], 
                    'k--', linewidth=2, label=f'Gap = {gap_dist*1000:.1f} μm')
        
        # Add measurement points
        ax_main.plot(electrode_pt.x, electrode_pt.y, 'ko', markersize=8)
        ax_main.plot(droplet_pt.x, droplet_pt.y, 'ko', markersize=8)
        
        # Add text label for the distance
        mid_x = (electrode_pt.x + droplet_pt.x) / 2
        mid_y = (electrode_pt.y + droplet_pt.y) / 2

    
    # Add info box
    info_text = f'Position: ({optimal_pos[0]:.3f}, {optimal_pos[1]:.3f}) mm\n'
    info_text += f'A1/A2 = {ratio:.3f} (target: 0.5)\n'
    info_text += f'Gap distance: {gap_dist*1000:.1f} μm\n'
    info_text += f'Droplet radius: {droplet_radius*1000:.0f} μm'
    
    ax_main.text(0.02, 0.98, info_text, transform=ax_main.transAxes,
                verticalalignment='top', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax_main.set_title('Droplet Inside C-Shape with Gap Measurement', fontsize=14)
    ax_main.legend(loc='lower right')
    ax_main.axis('equal')
    ax_main.grid(True, alpha=0.3)
    ax_main.set_xlabel('x (mm)')
    ax_main.set_ylabel('y (mm)')
    
    # Zoom in on the region of interest
    zoom_margin = 0.15
    ax_main.set_xlim(optimal_pos[0] - zoom_margin, optimal_pos[0] + zoom_margin)
    ax_main.set_ylim(optimal_pos[1] - zoom_margin, optimal_pos[1] + zoom_margin)
    
    # Heat map plot
    ax_heat = plt.subplot(122)
    
    # Extract positions and ratios
    positions = [r['position'] for r in all_results]
    ratios = [r['ratio'] for r in all_results]
    
    if positions:
        x_pos = [p[0] for p in positions]
        y_pos = [p[1] for p in positions]
        
        # Create interpolated grid
        xi = np.linspace(min(x_pos), max(x_pos), 100)
        yi = np.linspace(min(y_pos), max(y_pos), 100)
        Xi, Yi = np.meshgrid(xi, yi)
        Zi = griddata((x_pos, y_pos), ratios, (Xi, Yi), method='cubic')
        
        # Plot heat map
        im = ax_heat.contourf(Xi, Yi, Zi, levels=20, cmap='RdYlGn_r', alpha=0.8)
        
        # Add contour for target ratio
        ax_heat.contour(Xi, Yi, Zi, levels=[0.5], colors='blue', linewidths=3,
                       linestyles='--', alpha=1.0)
        
        # Plot electrode outline
        ax_heat.plot(electrode_x, electrode_y, 'k-', linewidth=2)
        
        # Mark optimal position
        ax_heat.plot(optimal_pos[0], optimal_pos[1], 'b*', markersize=20,
                    markeredgecolor='white', markeredgewidth=1)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax_heat)
        cbar.set_label('A1/A2 Ratio', fontsize=11)
        cbar.ax.axhline(y=0.5, color='blue', linestyle='--', linewidth=2)
        
        ax_heat.set_title('A1/A2 Ratio Distribution Inside C-Shape', fontsize=14)
        ax_heat.axis('equal')
        ax_heat.grid(True, alpha=0.3)
        ax_heat.set_xlabel('x (mm)')
        ax_heat.set_ylabel('y (mm)')
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed results
    print(f"\n{'='*60}")
    print(f"RESULTS: Droplet Positioned INSIDE C-Shape Opening")
    print(f"{'='*60}")
    print(f"Droplet radius: {droplet_radius*1000:.0f} μm ({droplet_radius*2000:.0f} μm diameter)")
    print(f"Optimal position: ({optimal_pos[0]:.4f}, {optimal_pos[1]:.4f}) mm")
    print(f"\nArea Analysis:")
    print(f"  A1 (over electrode):    {A1:.6f} mm² ← SMALLER")
    print(f"  A2 (over non-electrode): {A2:.6f} mm² ← LARGER")
    print(f"  A1:A2 ratio = 1:{A2/A1:.2f}")
    print(f"  A1/A2 = {ratio:.4f} (target: 0.500)")
    print(f"\nGap Distance Measurement:")
    print(f"  Minimum distance from electrode edge to droplet edge")
    print(f"  in non-electrode region: {gap_dist*1000:.1f} μm")
    print(f"\nThis gap distance represents how far the droplet extends")
    print(f"beyond the electrode boundary into the substrate region,")
    print(f"creating the bridge necessary for the 2:1 capacitance ratio.")

if __name__ == "__main__":
    dxf_path = "cshape.DXF"
    
    # Test with 50 μm radius (100 μm diameter) droplet
    droplet_radius = 0.045  # in mm
    
    visualize_inside_c_analysis(dxf_path, droplet_radius)
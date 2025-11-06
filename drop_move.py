"""
EWOD one-shot force (small-α, Eq. 9) — chevron from DXF, µm→m
DXF loading matches the Shapely approach: collects LINE/ARC (and POLYLINE via
virtual_entities), buffers+unions into a single polygon (holes kept).
Normals are drawn only on the droplet rim that lies over the electrode.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path

import ezdxf
from shapely.geometry import Point as SPoint, LineString, Polygon as SPolygon, MultiPolygon
from shapely.ops import unary_union, polygonize
from shapely.affinity import scale as shp_scale

from typing import Tuple, List, Optional

CONFIG = {
    "dxf_path": "cresent_half_sun_2.dxf",  # in um !
    "voltage": 60.0,              # Vs
    "radius": 25e-6,              # m (50 µm)
    "overlap": 0.10,              # fraction of radius beyond apex (0..1)
    "theta0_deg": 115.0,          # deg (Young angle)
    "epsr": 3.36,                 # dielectric relative permittivity
    "d_dielectric": 3.1e-7,       # m
    "alpha_deg": 9,             # deg; hysteresis α (0 = ignore)
    "npts": 2000,                  # samples along droplet rim
    "show_local_arrows": True,    # show orange normals on actuated arc
    "apex_dir_deg": 0.0,          # 0°=+X (chevron opens right), 90°=+Y, etc.
    # DXF-to-polygon options (units are µm here; converted to meters inside)
    "buffer_um": 0.1,             # small buffer to close tiny gaps between segments
    "simplify_um": 0.05,          # topology-preserving simplify tolerance for polygon
    "arc_samples": 64,   
    "target_layer": "0", 
    "placement_mode": "click", #apex, click 
    "manual_xy_um": (None, None),    
    "C1_per_area": 1.38e-4,   # F/m^2 (electrode side)
    "C2_per_area": 1.71e-4,   # F/m^2 (non-electrode side)
    "use_vrms": True,                                                                                          
}
# -------------------------------
# Physical constants
GAMMA = 0.072      # N/m (surface tension)
EPS0  = 8.854e-12  # F/m (vacuum permittivity)

def _um_to_m(arr):
    return np.asarray(arr, dtype=float) * 1e-6

def _m_to_um(x):
    return np.asarray(x, dtype=float) * 1e6

# ---------- DXF → Shapely polygon ----------
def _sample_arc(center, radius, start_deg, end_deg, n):
    """Return Nx2 array of arc points (DXF units, no scaling)."""
    c = np.asarray([center[0], center[1]], dtype=float)
    a0 = np.radians(float(start_deg))
    a1 = np.radians(float(end_deg))
    if a1 < a0:
        a1 += 2*np.pi
    t = np.linspace(a0, a1, max(2, int(n)))
    xy = np.column_stack([np.cos(t), np.sin(t)]) * float(radius) + c
    return xy

def _lines_from_virtual_poly(ent, arc_samples=64):
    """Expand LWPOLYLINE/POLYLINE via virtual_entities() → list of LineStrings (DXF units)."""
    out = []
    try:
        for seg in ent.virtual_entities():
            if seg.dxftype() == "LINE":
                p0 = (float(seg.dxf.start.x), float(seg.dxf.start.y))
                p1 = (float(seg.dxf.end.x),   float(seg.dxf.end.y))
                out.append(LineString([p0, p1]))
            elif seg.dxftype() == "ARC":
                c = seg.dxf.center
                r = float(seg.dxf.radius)
                sd = float(seg.dxf.start_angle)
                ed = float(seg.dxf.end_angle)
                pts = _sample_arc(c, r, sd, ed, arc_samples)
                out.append(LineString([(float(x), float(y)) for x, y in pts]))
    except Exception:
        pass
    return out

def pick_point_um(exterior_m: np.ndarray, holes_m: List[np.ndarray], pad_um: float = 60.0):
    """
    Show the electrode only and let the user click once to choose the droplet center (in µm).
    Returns (x_um, y_um).
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    # Draw electrode (even-odd fill so holes show correctly)
    path = polygon_path_with_holes(exterior_m, holes_m)
    patch = PathPatch(path, facecolor='lightgray', edgecolor='black', alpha=0.45, linewidth=1.0)
    try:
        patch.set_fillrule('evenodd')
    except Exception:
        pass
    ax.add_patch(patch)

    # Limits in µm
    ext_um = _m_to_um(exterior_m)
    xmin, xmax = ext_um[:,0].min(), ext_um[:,0].max()
    ymin, ymax = ext_um[:,1].min(), ext_um[:,1].max()
    ax.set_xlim(xmin - pad_um, xmax + pad_um)
    ax.set_ylim(ymin - pad_um, ymax + pad_um)

    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.25)
    ax.set_xlabel('X (µm)'); ax.set_ylabel('Y (µm)')
    ax.set_title('place droplet center')

    plt.draw()
    pts = plt.ginput(1, timeout=-1)   # one click, wait indefinitely
    plt.close(fig)

    if not pts:
        raise RuntimeError("No point picked.")
    return pts[0]  # (x_um, y_um)

def get_droplet_from_config(cfg, apex_m, exterior_m, holes_m):
    """
    Returns a Droplet placed according to CONFIG['placement_mode'].
    """
    mode = str(cfg.get("placement_mode", "apex")).lower()
    R = cfg["radius"]

    if mode == "apex":
        return Droplet.place_at_apex(apex_m, R, cfg["overlap"], cfg.get("apex_dir_deg", 0.0))

    elif mode == "manual_xy_um":
        x_um, y_um = cfg.get("manual_xy_um", (None, None))
        if x_um is None or y_um is None:
            raise ValueError("placement_mode='manual_xy_um' requires CONFIG['manual_xy_um']=(x_um, y_um).")
        cx_m, cy_m = _um_to_m([x_um, y_um])
        return Droplet(cx_m, cy_m, R)

    elif mode == "click":
        x_um, y_um = pick_point_um(exterior_m, holes_m)
        cx_m, cy_m = _um_to_m([x_um, y_um])
        return Droplet(cx_m, cy_m, R)

    else:
        raise ValueError(f"Unknown placement_mode: {mode}")

def dxf_to_electrode_polygon(dxf_path: str,
                             buffer_um: float = 0.5,
                             simplify_um: float = 0.0,   # <- safer default
                             arc_samples: int = 128) -> Tuple[SPolygon, np.ndarray, List[np.ndarray], np.ndarray]:
    from shapely.ops import unary_union, polygonize
    from shapely.geometry import Polygon as SPolygon, Point as SPoint, LineString

    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()

    segments: List[LineString] = []
    target = CONFIG.get("target_layer", None)  # set to None to read all layers

    # Collect linework (LINES, ARCS, and exploded LWPOLYLINE/POLYLINE)
    for e in msp:
        try:
            if target is not None and str(e.dxf.layer) != str(target):
                continue
            dt = e.dxftype()
            if dt == "LINE":
                s = e.dxf.start; t = e.dxf.end
                segments.append(LineString([(float(s[0]), float(s[1])),
                                            (float(t[0]), float(t[1]))]))
            elif dt == "ARC":
                c = e.dxf.center
                r = float(e.dxf.radius)
                sd = float(e.dxf.start_angle); ed = float(e.dxf.end_angle)
                pts = _sample_arc(c, r, sd, ed, arc_samples)
                segments.append(LineString([(float(x), float(y)) for x, y in pts]))
            elif dt in ("LWPOLYLINE", "POLYLINE"):
                segments.extend(_lines_from_virtual_poly(e, arc_samples=arc_samples))
        except Exception:
            continue

    if not segments:
        raise ValueError("No LINE/ARC/POLYLINE geometry found in DXF (check layer filter).")
    merged = unary_union(segments)  # µm

    # Snap first to close near-misses, then buffer to fill
    if buffer_um and buffer_um > 0:
        from shapely.ops import snap
        merged = snap(merged, merged, buffer_um*0.5)
        filled = merged.buffer(buffer_um, cap_style=2, join_style=2)
    else:
        filled = merged

    from shapely.geometry import Polygon as SPolygon, MultiPolygon
    if isinstance(filled, (SPolygon, MultiPolygon)):
        polys = list(filled.geoms) if isinstance(filled, MultiPolygon) else [filled]
    else:
        from shapely.ops import polygonize
        polys = list(polygonize(filled))

    if not polys:
        raise ValueError("No closed polygon found after buffering — increase CONFIG['buffer_um'].")
    outer_um = max(polys, key=lambda p: p.area)
    hole_ums = [p for p in polys if (p is not outer_um and outer_um.contains(p))]
    poly_um = SPolygon(outer_um.exterior.coords, [h.exterior.coords for h in hole_ums])

    if not poly_um.is_valid:
        poly_um = poly_um.buffer(0.0)

    if simplify_um and simplify_um > 0:
        poly_um = poly_um.simplify(simplify_um, preserve_topology=True)

    # Convert to meters
    ext_um = np.asarray(poly_um.exterior.coords, dtype=float)
    ext_m = _um_to_m(ext_um)
    holes_m: List[np.ndarray] = [_um_to_m(np.asarray(r.coords, dtype=float)) for r in poly_um.interiors]
    poly_m = SPolygon(ext_m, holes_m)

    # ---- Debug prints (µm units for readability)
    bx = poly_um.bounds
    print(f"[DXF] segments: {len(segments)}")
    # print(f"[DXF] closed loops found: {len(loops)} | holes kept: {len(hole_ums)}")
    print(f"[DXF] bbox (µm): xmin={bx[0]:.2f}, ymin={bx[1]:.2f}, xmax={bx[2]:.2f}, ymax={bx[3]:.2f}")
    print(f"[DXF] outer area (µm^2): {outer_um.area:.2f}")

    # Apex detection
    apex_m = None
    for e in msp.query('POINT[layer=="APEX"]'):
        apex_m = _um_to_m([e.dxf.location.x, e.dxf.location.y]); break
    if apex_m is None:
        ang = np.radians(CONFIG.get("apex_dir_deg", 0.0))
        u = np.array([np.cos(ang), np.sin(ang)], dtype=float)
        all_coords = np.vstack([ext_m] + [h for h in holes_m if len(h) > 0])
        idx = int(np.argmin(all_coords @ u))
        apex_m = np.asarray(all_coords[idx], dtype=float)

    return poly_m, ext_m, holes_m, apex_m

def droplet_disc(droplet, resolution=256):
    return SPoint(droplet.cx, droplet.cy).buffer(droplet.R, resolution=resolution)

def shapely_to_path(geom):
    if geom.is_empty:
        return None

    def poly_to_verts_codes(poly: SPolygon):
        ext = np.asarray(poly.exterior.coords)
        verts = [(ext[0,0], ext[0,1])]
        codes = [Path.MOVETO]
        for p in ext[1:]:
            verts.append((p[0], p[1])); codes.append(Path.LINETO)
        verts.append((ext[0,0], ext[0,1])); codes.append(Path.CLOSEPOLY)
        for ring in poly.interiors:
            r = np.asarray(ring.coords)
            verts.append((r[0,0], r[0,1])); codes.append(Path.MOVETO)
            for p in r[1:]:
                verts.append((p[0], p[1])); codes.append(Path.LINETO)
            verts.append((r[0,0], r[0,1])); codes.append(Path.CLOSEPOLY)
        return verts, codes

    verts_all, codes_all = [], []
    if isinstance(geom, SPolygon):
        v, c = poly_to_verts_codes(geom); verts_all += v; codes_all += c
    elif isinstance(geom, MultiPolygon):
        for poly in geom.geoms:
            v, c = poly_to_verts_codes(poly); verts_all += v; codes_all += c

    return Path(verts_all, codes_all)

def shapely_to_path_um(geom):
    """Convert a Shapely geom in meters → micrometers and return a Matplotlib Path."""
    if geom.is_empty:
        return None
    geom_um = shp_scale(geom, xfact=1e6, yfact=1e6, origin=(0, 0))
    return shapely_to_path(geom_um)

# ---------- Physics ----------
class Droplet:
    def __init__(self, cx: float, cy: float, R: float):
        self.cx, self.cy, self.R = float(cx), float(cy), float(R)

    @staticmethod
    def place_at_apex(apex_xy, R, overlap_fraction, apex_dir_deg=0.0):
        """
        Place center so the rim extends 'overlap_fraction * R' past the apex
        in the +apex_dir_deg direction. overlap=0.10 → 10% of the radius past the apex.
        """
        overlap = float(overlap_fraction) * R
        center_offset = R - overlap
        ang = np.radians(apex_dir_deg)
        ux, uy = np.cos(ang), np.sin(ang)
        return Droplet(apex_xy[0] + ux*center_offset, apex_xy[1] + uy*center_offset, R)

    def circle_points_and_normals(self, n: int):
        a = np.linspace(0, 2*np.pi, n, endpoint=False)
        pts   = np.column_stack((self.cx + self.R*np.cos(a), self.cy + self.R*np.sin(a)))
        norms = np.column_stack((np.cos(a), np.sin(a)))  # outward normals
        return pts, norms

class EWODModel:
    def __init__(self, theta0_deg: float, epsr: float, d_dielectric: float, alpha_deg: float):
        self.theta0 = np.radians(theta0_deg)
        self.alpha  = np.radians(max(0.0, alpha_deg))
        self.epsr = float(epsr)
        self.d_dielectric = float(d_dielectric)

    def _capacitance_per_area(self) -> float:
        Ceff_1 = EPS0 * self.epsr / self.d_dielectric
        Ceff_2 = 3.52e-5 
        print(f"Effective C' dummy: {Ceff_1}")
        print(f"Effective C' real: {Ceff_2}")        
        return Ceff_2
    
    def theta_of_V(self, V: float) -> float:
        # cosθ(V) = cosθ0 + (C/(2γ)) V^2  (no saturation)
        C = self._capacitance_per_area()
        cos_th = np.cos(self.theta0) + (C/(2.0*GAMMA))*V*V
        cos_th = float(np.clip(cos_th, -1.0, 1.0))
        return float(np.arccos(cos_th))

    def projection_vector_e(self, droplet: Droplet, electrode_poly: SPolygon, npts: int):
        """
        Build geometry-only projection vector e:
        - Sample the droplet rim at npts points.
        - Keep only samples that lie over the electrode polygon (Shapely .covers()).
        - Sum outward normals * arc length over those samples.
        """
        pts, norms = droplet.circle_points_and_normals(npts)
        dl = 2.0*np.pi*droplet.R/npts
        mask = np.array([electrode_poly.covers(SPoint(float(p[0]), float(p[1])))
                         for p in pts], dtype=bool)
        e_vec = (norms[mask] * dl).sum(axis=0) if np.any(mask) else np.zeros(2)
        local_normals = np.zeros_like(norms)
        local_normals[mask] = norms[mask]
        return e_vec, local_normals

    def force_eq9_from_theta(self, thetaV_rad: float, e_vec: np.ndarray):
        """
        Strict Berthier Eq. 9 using a provided θ(V).
        No capacitance or Young–Lippmann inside this function.
        """
        cosV, sinV = np.cos(thetaV_rad), np.sin(thetaV_rad)
        cos0, sin0 = np.cos(self.theta0), np.sin(self.theta0)
        B = (cosV - cos0) - self.alpha*(cosV + sinV - cos0 + sin0)
        moving = (B > 0.0) and (np.linalg.norm(e_vec) > 0.0)
        F = GAMMA * B * e_vec if moving else np.zeros(2)
        return F, {"thetaV_deg": np.degrees(thetaV_rad), "electrocapillary": B, "moving": moving}


# ---------- Drawing ----------
def polygon_path_with_holes(exterior_m: np.ndarray, holes_m: List[np.ndarray]) -> Path:
    # convert to micrometers for plotting
    ext = _m_to_um(exterior_m)
    holes = [_m_to_um(h) for h in holes_m]

    verts, codes = [], []

    def add_loop(loop_um):
        L = loop_um
        if not np.allclose(L[0], L[-1]):
            L = np.vstack([L, L[0]])
        verts.append((L[0,0], L[0,1])); codes.append(Path.MOVETO)
        for p in L[1:]:
            verts.append((p[0], p[1])); codes.append(Path.LINETO)
        verts.append((L[0,0], L[0,1])); codes.append(Path.CLOSEPOLY)

    add_loop(ext)
    for h in holes:
        if len(h) >= 3:
            add_loop(h)

    return Path(verts, codes)

class AreaFractionEngine:
    """
    Computes area fractions from actual geometry.
    """
    def __init__(self, electrode_poly: SPolygon, res: int = 256):
        self.electrode_poly = electrode_poly
        self.res = res

    def compute(self, droplet: 'Droplet'):
        disc = droplet_disc(droplet, resolution=self.res)
        A_tot = disc.area
        A_elec = disc.intersection(self.electrode_poly).area
        A_elec = max(0.0, min(A_tot, A_elec))
        A_non  = max(0.0, A_tot - A_elec)
        f_elec = 0.0 if A_tot <= 0 else A_elec / A_tot
        return {
            "disc": disc,
            "over_geom": disc.intersection(self.electrode_poly),
            "non_geom":  disc.difference(self.electrode_poly),
            "A_tot": A_tot,
            "A_elec": A_elec,
            "A_non": A_non,
            "f_elec": f_elec,
            "f_non": 1.0 - f_elec,
        }

class EWODEnergyModel:
    """
    Series combine using area fractions → Ceff'' → Young–Lippmann → bracket → force.
    """
    def __init__(self, theta0_deg: float, alpha_deg: float, C1pp: float, C2pp: float, gamma: float = GAMMA):
        self.theta0_deg = float(theta0_deg)
        self.alpha_deg  = float(alpha_deg)
        self.C1pp = float(C1pp)  # electrode side per-area capacitance
        self.C2pp = float(C2pp)  # non-electrode side per-area capacitance
        self.gamma = float(gamma)

    @staticmethod
    def _ceff_from_fractions(f_elec: float, C1pp: float, C2pp: float, eps: float = 1e-9) -> float:
        f = min(1.0 - eps, max(eps, float(f_elec)))
        # C_eff'' = 1 / (1/(f*C1'') + 1/((1-f)*C2''))
        return 1.0 / (1.0/(f*C1pp) + 1.0/((1.0 - f)*C2pp))

    def theta_of_V(self, V: float, f_elec: float) -> float:
        """Return θ(V) in radians using Young–Lippmann with the fraction-based Ceff''."""
        Ceff_pp = self._ceff_from_fractions(f_elec, self.C1pp, self.C2pp)
        cos0 = np.cos(np.radians(self.theta0_deg))
        cosV = cos0 + (Ceff_pp/(2.0*self.gamma)) * (V*V)
        cosV = float(np.clip(cosV, -1.0, 1.0))
        return float(np.arccos(cosV)), Ceff_pp

    def electrocap_bracket(self, thetaV_rad: float) -> float:
        """
        (cosθV - cosθ0) - α*(cosθV + sinθV - cosθ0 + sinθ0)
        """
        cosV, sinV = np.cos(thetaV_rad), np.sin(thetaV_rad)
        th0 = np.radians(self.theta0_deg)
        cos0, sin0 = np.cos(th0), np.sin(th0)
        alpha = np.radians(max(0.0, self.alpha_deg))
        return (cosV - cos0) - alpha * (cosV + sinV - cos0 + sin0)

    def solve(self, V: float, f_elec: float, e_vec: np.ndarray):
        """
        One shot: fractions → Ceff'' → θ(V) → bracket → F.
        """
        thetaV, Ceff_pp = self.theta_of_V(V, f_elec)
        B = self.electrocap_bracket(thetaV)
        moving = (B > 0.0) and (np.linalg.norm(e_vec) > 0.0)
        F = self.gamma * B * e_vec if moving else np.zeros(2)
        return {
            "Ceff_pp": Ceff_pp,
            "thetaV_rad": thetaV,
            "thetaV_deg": np.degrees(thetaV),
            "B": B,
            "F": F,
            "Fmag": float(np.linalg.norm(F)),
            "moving": moving,
        }


class Visualizer:
    @staticmethod
    def plot(electrode_poly: SPolygon, exterior_m: np.ndarray, holes_m: List[np.ndarray],
             apex: np.ndarray, droplet: Droplet, e_vec: np.ndarray, F: np.ndarray,
             local_normals: np.ndarray, voltage: float, show_local_arrows: bool, radius: float):

        um = 1e6
        fig, ax = plt.subplots(figsize=(10, 8))

        # Electrode (even-odd fill: holes respected)
        path = polygon_path_with_holes(exterior_m, holes_m)
        patch = PathPatch(path, facecolor='gold' if voltage>0 else 'lightgray',
                          edgecolor='black', alpha=0.45, linewidth=1.0, zorder=1)
        try:
            patch.set_fillrule('evenodd')
        except Exception:
            pass
        ax.add_patch(patch)

        # Label
        allp = _m_to_um(np.vstack([exterior_m] + holes_m if holes_m else [exterior_m]))
        c = np.mean(allp, axis=0)
        ax.text(c[0], c[1], f'{voltage:.0f} V', ha='center', va='center', fontsize=10, zorder=2)

        # Apex + droplet
        ext_um_dbg = _m_to_um(exterior_m)
        ax.plot(ext_um_dbg[:,0], ext_um_dbg[:,1], lw=2.0, zorder=10) 
        ax.add_patch(Circle((droplet.cx*um, droplet.cy*um), droplet.R*um,
                            fill=False, edgecolor='blue', linewidth=2.0, zorder=4))

        # Bounds + scaling
        xmin, ymin, xmax, ymax = _m_to_um(np.array(electrode_poly.bounds))

        pad = 60.0
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
        diag_um = float(np.hypot((xmax - xmin), (ymax - ymin)))

        # Local normals (only where mask True)
        if show_local_arrows and np.any(local_normals):
            n = len(local_normals)
            pts, _ = droplet.circle_points_and_normals(n)
            pts_um = _m_to_um(pts)
            stride = max(1, n // 64)
            Lloc_um = 0.12 * droplet.R * um
            for i in range(0, n, stride):
                nx, ny = local_normals[i]
                if nx == 0 and ny == 0: continue
                ax.arrow(pts_um[i,0], pts_um[i,1],
                         nx*Lloc_um, ny*Lloc_um,
                         head_width=1.0, head_length=0.6,
                         fc='orange', ec='orange', alpha=0.9,
                         linewidth=0.8, zorder=5)

        # Net force (auto-scaled)
        Fmag = float(np.linalg.norm(F))
        if Fmag > 0.0:
            L_um = 0.25 * diag_um
            s_net = L_um / max(Fmag, 1e-30)
            ax.arrow(droplet.cx*um, droplet.cy*um, F[0]*s_net, F[1]*s_net,
                     width=1.5, head_width=6, head_length=4, fc='red', ec='darkred',
                     zorder=6, linewidth=1.5)

        # Info box
        theta_deg = float(np.degrees(np.arctan2(F[1], F[0]))) if Fmag>0 else 0.0
        ax.text(0.02, 0.98,
                (f'|e|={np.linalg.norm(e_vec):.3e} m\n'
                 f'|F_R| = {Fmag*1e6:.2f} µN\nF_x = {F[0]*1e6:.2f} µN\nF_y = {F[1]*1e6:.2f} µN\n'
                 f'droplet radius: {radius*1e6}'
                 ),
                transform=ax.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6), zorder=7)

        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.25)
        ax.set_xlabel('X (µm)'); ax.set_ylabel('Y (µm)')
        ax.set_title('Electrocap Force Pull Over Electrode')
        plt.tight_layout()
        plt.show()


class EnergyVisualizer:
    """
    Draws a second figure: blue=over-electrode, red=non-electrode, plus numbers.
    """
    @staticmethod
    def plot(exterior_m: np.ndarray,
             holes_m: List[np.ndarray],
             electrode_poly: SPolygon,
             droplet: 'Droplet',
             af_info: dict,
             result: dict,
             V_input: float,
             thetaV_deg=float):

        um = 1e6
        # Base electrode polygon (already using your µm path)
        fig, ax = plt.subplots(figsize=(10, 8))
        path_ele = polygon_path_with_holes(exterior_m, holes_m)
        patch_ele = PathPatch(path_ele, facecolor='lightgray', edgecolor='k', alpha=0.35, lw=1.0)
        try: patch_ele.set_fillrule('evenodd')
        except: pass
        ax.add_patch(patch_ele)

        # Over / non droplet parts (convert to µm for plotting)
        p_over = shapely_to_path_um(af_info["over_geom"])
        if p_over is not None:
            ax.add_patch(PathPatch(p_over, facecolor='royalblue', edgecolor='navy', alpha=0.45, lw=1.0))
        p_non = shapely_to_path_um(af_info["non_geom"])
        if p_non is not None:
            ax.add_patch(PathPatch(p_non, facecolor='tomato', edgecolor='firebrick', alpha=0.35, lw=1.0))

        # Full droplet rim
        ax.add_patch(Circle((droplet.cx*um, droplet.cy*um), droplet.R*um,
                            fill=False, edgecolor='blue', linewidth=1.8, zorder=4))

        # Force arrow (re-use geometry-only e_vec from your first model)
        F = result["F"]; Fmag = result["Fmag"]
        xmin, ymin, xmax, ymax = _m_to_um(np.array(electrode_poly.bounds))
        diag_um = float(np.hypot((xmax - xmin), (ymax - ymin)))
        if Fmag > 0.0:
            L_um = 0.25 * diag_um
            s_net = L_um / max(Fmag, 1e-30)
            ax.arrow(droplet.cx*um, droplet.cy*um, F[0]*s_net, F[1]*s_net,
                     width=1.5, head_width=6, head_length=4, fc='red', ec='darkred', lw=1.5)

        # Numbers box
        f_elec = af_info["f_elec"]; f_non = af_info["f_non"]
        A_elec = af_info["A_elec"];  A_non = af_info["A_non"]
        ax.text(0.02, 0.98,
                (f"V (rms) = {V_input:.2f} V\n"
                 f"Fractions: f_elec={f_elec:.3f}, f_non={f_non:.3f}\n"
                 f"A_elec={A_elec:.3e} m², A_non={A_non:.3e} m²\n"
                 f"C_eff''={result['Ceff_pp']:.3e} F/m²\n"
                 f"θ(V)={result['thetaV_deg']:.2f}°, θ0={thetaV_deg}°\n"
                 f"B(V)={result['B']:.6f}   |F|={Fmag*1e6:.2f} µN"),
                transform=ax.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.65))

        # View
        ext_um = _m_to_um(exterior_m)
        ax.set_xlim(ext_um[:,0].min()-60, ext_um[:,0].max()+60)
        ax.set_ylim(ext_um[:,1].min()-60, ext_um[:,1].max()+60)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.25)
        ax.set_xlabel('X (µm)'); ax.set_ylabel('Y (µm)')
        ax.set_title("Energy model: area fractions → Ceff'' → Young–Lippmann → force")
        plt.tight_layout()
        plt.show()

# ---------- Main ----------
def main():
    cfg = CONFIG

    # 1) Geometry from DXF (Shapely build like your other script)
    electrode_poly, ext_m, holes_m, apex_m = dxf_to_electrode_polygon(
        cfg["dxf_path"],
        buffer_um=cfg.get("buffer_um", 0.5),
        simplify_um=cfg.get("simplify_um", 0.05),
        arc_samples=cfg.get("arc_samples", 64),
    )

    # 2) Droplet: exact overlap past apex along apex_dir_deg
    droplet = get_droplet_from_config(cfg, apex_m, ext_m, holes_m)

    # 3) EWOD model
    model = EWODModel(cfg["theta0_deg"], cfg["epsr"], cfg["d_dielectric"], cfg["alpha_deg"])

    # 4) Geometry-only projection vector e (mask from Shapely polygon)
    e_vec, local_normals = model.projection_vector_e(droplet, electrode_poly, cfg["npts"])
    Vrms = cfg["voltage"] if cfg.get("use_vrms", True) else (cfg["voltage"]/np.sqrt(2.0))
    
    af_engine = AreaFractionEngine(electrode_poly)
    af_info = af_engine.compute(droplet)

    energy_model = EWODEnergyModel(
        theta0_deg=cfg["theta0_deg"],
        alpha_deg=cfg["alpha_deg"],
        C1pp=cfg["C1_per_area"],
        C2pp=cfg["C2_per_area"],
        gamma=GAMMA
        )
    thetaV, Ceff_pp = energy_model.theta_of_V(Vrms, af_info["f_elec"])
    print(f"🗝️ Angle source: energy-model Young–Lippmann (Ceff''={Ceff_pp:.3e} F/m²)")
    F, info = model.force_eq9_from_theta(thetaV, e_vec)

    B = energy_model.electrocap_bracket(thetaV)
    result = {
        "Ceff_pp": Ceff_pp,
        "thetaV_rad": thetaV,
        "thetaV_deg": np.degrees(thetaV),
        "B": B,
        "F": F,
        "Fmag": float(np.linalg.norm(F)),
        "moving": info["moving"],
    }

    # 6) Print
    um = 1e6
    Fmag = float(np.linalg.norm(F))
    Fx, Fy = F
    theta_dir = float(np.degrees(np.arctan2(Fy, Fx))) if Fmag>0 else 0.0

    print("="*72)
    print("EWOD Single Chevron — small-α (Eq. 9) one-shot force & pinning check")
    print("="*72)
    print(f"DXF (assumed µm): {cfg['dxf_path']}")
    print(f"Apex: ({apex_m[0]*um:.1f} µm, {apex_m[1]*um:.1f} µm)")
    print(f"Voltage: {cfg['voltage']:.2f} V   α={cfg['alpha_deg']:.2f}°")
    print(f"Droplet: R={cfg['radius']*um:.1f} µm, Overlap={cfg['overlap']*100:.0f}%")
    print(f"Apex direction: {cfg.get('apex_dir_deg',0.0):.1f}° (0°=+X, 90°=+Y)")
    print("-"*72)
    print(f"|e| = {np.linalg.norm(e_vec):.3e} m   (geometry-only projection)")
    print(f"θ(V) = {info['thetaV_deg']:.2f}°   θ0 = {cfg['theta0_deg']:.2f}°")
    print(f"B(V) (Eq. 9 bracket) = {info['electrocapillary']:.6f}   (>0 → unpinned)")
    print("-"*72)
    if info["moving"] and Fmag>0:
        print("Status: MOVING (unpinned)")
        print(f'|F_R| = {Fmag*1e6:.2f} µN\nF_x = {F[0]*1e6:.2f} µN\nF_y = {F[1]*1e6:.2f} µN\n')
    else:
        print("Status: PINNED (B(V) ≤ 0 or no actuated overlap)")
        print("Net force arrow suppressed (F=0 for display).")
    print("-"*72)
    print("Notes: instant push only; no time evolution; no fringe-field details.")

    # 1) Fractions from real geometry
    af_engine = AreaFractionEngine(electrode_poly)
    af_info = af_engine.compute(droplet)

    # 2) Energy model solve
    energy_model = EWODEnergyModel(
        theta0_deg=cfg["theta0_deg"],
        alpha_deg=cfg["alpha_deg"],
        C1pp=cfg["C1_per_area"],
        C2pp=cfg["C2_per_area"],
        gamma=GAMMA
    )
    result = energy_model.solve(V=Vrms, f_elec=af_info["f_elec"], e_vec=e_vec)

    Visualizer.plot(
        electrode_poly=electrode_poly,
        exterior_m=ext_m,
        holes_m=holes_m,
        apex=apex_m,
        droplet=droplet,
        e_vec=e_vec,
        F=F,
        local_normals=local_normals if cfg["show_local_arrows"] else np.zeros_like(local_normals),
        voltage=cfg["voltage"],
        show_local_arrows=cfg["show_local_arrows"],
        radius=cfg["radius"]
    )

    EnergyVisualizer.plot(
        exterior_m=ext_m,
        holes_m=holes_m,
        electrode_poly=electrode_poly,
        droplet=droplet,
        af_info=af_info,
        result=result,          # <- same θ(V), B and F as force model
        V_input=Vrms,
        thetaV_deg=info['thetaV_deg']
    )


if __name__ == "__main__":
    main()

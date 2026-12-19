from __future__ import annotations
from pathlib import Path
import math
import struct
import heapq
import numpy as np


def _rectangles(cells: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Coalesce equal horizontal runs across consecutive rows."""
    rectangles = []
    active = {}
    for y, row in enumerate(cells):
        edges = np.flatnonzero(np.diff(row, prepend=False, append=False)).tolist()
        current = {}
        for left, right in zip(edges[::2], edges[1::2]):
            key = left, right
            current[key] = active.pop(key, y)
        rectangles.extend((l, top, r, y) for (l, r), top in active.items())
        active = current
    rectangles.extend((l, top, r, len(cells)) for (l, r), top in active.items())
    return rectangles


def _mark_corners(points, rectangles):
    if rectangles:
        left, top, right, bottom = np.asarray(rectangles).T
        for x in (left, right):
            for y in (top, bottom):
                points[y, x] = True


def _flat_faces(rectangles, points, z):
    """Share all edge splits with adjacent patches, including around holes."""
    faces = []
    for left, top, right, bottom in rectangles:
        # Counterclockwise after converting image Y to print Y.
        ring = [(left, bottom)]
        if right-left > 1:
            ring.extend((left+1+x, bottom) for x in np.flatnonzero(points[bottom, left+1:right]))
        ring.append((right, bottom))
        if bottom-top > 1:
            ring.extend((right, top+1+y) for y in np.flatnonzero(points[top+1:bottom, right])[::-1])
        ring.append((right, top))
        if right-left > 1:
            ring.extend((left+1+x, top) for x in np.flatnonzero(points[top, left+1:right])[::-1])
        ring.append((left, top))
        if bottom-top > 1:
            ring.extend((left, top+1+y) for y in np.flatnonzero(points[top+1:bottom, left]))
        height = 0 if z is None else z[top, left]
        vertices = [(x, y, height) for x, y in ring]
        if len(vertices) == 4:
            a, b, c, d = vertices
            faces.extend(((a, b, c), (a, c, d)))
        else:
            # An interior fan avoids zero-area triangles on collinear edges.
            center = ((left+right)/2, (top+bottom)/2, height)
            faces.extend((center, a, b) for a, b in zip(vertices, vertices[1:]+vertices[:1]))
    return np.asarray(faces, dtype=np.float32).reshape(-1, 3, 3)


def _relief_faces(varying, z):
    """Keep the original diagonal and corner heights at every relief change."""
    y, x = np.nonzero(varying)
    faces = np.empty((len(x), 2, 3, 3), np.float32)
    for i, (dx, dy) in enumerate(((0, 1), (1, 1), (1, 0), (0, 0))):
        vertex = np.column_stack((x+dx, y+dy, z[y+dy, x+dx]))
        if i < 3:
            faces[:, 0, i] = vertex
        if i != 1:
            faces[:, 1, max(0, i-1)] = vertex
    return faces.reshape(-1, 3, 3)


def _walls(mask, corners, z):
    """Join the two faces along straight boundary runs between shared vertices."""
    faces = []
    for vertical in (False, True):
        cells = mask.T if vertical else mask
        points = corners.T if vertical else corners
        edges = np.diff(cells, axis=0, prepend=False, append=False)
        for row, line in enumerate(edges):
            stops = np.flatnonzero(points[row]).tolist()
            for start, end in zip(stops, stops[1:]):
                if not line[start]:
                    continue
                # Traverse the boundary with material on the left in print XY.
                inside_after = row < len(cells) and cells[row, start]
                if inside_after != vertical:
                    start, end = end, start
                x, y = (row, start) if vertical else (start, row)
                u, v = (row, end) if vertical else (end, row)
                a, b = (x, y, 0), (u, v, 0)
                c, d = (u, v, z[v, u]), (x, y, z[y, x])
                faces.extend(((a, b, c), (a, c, d)))
    return np.asarray(faces, dtype=np.float32).reshape(-1, 3, 3)


def _separate_diagonals(triangles, mask):
    """Separate corner-only contacts that otherwise share a four-face edge."""
    a, b, c, d = mask[:-1,:-1], mask[:-1,1:], mask[1:,:-1], mask[1:,1:]
    touching = (a == d) & (b == c) & (a != b)
    if not touching.any():
        return
    direction = np.zeros(np.add(mask.shape, 1), np.int8)
    direction[1:-1, 1:-1][touching] = np.where(a[touching], 1, -1)
    # Each incident triangle lies in one of the two occupied quadrants.
    # Move its corner 1/1000 pixel into that quadrant on both faces and walls.
    xy = triangles[:, :, :2]
    for i in range(3):
        x, y = xy[:, i].T.astype(np.int32)
        slope = direction[y, x]
        selected = np.flatnonzero((slope != 0) & (xy[:, i, 0] == x) & (xy[:, i, 1] == y))
        delta = xy[selected].mean(axis=1) - xy[selected, i]
        side = np.sign(delta[:, 0] + slope[selected]*delta[:, 1])
        xy[selected, i, 0] += side * .001
        xy[selected, i, 1] += side * slope[selected] * .001


def voxel_surface(mask: np.ndarray, heights: np.ndarray, pixel_mm: float) -> np.ndarray:
    """Extrude a pixel mask with compact planar faces and full-resolution relief."""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    z = np.zeros((h+1, w+1), np.float32)
    count = np.zeros_like(z, np.uint8)
    values = np.where(mask, heights, 0).astype(np.float32)
    for dy in (1, 0):
        for dx in (1, 0):
            region = np.s_[dy:dy+h, dx:dx+w]
            z[region] += values
            count[region] += mask
    np.divide(z, count, out=z, where=count > 0)
    origin = z[:-1, :-1]
    flat = mask & (origin == z[1:, :-1]) & (origin == z[:-1, 1:]) & (origin == z[1:, 1:])
    varying = mask & ~flat
    top = _rectangles(flat)
    base = _rectangles(mask)
    top_points = np.zeros_like(z, bool)
    base_points = np.zeros_like(z, bool)
    _mark_corners(top_points, top)
    _mark_corners(base_points, base)
    for dy in (0, 1):
        for dx in (0, 1):
            top_points[dy:dy+h, dx:dx+w] |= varying
    boundary = (count > 0) & (count < 4) & (top_points | base_points)
    top_points |= boundary
    base_points |= boundary
    triangles = np.concatenate((
        _flat_faces(top, top_points, z),
        _relief_faces(varying, z),
        _flat_faces(base, base_points, None)[:, ::-1],
        _walls(mask, boundary, z),
    ))
    _separate_diagonals(triangles, mask)
    triangles[:, :, 1] = h - triangles[:, :, 1]
    triangles[:, :, :2] *= pixel_mm
    return triangles


def _normal(tri: np.ndarray) -> np.ndarray:
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0]); length = np.linalg.norm(n)
    return n / length if length else n


def write_ascii_stl(path: str | Path, triangles: np.ndarray, name: str = "layer") -> None:
    if len(triangles) == 0: raise ValueError("Cannot export an empty layer")
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f"solid {name}\n")
        for tri in triangles:
            n = _normal(tri); f.write(f"  facet normal {n[0]:.8g} {n[1]:.8g} {n[2]:.8g}\n    outer loop\n")
            for v in tri: f.write(f"      vertex {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}\n")
            f.write("    endloop\n  endfacet\n")
        f.write(f"endsolid {name}\n")


def write_binary_stl(path: str | Path, triangles: np.ndarray, name: str = "layer") -> None:
    """Write compact binary STL; Bambu Studio interprets coordinates as millimetres."""
    if len(triangles) == 0: raise ValueError("Cannot export an empty layer")
    vectors=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    lengths=np.linalg.norm(vectors,axis=1);normals=np.divide(vectors,lengths[:,None],out=np.zeros_like(vectors),where=lengths[:,None]>0)
    records=np.empty(len(triangles),dtype=[("normal","<f4",(3,)),("vertices","<f4",(9,)),("attribute","<u2")])
    records["normal"]=normals;records["vertices"]=triangles.reshape(-1,9);records["attribute"]=0
    header=(f"Hybrid Lightbox {name}".encode("ascii")[:80]).ljust(80,b"\0")
    with open(path,"wb") as f:
        f.write(header);f.write(struct.pack("<I",len(triangles)));records.tofile(f)


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    seen = np.zeros_like(mask, bool); components = []
    for sy, sx in np.argwhere(mask):
        if seen[sy,sx]: continue
        stack=[(int(sy),int(sx))]; seen[sy,sx]=True; pts=[]
        while stack:
            y,x=stack.pop(); pts.append((y,x))
            for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if 0<=ny<mask.shape[0] and 0<=nx<mask.shape[1] and mask[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx]=True; stack.append((ny,nx))
        components.append(np.asarray(pts))
    return components


def remove_small_features(mask: np.ndarray, pixel_mm: float,
                          minimum_area_mm2: float = 0.8,
                          maximum_hole_area_mm2: float | None = None) -> np.ndarray:
    """Remove tiny islands and fill tiny enclosed holes by physical area."""
    out = np.asarray(mask, bool).copy()
    if minimum_area_mm2 <= 0:
        return out
    minimum_pixels = max(1, math.ceil(minimum_area_mm2 / (pixel_mm * pixel_mm)))
    hole_area = minimum_area_mm2 if maximum_hole_area_mm2 is None else maximum_hole_area_mm2
    maximum_hole_pixels = max(0, math.ceil(hole_area / (pixel_mm * pixel_mm)))
    for component in connected_components(out):
        if len(component) < minimum_pixels:
            out[component[:, 0], component[:, 1]] = False
    # A background component touching the image edge is open space, not a hole.
    h, w = out.shape
    for component in connected_components(~out):
        touches_edge = np.any((component[:, 0] == 0) | (component[:, 0] == h - 1) |
                              (component[:, 1] == 0) | (component[:, 1] == w - 1))
        if not touches_edge and len(component) < maximum_hole_pixels:
            out[component[:, 0], component[:, 1]] = True
    return out


def remove_thin_features(mask: np.ndarray, pixel_mm: float,
                         minimum_width_mm: float = 0.4) -> np.ndarray:
    """Remove mask regions too narrow to contain the requested print width.

    This is a binary opening with a circular physical-width kernel.  Unlike the
    area filter above, it removes long whiskers and narrow islands even when
    they contain many pixels.
    """
    source = np.asarray(mask, bool)
    if pixel_mm <= 0:
        raise ValueError("Pixel size must be positive")
    if minimum_width_mm < 0:
        raise ValueError("Minimum width cannot be negative")
    if minimum_width_mm == 0 or not source.any():
        return source.copy()
    radius = max(1, math.ceil((minimum_width_mm / pixel_mm - 1.0) / 2.0))
    return _binary_morphology(
        _binary_morphology(source, radius, False), radius, True)


def remove_thin_features_from_masks(masks, pixel_mm: float,
                                    minimum_width_mm: float = 0.4) -> list[np.ndarray]:
    """Apply the physical-width filter independently to every supplied mask."""
    return [remove_thin_features(mask, pixel_mm, minimum_width_mm) for mask in masks]


def _disk_offsets(radius: int) -> list[tuple[int, int]]:
    return [(dy, dx) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1) if dy * dy + dx * dx <= radius * radius]


def _binary_morphology(mask: np.ndarray, radius: int, dilate: bool) -> np.ndarray:
    """Small dependency-free disk dilation/erosion."""
    source = np.asarray(mask, bool)
    if radius <= 0:
        return source.copy()
    padded = np.pad(source, radius, constant_values=False)
    views = [padded[radius + dy:radius + dy + source.shape[0],
                    radius + dx:radius + dx + source.shape[1]]
             for dy, dx in _disk_offsets(radius)]
    return np.logical_or.reduce(views) if dilate else np.logical_and.reduce(views)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Expand a boolean mask by a circular pixel radius."""
    if radius < 0:
        raise ValueError("Dilation radius cannot be negative")
    return _binary_morphology(mask, int(radius), True)


def _binary_majority(mask: np.ndarray, radius: int) -> np.ndarray:
    source = np.asarray(mask, bool)
    padded = np.pad(source, radius, constant_values=False)
    offsets = _disk_offsets(radius)
    votes = sum(padded[radius + dy:radius + dy + source.shape[0],
                       radius + dx:radius + dx + source.shape[1]].astype(np.uint16)
                for dy, dx in offsets)
    return votes >= (len(offsets) // 2 + 1)


def _gaussian_blur(values: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / (2 * sigma * sigma)); kernel /= kernel.sum()
    result = np.asarray(values, np.float32)
    for axis in (0, 1):
        pads = [(0, 0), (0, 0)]; pads[axis] = (radius, radius)
        padded = np.pad(result, pads, mode="constant")
        result = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), axis, padded)
    return result.astype(np.float32)


def smooth_print_data(mask: np.ndarray, heights: np.ndarray, pixel_mm: float,
                      smoothing_mm: float = 0.3,
                      thickness_step_mm: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Round mask noise and low-pass/quantize heights on the physical mesh grid."""
    out_mask = np.asarray(mask, bool).copy()
    out_heights = np.asarray(heights, np.float32).copy()
    if smoothing_mm < 0 or thickness_step_mm < 0:
        raise ValueError("Print smoothing and thickness step cannot be negative")
    if smoothing_mm > 0 and out_mask.any():
        radius = max(1, int(round(smoothing_mm / pixel_mm)))
        # Opening removes narrow whiskers; closing then heals equally narrow notches.
        out_mask = _binary_morphology(_binary_morphology(out_mask, radius, False), radius, True)
        out_mask = _binary_morphology(_binary_morphology(out_mask, radius, True), radius, False)
        out_mask = _binary_majority(out_mask, radius)
        blur_radius = max(0.5, smoothing_mm / pixel_mm)
        weights = _gaussian_blur(mask.astype(np.float32), blur_radius)
        values = _gaussian_blur((out_heights * mask).astype(np.float32), blur_radius)
        out_heights = np.divide(values, weights, out=np.zeros_like(values), where=weights > 1e-6)
    positive = heights[mask]
    if positive.size:
        minimum = float(positive.min())
        if thickness_step_mm > 0:
            out_heights = minimum + np.round((out_heights - minimum) / thickness_step_mm) * thickness_step_mm
        out_heights = np.where(out_mask, np.maximum(out_heights, minimum), 0.0)
    else:
        out_heights.fill(0)
    return out_mask, out_heights.astype(np.float32)


def add_frame_and_bridges(mask: np.ndarray, width: int = 1) -> np.ndarray:
    """Return one connected printable mask by adding a rim and short left bridges."""
    out = mask.copy(); out[:width,:]=True; out[-width:,:]=True; out[:,:width]=True; out[:,-width:]=True
    for component in connected_components(out):
        if np.any((component[:,0] < width) | (component[:,0] >= out.shape[0]-width) |
                  (component[:,1] < width) | (component[:,1] >= out.shape[1]-width)):
            continue
        y,x = component[np.argmin(component[:,1])]
        out[int(y), :int(x)+1] = True
    # Resolve corner-only contacts, which are non-manifold in a triangle mesh.
    # Filling the two alternate cells is conservative and deterministic.
    changed = True
    while changed:
        changed = False
        for y in range(out.shape[0]-1):
            for x in range(out.shape[1]-1):
                a,b,c,d = out[y,x],out[y,x+1],out[y+1,x],out[y+1,x+1]
                if a and d and not b and not c:
                    out[y,x+1]=out[y+1,x]=True; changed=True
                elif b and c and not a and not d:
                    out[y,x]=out[y+1,x+1]=True; changed=True
    return out


def add_hidden_bridges(mask: np.ndarray, hidden: np.ndarray, pixel_mm: float,
                       bridge_width_mm: float = 3.2, frame_width_mm: float = 1.2) -> np.ndarray:
    """Connect islands to the frame with one sturdy, preferably hidden route."""
    h,w=mask.shape
    frame=max(1,math.ceil(frame_width_mm/pixel_mm))
    # Paths begin one pixel wide, so dilate by the radius needed to meet or
    # exceed the requested physical connector width on the sampled grid.
    radius=max(0,math.ceil((bridge_width_mm/pixel_mm-1)/2))
    out=mask.copy();out[:frame,:]=True;out[-frame:,:]=True;out[:,:frame]=True;out[:,-frame:]=True
    components=connected_components(out)
    if len(components)<=1:return out
    border=np.zeros((h,w),bool);border[:frame,:]=True;border[-frame:,:]=True;border[:,:frame]=True;border[:,-frame:]=True
    open_background=np.zeros_like(out)
    for background_component in connected_components(~mask):
        by,bx=background_component[:,0],background_component[:,1]
        if np.any((by==0)|(by==h-1)|(bx==0)|(bx==w-1)):
            open_background[by,bx]=True
    dist=np.full((h,w),np.inf,np.float64);previous=np.full((h,w,2),-1,np.int32);queue=[]
    for y,x in np.argwhere(border):dist[y,x]=0;heapq.heappush(queue,(0.0,int(y),int(x)))
    while queue:
        score,y,x=heapq.heappop(queue)
        if score!=float(dist[y,x]):continue
        for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if not (0<=ny<h and 0<=nx<w):continue
            step=.05 if out[ny,nx] else (1.0 if hidden[ny,nx] else 25.0)
            candidate=score+step
            if candidate<float(dist[ny,nx]):
                dist[ny,nx]=candidate;previous[ny,nx]=[y,x];heapq.heappush(queue,(candidate,ny,nx))
    paths=np.zeros_like(out)
    for component in components:
        if np.any(border[component[:,0],component[:,1]]):continue
        # White counters enclosed inside negative lettering are intentional
        # cutout detail, not loose exterior pieces requiring a connector.
        adjacent_to_open_background=False
        for cy,cx in component:
            for ny,nx in ((cy-1,cx),(cy+1,cx),(cy,cx-1),(cy,cx+1)):
                if 0<=ny<h and 0<=nx<w and open_background[ny,nx]:
                    adjacent_to_open_background=True;break
            if adjacent_to_open_background:break
        if not adjacent_to_open_background:continue
        values=dist[component[:,0],component[:,1]];y,x=map(int,component[int(np.argmin(values))])
        guard=0
        while not border[y,x] and guard<h*w:
            paths[y,x]=True;py,px=previous[y,x]
            if py<0:break
            y,x=int(py),int(px);guard+=1
    if radius:
        expanded=paths.copy()
        for dy in range(-radius,radius+1):
            for dx in range(-radius,radius+1):
                if dx*dx+dy*dy>radius*radius:continue
                ys=slice(max(0,dy),min(h,h+dy));xs=slice(max(0,dx),min(w,w+dx))
                src_y=slice(max(0,-dy),min(h,h-dy));src_x=slice(max(0,-dx),min(w,w-dx))
                expanded[ys,xs]|=paths[src_y,src_x]
        paths=expanded
    out|=paths
    # Eliminate corner-only contacts introduced by dilation/path intersections.
    # Limit repairs to generated paths; applying this rule across the complete
    # source mask fills intentional one-pixel diagonal cutouts and lettering.
    repair_region=paths.copy()
    changed=True
    while changed:
        changed=False
        for y in range(h-1):
            for x in range(w-1):
                if not repair_region[y:y+2,x:x+2].any():continue
                a,b,c,d=out[y,x],out[y,x+1],out[y+1,x],out[y+1,x+1]
                if a and d and not b and not c:out[y,x+1]=out[y+1,x]=True;changed=True
                elif b and c and not a and not d:out[y,x]=out[y+1,x+1]=True;changed=True
    return out


def edge_counts(triangles: np.ndarray, precision: int = 6) -> dict[tuple, int]:
    counts = {}
    for tri in np.round(triangles, precision):
        for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
            edge = tuple(sorted((tuple(a),tuple(b))))
            counts[edge] = counts.get(edge, 0) + 1
    return counts


def is_watertight(triangles: np.ndarray) -> bool:
    return bool(len(triangles)) and all(v == 2 for v in edge_counts(triangles).values())

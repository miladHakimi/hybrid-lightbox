from __future__ import annotations

import numpy as np

from .geometry import add_frame_and_bridges, add_hidden_bridges, connected_components


def automatic_view(current, proposed):
    """Keep an explicitly selected connector view during automatic UI changes."""
    return current if current == "Connector view" else proposed


def view_for_tool(current, previous, tool):
    """Keep transform/output coordinates separate from source editing views."""
    if tool in ("Transform", "Pen"):
        return "Selected mask"
    if current == "Selected mask":
        return "Selected segment" if previous == "Selected segment" else "Image"
    return current


def supports_drag_paint(tool_mode):
    """Tools that should emit paint continuously while a mouse button is held."""
    return tool_mode in ("brush", "pen")


def brush_cursor_diameter(radius, displayed_width, source_width):
    """Return the screen-space diameter of an image-space brush footprint."""
    if source_width <= 0 or displayed_width <= 0:
        return max(2, round(radius * 2))
    return max(2, round(radius * 2 * displayed_width / source_width))


def paint_disk(mask, x, y, radius, value):
    """Paint a disk while allocating work only for its clipped bounding box."""
    height,width=mask.shape
    radius=max(0,int(radius));x=int(x);y=int(y)
    left=max(0,x-radius);right=min(width,x+radius+1)
    top=max(0,y-radius);bottom=min(height,y+radius+1)
    if left>=right or top>=bottom:return
    yy,xx=np.ogrid[top:bottom,left:right]
    region=(xx-x)**2+(yy-y)**2<=radius*radius
    target=mask[top:bottom,left:right]
    target[region]=value


def valid_segment_indices(indices, count):
    """Discard stale UI selections after switching image-local segment caches."""
    return sorted({index for index in indices if 0 <= index < count})


class ConnectorCache:
    """Cache connector masks until an editor mutation invalidates them."""
    def __init__(self, generator=None):
        self.generator = generator or connector_masks
        self.value = None

    def invalidate(self):
        self.value = None

    def get(self, project):
        if self.value is None:
            self.value = self.generator(project)
        return self.value


def mask_outline(mask):
    """Return the one-pixel inner edge of a boolean mask."""
    inside = np.asarray(mask, bool)
    interior = inside.copy()
    interior[1:, :] &= inside[:-1, :]
    interior[:-1, :] &= inside[1:, :]
    interior[:, 1:] &= inside[:, :-1]
    interior[:, :-1] &= inside[:, 1:]
    return inside & ~interior


def selection_overlay(image, mask):
    """Show a mask over its source image without hiding image detail."""
    array = np.asarray(image).copy()
    selected = np.asarray(mask, bool)
    if not selected.any():
        return array
    tint = np.array([139, 108, 255], np.float32)
    array[selected] = np.clip(
        array[selected].astype(np.float32) * .58 + tint * .42, 0, 255
    ).astype(np.uint8)
    array[mask_outline(selected)] = [220, 210, 255]
    return array


def image_view_preview(image, mask):
    """Render the source image with the editable layer mask always visible."""
    return selection_overlay(image, mask)


def source_image_preview(image, mask, mask_source_index, active_source_index):
    """Overlay a mask only when it belongs to the displayed source image."""
    if mask_source_index != active_source_index:
        return np.asarray(image).copy()
    return image_view_preview(image, mask)


def floating_parts(mask):
    """Return components that are neither the largest nor touching the border.

    Material at the image border is held in place by the frame.
    """
    source = np.asarray(mask, bool)
    result = np.zeros_like(source)
    components = connected_components(source)
    if len(components) <= 1:
        return result
    main_index = max(range(len(components)), key=lambda index: len(components[index]))
    edge = np.array(source.shape) - 1
    for index, component in enumerate(components):
        anchored = ((component == 0) | (component == edge)).any()
        if index != main_index and not anchored:
            result[component[:, 0], component[:, 1]] = True
    return result


def hidden_floating_parts(layer, output, detached):
    """Find detached source islands that have no pixels in the retained output."""
    hidden = np.zeros_like(layer.mask)
    if not output.any() or not (layer.offset_x or layer.offset_y or layer.rotation_degrees
                                or layer.output_scale_x != 1 or layer.output_scale_y != 1):
        return hidden
    indices = layer.source_indices()
    retained = np.zeros_like(layer.mask)
    retained.flat[indices[output & ~detached & (indices >= 0)]] = True
    if not (retained & layer.mask).any():
        return hidden
    # Keep entire components that contribute to the main body, including
    # clipped edges and islands joined by an output pen stroke.
    components = connected_components(layer.mask)
    largest = max(components, key=len)
    for component in components:
        y, x = component.T
        if component is not largest and not retained[y, x].any():
            hidden[y, x] = True
    return hidden


def remove_floating_parts(project, layer_index, *, selection=None):
    """Clean the output and any disconnected remnants skipped by resampling."""
    layer = project.layers[layer_index]
    if selection is None:
        output = project.output_mask(layer_index)
        detached = floating_parts(output)
        hidden = hidden_floating_parts(layer, output, detached)
    else:
        detached, hidden = selection
    count = int(detached.sum())
    if hidden.any():
        sampled = np.zeros_like(hidden)
        indices = layer.source_indices()
        sampled.flat[indices[detached & (indices >= 0)]] = True
        count += int((hidden & ~sampled).sum())
        layer.mask[hidden] = False
    if detached.any():
        if layer.output_subtractions is None:
            layer.output_subtractions = np.zeros_like(detached)
        layer.output_subtractions |= detached
        layer.apply_output_cuts()
    return count


def floating_parts_preview(mask):
    """Render a layer mask with detached components in warning colors."""
    source = np.asarray(mask, bool)
    detached = floating_parts(source)
    array = np.zeros((*source.shape, 3), np.uint8)
    array[:] = [18, 21, 27]
    array[source] = [139, 108, 255]
    array[detached] = [255, 91, 91]
    array[mask_outline(detached)] = [255, 220, 140]
    return array, detached


def connector_masks(project):
    """Return image-space structural additions without changing layer masks."""
    additions = []
    source_masks = [project.output_mask(i) for i in range(len(project.layers))]
    for index, layer in enumerate(project.layers):
        source = source_masks[index] if layer.enabled else np.zeros_like(source_masks[index])
        if project.structure_mode == "backing":
            structural = np.ones_like(source)
        elif project.structure_mode == "hidden_bridges":
            foreground = (np.logical_or.reduce(source_masks[:index])
                          if index else np.zeros_like(source))
            structural = add_hidden_bridges(
                source, foreground, project.pixel_mm,
                frame_width_mm=project.frame_width_mm,
            )
        else:
            structural = add_frame_and_bridges(source)
        additions.append(structural & ~source)
    return additions


def connector_view_preview(image, layer_mask, connectors):
    """Render layer material and its generated connectors in distinct colors."""
    array = np.asarray(image).astype(np.float32) * .2
    mask = np.asarray(layer_mask, bool)
    added = np.asarray(connectors, bool)
    array[mask] = array[mask] * .25 + np.array([139, 108, 255]) * .75
    array[added] = array[added] * .15 + np.array([255, 166, 74]) * .85
    return np.clip(array, 0, 255).astype(np.uint8)


def print_detail_preview(mask, pixel_mm, minimum_width_mm):
    """Color short horizontal or vertical runs at the output scale."""
    mask = np.asarray(mask, dtype=bool)
    narrow = np.zeros_like(mask)
    if minimum_width_mm > pixel_mm:
        for runs, warnings in ((mask, narrow), (mask.T, narrow.T)):
            positions = np.arange(1, runs.shape[1])[None, :]
            changes = runs[:, 1:] != runs[:, :-1]
            starts = np.maximum.accumulate(
                np.pad(np.where(changes, positions, 0), ((0, 0), (1, 0))), axis=1
            )
            end = runs.shape[1]
            stops = np.minimum.accumulate(
                np.pad(np.where(changes, positions, end), ((0, 0), (0, 1)),
                       constant_values=end)[:, ::-1], axis=1
            )[:, ::-1]
            bounded = (starts > 0) & (stops < end)
            warnings |= (runs | bounded) & ((stops - starts) * pixel_mm < minimum_width_mm)

    preview = np.empty((*mask.shape, 3), dtype=np.uint8)
    preview[:] = [18, 21, 27]
    preview[mask] = [118, 124, 145]
    preview[narrow & mask] = [255, 163, 64]
    preview[narrow & ~mask] = [75, 220, 255]
    return preview

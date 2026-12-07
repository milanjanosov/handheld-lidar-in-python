"""A tiny colour picker for Jupyter: pick photo patches, save them as a palette.

Move the red box over the photo with the sliders, then press "save as trunk",
"save as ground" or "save as leaves". The median colour of the box is stored in
a JSON file next to the photo, so the picks survive restarts. Saving "leaves"
also stores a dark-to-light colour ramp (k-means on the patch), because a
canopy is never one single colour.
"""
import json
from pathlib import Path

import numpy as np

DEFAULTS = {
    "trunk": [120, 98, 76], "ground": [96, 82, 55], "leaves": [200, 150, 40],
    "leaves_ramp": [[62, 30, 9], [98, 60, 22], [132, 90, 39],
                    [166, 123, 58], [202, 159, 80], [240, 204, 107]],
}


def _leaf_ramp(patch, n=6):
    """A dark-to-light colour ramp from a canopy patch, sky pixels dropped."""
    from sklearn.cluster import KMeans
    px = patch[patch[:, 0] > patch[:, 2] + 30]       # keep warm pixels, drop blue sky
    px = px if len(px) > 50 else patch
    ramp = KMeans(n, n_init=4, random_state=0).fit(px).cluster_centers_
    return [[int(v) for v in r] for r in ramp[np.argsort(ramp.sum(1))]]


def palette_picker(photo_path, palette_file=None):
    """Show the picker widget and return the palette dict (updated live by saves)."""
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from IPython.display import display
    from PIL import Image

    photo_path = Path(photo_path)
    palette_file = Path(palette_file or photo_path.with_name("palette.json"))
    img = np.asarray(Image.open(photo_path).convert("RGB"))
    h, w = img.shape[:2]

    palette = dict(DEFAULTS)
    if palette_file.exists():
        palette.update(json.loads(palette_file.read_text()))

    sx = widgets.IntRangeSlider(value=[int(w * 0.49), int(w * 0.52)], min=0, max=w,
                                description="x range", layout=dict(width="600px"))
    sy = widgets.IntRangeSlider(value=[int(h * 0.74), int(h * 0.77)], min=0, max=h,
                                description="y range", layout=dict(width="600px"))
    out, status = widgets.Output(), widgets.HTML()

    def swatches():
        return " ".join(
            f"<span style='background:rgb{tuple(v)};padding:4px 18px;border:1px solid #888'></span> {k}"
            for k, v in palette.items() if k != "leaves_ramp")

    def redraw(*_):
        with out:
            out.clear_output(wait=True)
            f, ax = plt.subplots(figsize=(5, 6.5))
            ax.imshow(img)
            ax.add_patch(plt.Rectangle((sx.value[0], sy.value[0]), sx.value[1] - sx.value[0],
                                       sy.value[1] - sy.value[0], fill=False, ec="red", lw=2))
            ax.set_axis_off()
            plt.show()
        status.value = swatches()

    def save(name):
        patch = img[sy.value[0]:sy.value[1], sx.value[0]:sx.value[1]].reshape(-1, 3).astype(float)
        palette[name] = [int(v) for v in np.median(patch, axis=0)]
        if name == "leaves":
            palette["leaves_ramp"] = _leaf_ramp(patch)
        palette_file.write_text(json.dumps(palette))
        redraw()

    buttons = []
    for name in ("trunk", "ground", "leaves"):
        b = widgets.Button(description=f"save as {name}")
        b.on_click(lambda _b, n=name: save(n))
        buttons.append(b)
    for s in (sx, sy):
        s.observe(redraw, names="value")
    display(widgets.VBox([sx, sy, widgets.HBox(buttons), status, out]))
    redraw()
    return palette

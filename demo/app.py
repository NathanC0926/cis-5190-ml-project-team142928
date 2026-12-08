"""Live Image2GPS demo: upload or snap a photo, see the predicted location on a campus map.

    python demo/app.py            # http://127.0.0.1:7860
    python demo/app.py --share    # also prints a public *.gradio.live link (open it on your phone)

Uses exactly the leaderboard code path (submission/model.py + submission/model.pt).
If the photo is one of our dataset photos (matched by SHA-256), the ground truth comes from
metadata.csv and "hide this spot" removes every gallery photo of that location, so the model has to
place it from neighbouring spots, as it would for a spot it has never seen.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import folium
import gradio as gr
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT))
import model as M  # noqa: E402
from image2gps.exif_gps import read_image_record  # noqa: E402

BOX = [[39.9505, -75.1935], [39.9535, -75.1895]]  # 33rd-34th St x Walnut-Spruce, padded

print("[demo] loading model ...")
NET = M.Model()
N_GAL = int(NET.model.gallery_count)
GAL_DESC = NET.model.gallery_desc[:N_GAL].float()
GAL_LATLON = NET.model.gallery_latlon[:N_GAL].double()
META = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv")
if len(META) != N_GAL:  # gallery rows follow metadata.csv order (see image2gps/lab.py build_cache)
    print(f"[demo] metadata.csv has {len(META)} rows but gallery has {N_GAL}: neighbour photos disabled")
    META = None
BY_HASH = {} if META is None else {h: i for i, h in enumerate(META["file_hash"])}
print(f"[demo] ready: {N_GAL} gallery photos, device={NET.device}")


def haversine(a, b) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


@torch.no_grad()
def predict(path: str, hide_spot: bool):
    t0 = time.time()
    x = M._load_path(path).unsqueeze(0).to(NET.device)
    desc = NET.model.describe(M.normalize_images(x)).float().cpu()
    sim = (desc @ GAL_DESC.T)[0]

    truth, source, idx = None, "", BY_HASH.get(hashlib.sha256(Path(path).read_bytes()).hexdigest())
    if idx is not None:
        truth, source = (float(META.latitude[idx]), float(META.longitude[idx])), "dataset label"
        if hide_spot:
            sim[torch.from_numpy((META.location_id == META.location_id[idx]).to_numpy())] = -float("inf")
    else:
        rec = read_image_record(Path(path))
        if rec["latitude"] is not None:
            truth, source = (rec["latitude"], rec["longitude"]), "photo's GPS EXIF"

    top, nn_idx = sim.topk(M.KNN_K)
    w = ((top - top[:1]) / M.KNN_TEMP).softmax(0).double()
    pred = (w.unsqueeze(-1) * GAL_LATLON[nn_idx]).sum(0).tolist()
    ms = (time.time() - t0) * 1000

    fmap = folium.Map(tiles="OpenStreetMap", max_zoom=21)
    fmap.fit_bounds(BOX)
    for j, (i, wi) in enumerate(zip(nn_idx.tolist(), w.tolist())):
        folium.CircleMarker(GAL_LATLON[i].tolist(), radius=4 + 10 * wi, color="#888", fill=True,
                            tooltip=f"neighbour {j + 1}: weight {wi:.2f}").add_to(fmap)
    folium.Marker(pred, tooltip="prediction", icon=folium.Icon(color="blue", icon="screenshot")).add_to(fmap)
    lines = [f"**Prediction:** {pred[0]:.6f}, {pred[1]:.6f}  ({ms:.0f} ms)"]
    if truth:
        err = haversine(pred, truth)
        folium.Marker(truth, tooltip="true location", icon=folium.Icon(color="green", icon="flag")).add_to(fmap)
        folium.PolyLine([pred, truth], color="red", weight=3, tooltip=f"{err:.1f} m").add_to(fmap)
        lines.append(f"**Error: {err:.1f} m** (truth from {source})")
        if idx is not None and not hide_spot:
            lines.append("_This photo is in the gallery; tick “hide this spot” for an honest test._")
    else:
        lines.append("_No GPS in this photo, so no error to show._")

    neighbours = []
    if META is not None:
        neighbours = [(str(ROOT / META.image_path[i]), f"#{j + 1}  sim {s:.2f}  w {wi:.2f}")
                      for j, (i, s, wi) in enumerate(zip(nn_idx.tolist(), top.tolist(), w.tolist()))]
    return fmap._repr_html_(), "\n\n".join(lines), neighbours


def examples() -> list:
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    picks = test.groupby("location_id").head(1).sample(min(8, test.location_id.nunique()), random_state=0)
    return [[str(ROOT / p), True] for p in picks.image_path if (ROOT / p).is_file()]


with gr.Blocks(title="Image2GPS live demo") as app:
    gr.Markdown("# Image2GPS: where on campus was this photo taken?\n"
                "MegaLoc descriptors + kNN over our geotagged gallery. Blue = prediction, "
                "green = truth, grey = the 5 neighbours it averaged.")
    with gr.Row():
        with gr.Column(scale=2):
            img = gr.Image(type="filepath", sources=["upload", "webcam", "clipboard"], label="Photo", height=360)
            hide = gr.Checkbox(value=True, label="Hide this spot from the gallery (dataset photos only)")
            btn = gr.Button("Locate", variant="primary")
            out_text = gr.Markdown()
        with gr.Column(scale=3):
            out_map = gr.HTML()
    out_nn = gr.Gallery(label="Nearest gallery photos", columns=5, height=220)
    gr.Examples(examples(), inputs=[img, hide], label="Held-out test photos")
    btn.click(predict, [img, hide], [out_map, out_text, out_nn])
    img.upload(predict, [img, hide], [out_map, out_text, out_nn])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    app.launch(share=a.share, server_port=a.port, allowed_paths=[str(ROOT / "data")])

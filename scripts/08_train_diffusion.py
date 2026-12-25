"""Train the conditional DDPM for South Coast ozone fields and evaluate it.

Outputs:
  artifacts/models/diffusion_ddpm.pt / diffusion_meta.json
  artifacts/metrics/diffusion_metrics.json
  artifacts/metrics/diffusion_history.json
  artifacts/figures/diffusion_example.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import ARTIFACTS, DATA_PROCESSED, MODELS_DIR  # noqa: E402
from aqf.diffusion import (  # noqa: E402
    HOLDOUT_STATIONS,
    Diffusion,
    RegionData,
    UNet,
    build_region_data,
    eval_batch,
    idw_target_field,
    load_diffusion,
    save_diffusion,
    train_ddpm,
)

FIG_DIR = ARTIFACTS / "figures"
METRICS_DIR = ARTIFACTS / "metrics"


def evaluate_holdout(
    model: UNet,
    diff: Diffusion,
    rd: RegionData,
    holdout_idx: np.ndarray,
    hours: np.ndarray,
    n_samples: int = 4,
    ddim_steps: int = 25,
    seed: int = 7,
    batch: int = 12,
):
    """Compare DDPM fields and IDW at held-out stations against observations."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    pix = rd.pixel_idx[holdout_idx]
    pr, pc = rd.pixel_row[pix], rd.pixel_col[pix]
    ddpm_vals, idw_vals, truths, stds = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(hours), batch):
            t_idx = hours[i : i + batch]
            cond, truth, idw_at, _ = eval_batch(rd, t_idx, holdout_idx)
            samples = diff.ddim_sample(model, cond, n_samples=n_samples, steps=ddim_steps, generator=gen)
            samples_raw = samples.numpy() * rd.ozone_std + rd.ozone_mean  # (B, K, G, G)
            vals = samples_raw[:, :, pr, pc]                                # (B, K, n_hold)
            ddpm_vals.append(vals.mean(axis=1))
            stds.append(vals.std(axis=1))
            idw_vals.append(idw_at)
            truths.append(truth)
            if (i // batch) % 4 == 0:
                print(f"  eval {min(i + batch, len(hours))}/{len(hours)} hours ({time.time() - t0:.0f}s)", flush=True)
    return (
        np.concatenate(ddpm_vals), np.concatenate(idw_vals),
        np.concatenate(truths), np.concatenate(stds),
    )


def _metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    m = ~np.isnan(truth)
    err = pred[m] - truth[m]
    return {
        "mae": round(float(np.mean(np.abs(err))), 3),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 3),
        "bias": round(float(np.mean(err)), 3),
        "n": int(m.sum()),
    }


def plot_example(
    model: UNet,
    diff: Diffusion,
    rd: RegionData,
    holdout_idx: np.ndarray,
    hour: int,
    ddim_steps: int,
    out_path: Path,
) -> None:
    stations = pd.read_csv(DATA_PROCESSED / "stations.csv").set_index("station_id")
    model.eval()
    with torch.no_grad():
        cond, truth, idw_at, _ = eval_batch(rd, np.array([hour]), holdout_idx)
        gen = torch.Generator().manual_seed(5)
        samples = diff.ddim_sample(model, cond, n_samples=8, steps=ddim_steps, generator=gen)[0].numpy()
        samples_raw = samples * rd.ozone_std + rd.ozone_mean
        ddpm_mean = samples_raw.mean(axis=0)
        ddpm_std = samples_raw.std(axis=0)
        # reference field from all reporting stations
        t = torch.tensor([hour], dtype=torch.long)
        obs_all = rd.ozone_mask_t[:, t].T.contiguous()
        vals_all = rd.ozone_norm_t[:, t].T.contiguous()
        ref = idw_target_field(rd, vals_all, obs_all)[0, 0].numpy() * rd.ozone_std + rd.ozone_mean
        # IDW from observed non-heldout stations
        keep = obs_all.numpy().copy()
        keep[:, holdout_idx] = 0
        raw_vals = np.nan_to_num(rd.ozone_raw[:, hour], nan=0.0).astype(np.float32)
        num = rd.W @ (raw_vals * keep[0])
        den = np.maximum(rd.W @ keep[0], 1e-6)
        idw_base = (num / den).reshape(rd.G, rd.G)

    bbox = rd.bbox
    extent = [bbox["lon_min"], bbox["lon_max"], bbox["lat_min"], bbox["lat_max"]]
    obs_sites = [i for i in range(len(rd.station_ids)) if i not in set(holdout_idx.tolist())]
    ho_sites = list(holdout_idx)
    ts_local = pd.Timestamp(rd.timestamps[hour]).tz_localize("UTC").tz_convert("America/Los_Angeles")

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), constrained_layout=True)
    vmin = min(ref.min(), ddpm_mean.min(), idw_base.min())
    vmax = max(ref.max(), ddpm_mean.max(), idw_base.max())
    panels = [
        (ref, f"Reference field: IDW of all reporting stations\n(ozone AQI, {ts_local:%Y-%m-%d %H:%M} local)"),
        (ddpm_mean, "DDPM mean of 8 generated fields\n(4 stations held out)"),
        (ddpm_std, "DDPM spatial uncertainty\n(std over 8 samples, AQI)"),
        (idw_base, "IDW baseline from remaining stations"),
    ]
    for ax, (arr, title) in zip(axes, panels):
        if "uncertainty" in title:
            im = ax.imshow(arr, origin="lower", extent=extent, cmap="magma", aspect="auto")
        else:
            im = ax.imshow(arr, origin="lower", extent=extent, cmap="YlOrRd", vmin=vmin, vmax=vmax, aspect="auto")
        ax.scatter(rd.station_lon[obs_sites], rd.station_lat[obs_sites], s=16, c="black", marker="o", label="observed stations")
        ax.scatter(rd.station_lon[ho_sites], rd.station_lat[ho_sites], s=40, c="cyan", edgecolor="black", marker="^", label="held-out stations")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Ozone AQI")
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--base", type=int, default=24)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--ddim-steps", type=int, default=25)
    parser.add_argument("--eval-hours", type=int, default=160)
    parser.add_argument("--eval-samples", type=int, default=4)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    rd = build_region_data()
    stations = pd.read_csv(DATA_PROCESSED / "stations.csv").set_index("station_id")
    holdout_idx = np.array([rd.station_ids.index(s) for s in HOLDOUT_STATIONS])
    print(f"Region: {len(rd.station_ids)} stations, grid {rd.G}x{rd.G}, T={rd.T}")
    print("Held-out stations:", [f"{stations.loc[s, 'site_name']}" for s in HOLDOUT_STATIONS])

    model_path = MODELS_DIR / "diffusion_ddpm.pt"
    if args.eval_only and model_path.exists():
        model, diff, _ = load_diffusion(model_path)
        print("Loaded existing DDPM weights (--eval-only).")
    else:
        t0 = time.time()
        model, diff, history = train_ddpm(
            rd, steps=args.steps, batch_size=32, lr=2e-4, timesteps=args.timesteps,
            base=args.base, seed=42, log_every=100, val_every=300,
        )
        save_diffusion(model, rd, model_path, args.timesteps, args.base, args.ddim_steps)
        with open(METRICS_DIR / "diffusion_history.json", "w") as fh:
            json.dump(history, fh, indent=2)
        print(f"Training finished in {(time.time() - t0) / 60:.1f} min; saved {model_path.name}")

    # ---- held-out station evaluation -----------------------------------------
    rng = np.random.default_rng(0)
    eligible = np.flatnonzero((rd.year == 2025) & np.all(rd.ozone_mask[holdout_idx] == 1, axis=0))
    hours = np.sort(rng.choice(eligible, size=min(args.eval_hours, len(eligible)), replace=False))
    print(f"Evaluating on {len(hours)} held-out hours from 2025 ...", flush=True)
    ddpm, idw, truth, stds = evaluate_holdout(
        model, diff, rd, holdout_idx, hours, n_samples=args.eval_samples, ddim_steps=args.ddim_steps
    )
    mask = ~np.isnan(truth)
    overall = {
        "n_hours": int(len(hours)),
        "n_samples": args.eval_samples,
        "n_observations": int(mask.sum()),
        "ddpm": _metrics(ddpm, truth),
        "idw": _metrics(idw, truth),
        "mean_sample_std": round(float(np.nanmean(stds)), 3),
        "ddpm_sample_std_vs_abs_error_corr": round(
            float(np.corrcoef(stds[mask], np.abs(ddpm[mask] - truth[mask]))[0, 1]), 3
        ),
    }
    per_station = []
    for j, sid in enumerate(HOLDOUT_STATIONS):
        row = {
            "station_id": sid,
            "site_name": str(stations.loc[sid, "site_name"]),
            "city": str(stations.loc[sid, "city"]),
            "ddpm": _metrics(ddpm[:, j], truth[:, j]),
            "idw": _metrics(idw[:, j], truth[:, j]),
            "mean_sample_std": round(float(np.nanmean(stds[:, j])), 3),
        }
        per_station.append(row)
    metrics = {
        "region": "South Coast Air Basin (Los Angeles / Orange / Riverside / San Bernardino urban box)",
        "pollutant": "ozone AQI",
        "grid": rd.G,
        "bbox": rd.bbox,
        "stations_in_region": len(rd.station_ids),
        "heldout_stations": per_station,
        "overall": overall,
    }
    with open(METRICS_DIR / "diffusion_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(overall, indent=2))
    for row in per_station:
        print(f"  {row['site_name']:<32} DDPM MAE {row['ddpm']['mae']:6.2f} | IDW MAE {row['idw']['mae']:6.2f}")

    # ---- example figure -------------------------------------------------------
    # pick an afternoon summer test hour with high ozone for an illustrative map
    local = pd.to_datetime(pd.Series(rd.timestamps)).dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles")
    cand = eligible[
        local.iloc[eligible].dt.month.isin([6, 7, 8, 9]).to_numpy()
        & (rd.hour[eligible] >= 12)
        & (rd.hour[eligible] <= 18)
    ]
    example_hour = int(cand[np.argmax(np.nanmean(rd.ozone_raw[holdout_idx][:, cand], axis=0))]) if len(cand) else int(hours[0])
    plot_example(model, diff, rd, holdout_idx, example_hour, args.ddim_steps, FIG_DIR / "diffusion_example.png")
    print("Saved diffusion_example.png")


if __name__ == "__main__":
    main()

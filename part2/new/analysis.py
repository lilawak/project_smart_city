"""
Part 2 (Task 2.4) - performance summary + figure. Imported by client.py.

client.py runs it automatically. It can also re-analyse an old run, for example to add
the manual people count (CSV with columns timestamp,people_manual):

  python analysis.py results_client/<run_id> --manual manual.csv --price-per-hour 0.1
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure  # no pyplot here: does not force a GUI backend

import config


def read_csv(path):
    return pd.read_csv(path, parse_dates=["timestamp"])


def live_metrics(c):
    """VM CPU/RAM samples taken from the per-frame answers (live data)."""
    return c[["timestamp", "cpu_pct", "ram_pct"]].rename(
        columns={"cpu_pct": "cpu_system_pct", "ram_pct": "ram_system_pct"})


def draw_panels(ax, c, m):
    """Draw the 4 panels. Used by both the live window and the saved figure."""
    for a in ax.flat:
        a.clear()

    ax[0, 0].plot(c["timestamp"], c["people"], marker="o", lw=1.2)
    ax[0, 0].set_title("People per frame")
    ax[0, 0].set_ylim(bottom=0)

    ax[0, 1].plot(c["timestamp"], c["response_ms"], label="total response", marker="o", lw=1.2)
    ax[0, 1].plot(c["timestamp"], c["server_proc_ms"], label="YOLO on VM", marker="o", lw=1.2)
    ax[0, 1].set_title("Response time (ms)")
    ax[0, 1].set_ylim(bottom=0)
    ax[0, 1].legend()

    ax[1, 0].bar(range(len(c)), (c["bytes_sent"] + c["bytes_received"]) / 1024)
    ax[1, 0].set_title("Data per frame (KB)")
    ax[1, 0].set_xlabel("frame #")

    if len(m):
        ax[1, 1].plot(m["timestamp"], m["cpu_system_pct"], label="CPU %")
        ax[1, 1].plot(m["timestamp"], m["ram_system_pct"], label="RAM %")
        ax[1, 1].legend()
    ax[1, 1].set_ylim(0, 105)
    ax[1, 1].set_title("VM CPU / RAM")

    for a in ax.flat:
        a.grid(alpha=0.3)
    for a in (ax[0, 0], ax[0, 1], ax[1, 1]):
        a.tick_params(axis="x", rotation=30)


class LiveWindow:
    """Shows the values of the latest frame only. Does nothing when no window can be opened."""

    TITLES = ("People", "Response time", "YOLO on VM", "Data per frame", "VM CPU", "VM RAM")

    def __init__(self):
        self.fig = None
        no_linux_display = sys.platform.startswith("linux") and not (
                os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
        ssh_without_x = os.getenv("SSH_CONNECTION") and not os.getenv("DISPLAY")
        if no_linux_display or ssh_without_x:
            print("[INFO] No display: live window disabled.")
            return
        try:
            import matplotlib.pyplot as plt  # imported only when a window is wanted
            self.plt = plt
            self.fig, axes = plt.subplots(2, 3, figsize=(10, 5))
            self.values = []
            for a, title in zip(axes.flat, self.TITLES):
                a.set_title(title, fontsize=14)
                a.set_xticks([])
                a.set_yticks([])
                self.values.append(a.text(0.5, 0.5, "--", transform=a.transAxes,
                                          ha="center", va="center", fontsize=30, fontweight="bold"))
            self.fig.tight_layout()
            plt.show(block=False)
            self.pump()
        except Exception as e:
            print(f"[INFO] Live window disabled: {e}")
            self.fig = None

    def is_open(self):
        return self.fig is not None and self.plt.fignum_exists(self.fig.number)

    def update(self, rows):
        if not self.is_open():
            return
        try:
            r = rows[-1]  # latest frame only
            texts = (
                f"{r['people']}",
                f"{r['response_ms']:.0f} ms",
                f"{r['server_proc_ms']:.0f} ms",
                f"{(r['bytes_sent'] + r['bytes_received']) / 1024:.0f} KB",
                f"{r['cpu_pct']:.0f} %",
                f"{r['ram_pct']:.0f} %",
            )
            for label, text in zip(self.values, texts):
                label.set_text(text)
            self.fig.canvas.draw()
            self.pump()
        except Exception as e:  # a plotting problem must never stop the capture
            print(f"[WARN] Live window disabled: {e}")
            self.close()

    def pump(self):
        if self.is_open():
            self.fig.canvas.flush_events()

    def close(self):
        if self.fig is not None:
            self.plt.close(self.fig)
            self.fig = None


def summarize(c, s=None, m=None, price_per_hour=None, manual=None):
    """Return (summary_text, metrics_used_for_the_figure). s/m = server CSVs, None = live data only."""
    live = s is None or m is None
    if live:
        m = live_metrics(c)
    elif len(s):
        # Server files share the server clock: keep only samples taken while frames were processed
        m = m[(m["timestamp"] >= s["timestamp"].min()) & (m["timestamp"] <= s["timestamp"].max())]

    n = len(c)
    span_s = (c["timestamp"].max() - c["timestamp"].min()).total_seconds()
    # N frames cover N-1 intervals between first and last timestamp: scale to N intervals
    run_s = max(span_s * n / (n - 1) if n > 1 else 1.0, 1.0)
    total_bytes = (c["bytes_sent"] + c["bytes_received"]).sum()

    lines = [
        f"Data source ................. {'LIVE DATA (client only)' if live else 'VM CSV files + client log'}",
        f"Frames processed ............ {n}  over {run_s/60:.1f} min",
        f"People per frame ............ mean {c['people'].mean():.1f}, max {c['people'].max()}",
        "",
        "-- Response time (client side: send -> answer received) --",
        f"  mean {c['response_ms'].mean():.0f} ms | median {c['response_ms'].median():.0f} ms | "
        f"p95 {c['response_ms'].quantile(0.95):.0f} ms | max {c['response_ms'].max():.0f} ms",
        f"  of which YOLO on the VM: mean {c['server_proc_ms'].mean():.0f} ms "
        f"-> network + encoding ~ {(c['response_ms'] - c['server_proc_ms']).mean():.0f} ms",
        "",
        "-- Bandwidth --",
        f"  JPEG frame: mean {c['jpeg_bytes'].mean()/1024:.0f} KB  "
        f"(raw uncompressed would be {c['raw_bytes'].mean()/1e6:.1f} MB, "
        f"x{c['raw_bytes'].mean()/c['jpeg_bytes'].mean():.0f} bigger)",
        f"  total transferred {total_bytes/1e6:.2f} MB -> average {total_bytes*8/run_s/1000:.1f} kbit/s "
        f"({total_bytes/run_s/1024:.1f} KB/s)",
        f"  extrapolation 24/7 at this rate: {total_bytes/run_s*86400/1e9:.2f} GB/day",
        "",
    ]
    if len(m):
        lines += [
            "-- VM resources (during the run) --",
            f"  CPU system  : mean {m['cpu_system_pct'].mean():.0f}% | max {m['cpu_system_pct'].max():.0f}%",
        ]
        if live:
            lines.append(f"  RAM system  : mean {m['ram_system_pct'].mean():.0f}% | max {m['ram_system_pct'].max():.0f}%")
        else:
            lines += [
                f"  CPU process : mean {m['cpu_process_pct'].mean():.0f}% | max {m['cpu_process_pct'].max():.0f}%",
                f"  RAM system  : mean {m['ram_system_used_mb'].mean():.0f} MB | max {m['ram_system_used_mb'].max():.0f} MB "
                f"({m['ram_system_pct'].max():.0f}% max)",
                f"  RAM process : max {m['ram_process_mb'].max():.0f} MB",
            ]
        lines.append("")
    if price_per_hour is not None:
        lines += [
            "-- Monetary cost (VM compute only) --",
            f"  this run ({run_s/3600:.2f} h): {price_per_hour * run_s/3600:.4f}",
            f"  VM on 24/7: {price_per_hour*24:.2f} /day, {price_per_hour*24*30:.2f} /month "
            f"(+ outbound data, disk and public IP, see Azure Cost Management)",
            "",
        ]
    if manual is not None:
        j = c.merge(manual, on="timestamp", suffixes=("", "_m"))
        if len(j):
            err = (j["people"] - j["people_manual"]).abs()
            lines += [
                "-- Detection efficiency vs manual count --",
                f"  {len(j)} frames compared | mean absolute error {err.mean():.2f} people | "
                f"exact match {100*(err == 0).mean():.0f}% | "
                f"YOLO total {j['people'].sum()} vs manual total {j['people_manual'].sum()}",
            ]
        else:
            lines.append("-- Detection efficiency: no timestamps matched with the manual count --")
        lines.append("")
    return "\n".join(lines), m


def run_analysis(run_dir, use_server=True, price_per_hour=config.PRICE_PER_HOUR, manual_path=None):
    """Print the summary and save part2_performance.png in run_dir."""
    run_dir = Path(run_dir)
    c = read_csv(run_dir / "client_log.csv")
    if c.empty:
        print("[WARN] No frame was processed: nothing to analyse.")
        return
    manual = read_csv(manual_path) if manual_path else None

    s = m = None
    if use_server:
        try:
            s = read_csv(run_dir / "server" / "requests.csv")
            m = read_csv(run_dir / "server" / "metrics.csv")
        except (OSError, ValueError) as e:  # missing, empty or damaged file
            print(f"[WARN] Could not read the VM CSVs ({e}) -> using live data.")
            s = m = None

    text, metrics = summarize(c, s, m, price_per_hour, manual)
    print("\n" + text)

    fig = Figure(figsize=(12, 7))
    draw_panels(fig.subplots(2, 2), c, metrics)
    fig.tight_layout()
    out = run_dir / "part2_performance.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="local run folder, e.g. results_client/<run_id>")
    p.add_argument("--manual", help="CSV with columns timestamp,people_manual")
    p.add_argument("--price-per-hour", type=float, default=config.PRICE_PER_HOUR)
    a = p.parse_args()
    run_analysis(a.run_dir, price_per_hour=a.price_per_hour, manual_path=a.manual)

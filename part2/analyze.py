"""
Part 2 (Task 2.4) - performance summary + figure for the report.

Inputs:
  --client   results_client/client_log.csv    (written by client.py, on your laptop)
  --server   results_server/requests.csv      (written by server.py, copied from the VM)
  --metrics  results_server/metrics.csv       (written by server.py, copied from the VM)
Optional:
  --manual   CSV with columns timestamp,people_manual  (timestamps copied from client_log.csv,
             people counted by eye on the saved frames) -> detection efficiency
  --price-per-hour   VM price in USD/EUR per hour (read it in the Azure portal / pricing page)

Usage:
  python analyze.py --client results_client/client_log.csv \
                    --server results_server/requests.csv \
                    --metrics results_server/metrics.csv \
                    --price-per-hour 0.0104 --out part2_performance.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--client", default="results_client/client_log.csv")
    p.add_argument("--server", default="results_server/requests.csv")
    p.add_argument("--metrics", default="results_server/metrics.csv")
    p.add_argument("--manual")
    p.add_argument("--price-per-hour", type=float, help="VM price per hour")
    p.add_argument("--out", default="part2_performance.png")
    args = p.parse_args()

    c = pd.read_csv(args.client, parse_dates=["timestamp"])
    s = pd.read_csv(args.server, parse_dates=["timestamp"])
    m = pd.read_csv(args.metrics, parse_dates=["timestamp"])

    # Server files share the server clock: keep only metric samples taken while frames were processed
    t_start, t_end = s["timestamp"].min(), s["timestamp"].max()
    m = m[(m["timestamp"] >= t_start) & (m["timestamp"] <= t_end)]

    n = len(c)
    span_s = (c["timestamp"].max() - c["timestamp"].min()).total_seconds()
    # N frames cover N-1 intervals between first and last timestamp: scale to N intervals
    run_s = max(span_s * n / (n - 1) if n > 1 else 1.0, 1.0)
    total_bytes = (c["bytes_sent"] + c["bytes_received"]).sum()

    lines = []
    lines.append(f"Frames processed ............ {n}  over {run_s/60:.1f} min")
    lines.append(f"People per frame ............ mean {c['people'].mean():.1f}, max {c['people'].max()}")
    lines.append("")
    lines.append("-- Response time (client side: send -> answer received) --")
    lines.append(f"  mean {c['response_ms'].mean():.0f} ms | median {c['response_ms'].median():.0f} ms | "
                 f"p95 {c['response_ms'].quantile(0.95):.0f} ms | max {c['response_ms'].max():.0f} ms")
    lines.append(f"  of which YOLO on the VM: mean {c['server_proc_ms'].mean():.0f} ms "
                 f"-> network + encoding ~ {(c['response_ms'] - c['server_proc_ms']).mean():.0f} ms")
    lines.append("")
    lines.append("-- Bandwidth --")
    lines.append(f"  JPEG frame: mean {c['jpeg_bytes'].mean()/1024:.0f} KB  "
                 f"(raw uncompressed would be {c['raw_bytes'].mean()/1e6:.1f} MB, "
                 f"x{c['raw_bytes'].mean()/c['jpeg_bytes'].mean():.0f} bigger)")
    lines.append(f"  total transferred {total_bytes/1e6:.2f} MB -> average {total_bytes*8/run_s/1000:.1f} kbit/s "
                 f"({total_bytes/run_s/1024:.1f} KB/s)")
    lines.append(f"  extrapolation 24/7 at this rate: {total_bytes/run_s*86400/1e9:.2f} GB/day")
    lines.append("")
    if len(m):
        lines.append("-- VM resources (during the run) --")
        lines.append(f"  CPU system  : mean {m['cpu_system_pct'].mean():.0f}% | max {m['cpu_system_pct'].max():.0f}%")
        lines.append(f"  CPU process : mean {m['cpu_process_pct'].mean():.0f}% | max {m['cpu_process_pct'].max():.0f}%")
        lines.append(f"  RAM system  : mean {m['ram_system_used_mb'].mean():.0f} MB | max {m['ram_system_used_mb'].max():.0f} MB "
                     f"({m['ram_system_pct'].max():.0f}% max)")
        lines.append(f"  RAM process : max {m['ram_process_mb'].max():.0f} MB")
        lines.append("")
    if args.price_per_hour is not None:
        lines.append("-- Monetary cost (VM compute only) --")
        lines.append(f"  this run ({run_s/3600:.2f} h): {args.price_per_hour * run_s/3600:.4f}")
        lines.append(f"  VM on 24/7: {args.price_per_hour*24:.2f} /day, {args.price_per_hour*24*30:.2f} /month "
                     f"(+ outbound data, disk and public IP, see Azure Cost Management)")
        lines.append("")
    if args.manual:
        man = pd.read_csv(args.manual, parse_dates=["timestamp"])
        j = c.merge(man, on="timestamp", suffixes=("", "_m"))
        if len(j):
            err = (j["people"] - j["people_manual"]).abs()
            lines.append("-- Detection efficiency vs manual count --")
            lines.append(f"  {len(j)} frames compared | mean absolute error {err.mean():.2f} people | "
                         f"exact match {100*(err==0).mean():.0f}% | "
                         f"YOLO total {j['people'].sum()} vs manual total {j['people_manual'].sum()}")
        else:
            lines.append("-- Detection efficiency: no timestamps matched between --client and --manual --")
        lines.append("")
    print("\n".join(lines))

    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax[0, 0].plot(c["timestamp"], c["people"], marker="o", lw=1.2)
    ax[0, 0].set_title("People per frame"); ax[0, 0].set_ylim(bottom=0)
    ax[0, 1].plot(c["timestamp"], c["response_ms"], label="total response", marker="o", lw=1.2)
    ax[0, 1].plot(c["timestamp"], c["server_proc_ms"], label="YOLO on VM", marker="o", lw=1.2)
    ax[0, 1].set_title("Response time (ms)"); ax[0, 1].legend(); ax[0, 1].set_ylim(bottom=0)
    ax[1, 0].bar(range(n), (c["bytes_sent"] + c["bytes_received"]) / 1024)
    ax[1, 0].set_title("Data per frame (KB)"); ax[1, 0].set_xlabel("frame #")
    if len(m):
        ax[1, 1].plot(m["timestamp"], m["cpu_system_pct"], label="CPU %")
        ax[1, 1].plot(m["timestamp"], m["ram_system_pct"], label="RAM %")
        ax[1, 1].set_ylim(0, 105); ax[1, 1].legend()
    ax[1, 1].set_title("VM CPU / RAM")
    for a in (ax[0, 0], ax[0, 1], ax[1, 1]):
        a.grid(alpha=0.3); a.tick_params(axis="x", rotation=30)
    ax[1, 0].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

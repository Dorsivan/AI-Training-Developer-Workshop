#!/usr/bin/env python3
"""Compare the aggregated and disaggregated benchmark sweeps point by point.

Usage:
    python3 compare.py results/qwen-aggregated.log results/qwen-disaggregated.log

Reads the RESULT_JSON lines that benchmark-job.yaml prints after each
(input length, request rate) point and prints one table per prompt length.
Rows where the disaggregated deployment has lower p99 ITL are marked with
'<<'. Standard library only, so it runs anywhere.
"""
import json
import sys


def load(path):
    points = {}
    with open(path, encoding="utf-8") as log:
        for line in log:
            # Search, don't anchor: library noise without a trailing newline
            # can end up glued in front of the marker.
            if "RESULT_JSON " in line:
                result = json.loads(line.split("RESULT_JSON ", 1)[1])
                points[(result["input_len"], float(result["request_rate"]))] = result
    if not points:
        sys.exit(f"No RESULT_JSON lines in {path} - did the benchmark finish?")
    return points


def fmt(value, width=7, digits=0):
    return f"{value:>{width}.{digits}f}" if isinstance(value, (int, float)) else f"{'-':>{width}}"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    agg, dis = load(sys.argv[1]), load(sys.argv[2])

    common = sorted(set(agg) & set(dis))
    only = sorted(set(agg) ^ set(dis))
    if only:
        print(f"Skipping points measured on one side only: {only}\n")

    wins = []
    p90_wins = []
    for input_len in sorted({k[0] for k in common}):
        print(f"=== input {input_len} tokens "
              f"(output {agg[common[0]]['output_len']} tokens) ===")
        print(f"{'rate':>5} | {'ITL p50':>15} | {'ITL p90':>15} | {'ITL p99':>15} | "
              f"{'TTFT p50':>15} | {'req/s done':>13} | {'fail':>7} |")
        print(f"{'':>5} | {'agg':>7} {'dis':>7} | {'agg':>7} {'dis':>7} | {'agg':>7} {'dis':>7} | "
              f"{'agg':>7} {'dis':>7} | {'agg':>6} {'dis':>6} | {'agg':>3} {'dis':>3} |")
        for key in [k for k in common if k[0] == input_len]:
            a, d = agg[key], dis[key]
            better = (isinstance(a.get("p99_itl_ms"), (int, float))
                      and isinstance(d.get("p99_itl_ms"), (int, float))
                      and d["p99_itl_ms"] < a["p99_itl_ms"])
            if (isinstance(a.get("p90_itl_ms"), (int, float))
                    and isinstance(d.get("p90_itl_ms"), (int, float))
                    and d["p90_itl_ms"] < a["p90_itl_ms"]):
                p90_wins.append((key, a["p90_itl_ms"], d["p90_itl_ms"]))
            if better:
                wins.append((key, a["p99_itl_ms"], d["p99_itl_ms"],
                             a.get("median_ttft_ms"), d.get("median_ttft_ms")))
            print(f"{key[1]:>5.2f} | "
                  f"{fmt(a.get('median_itl_ms'))} {fmt(d.get('median_itl_ms'))} | "
                  f"{fmt(a.get('p90_itl_ms'))} {fmt(d.get('p90_itl_ms'))} | "
                  f"{fmt(a.get('p99_itl_ms'))} {fmt(d.get('p99_itl_ms'))} | "
                  f"{fmt(a.get('median_ttft_ms'))} {fmt(d.get('median_ttft_ms'))} | "
                  f"{fmt(a.get('request_throughput'), 6, 2)} {fmt(d.get('request_throughput'), 6, 2)} | "
                  f"{fmt(a.get('failed'), 3)} {fmt(d.get('failed'), 3)} |"
                  f"{' <<' if better else ''}")
        print()

    print("Latencies in ms. '<<' = disaggregated has lower p99 ITL.")
    print("If 'req/s done' falls well below the offered rate, that side is saturated")
    print("(requests are queueing), and its latencies at that point mostly measure the queue.\n")
    if wins:
        print("Points where disaggregated wins on p99 ITL:")
        for (input_len, rate), a_itl, d_itl, a_ttft, d_ttft in wins:
            ttft = (f", TTFT p50 {a_ttft:.0f} -> {d_ttft:.0f} ms"
                    if isinstance(a_ttft, (int, float)) and isinstance(d_ttft, (int, float)) else "")
            print(f"  input {input_len:>5} @ {rate:.2f} req/s: p99 ITL "
                  f"{a_itl:.0f} -> {d_itl:.0f} ms ({100 * (a_itl - d_itl) / a_itl:.0f}% lower){ttft}")
    else:
        print("Disaggregated did not beat aggregated on p99 ITL at any point.")
    if p90_wins:
        print("\nPoints where disaggregated also wins on p90 ITL:")
        for (input_len, rate), a_itl, d_itl in p90_wins:
            print(f"  input {input_len:>5} @ {rate:.2f} req/s: p90 ITL {a_itl:.0f} -> {d_itl:.0f} ms")
    else:
        print("\nDisaggregated did not beat aggregated on p90 ITL at any point.")


if __name__ == "__main__":
    main()

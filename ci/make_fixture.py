"""Create a small synthetic CSV for CI.

This fixture matches the nine-column input schema and includes a few dirty
rows so the pipeline's validation/cleaning paths run in CI. It is not the
production dataset.
"""

import csv
import datetime as dt
import random

COLUMNS = ["timestamp", "src_ip", "dst_ip", "port", "bytes",
           "protocol", "status", "label", "anomaly_type"]

random.seed(42)
rows = []
for _ in range(500):
    ts = dt.datetime(2024, 1, 1) + dt.timedelta(
        seconds=random.randint(0, 365 * 24 * 3600 - 1)
    )
    rows.append({
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "src_ip": f"10.0.{random.randint(0, 255)}.{random.randint(1, 254)}",
        "dst_ip": f"192.168.{random.randint(0, 255)}.{random.randint(1, 254)}",
        "port": random.choice([22, 53, 80, 443, 8080, 3306]),
        "bytes": random.randint(64, 10_000_000),
        "protocol": random.choice(["TCP", "UDP", "HTTP", "HTTPS", "DNS"]),
        "status": random.choice(["SUCCESS", "TIMEOUT", "RESET", "REFUSED"]),
        "label": random.choice(["benign"] * 19 + ["malicious"]),
        "anomaly_type": random.choice(["", "", "", "", "port_scan", "ddos"]),
    })

# A few intentionally dirty rows.
rows.append({**rows[0]})  # duplicate
rows.append({**rows[1], "timestamp": "not-a-timestamp"})
rows.append({**rows[2], "port": "0"})
rows.append({**rows[3], "bytes": "-1"})
rows.append({**rows[4], "status": ""})

with open("network_logs_dirty.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} fixture rows to network_logs_dirty.csv")

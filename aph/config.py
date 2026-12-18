import os
from pathlib import Path

DATA = Path(os.environ.get("APH_DATA", "data"))
RESULTS = Path(os.environ.get("APH_RESULTS", "results"))
UA = "adaptive-phish-research/0.1"
SEED = 0
PDB_REPO = "https://github.com/Phishing-Database/Phishing.Database.git"
PDB_FILE = "phishing-domains-ACTIVE.txt"
CERTPL_LOG = "https://hole.cert.pl/domains/v2/actions_{year}.log"
CERTPL_YEARS = range(2020, 2027)
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"
CC_GRAPH_BASE = "https://data.commoncrawl.org/projects/hyperlinkgraph"
# Quarterly Common Crawl domain-graph releases, with the last month each one covers.
GRAPH_RELEASES = {
    "cc-main-2019-20-nov-dec-jan": "2020-01",
    "cc-main-2020-feb-mar-may": "2020-05",
    "cc-main-2020-jul-aug-sep": "2020-09",
    "cc-main-2020-21-oct-nov-jan": "2021-01",
    "cc-main-2021-feb-apr-may": "2021-05",
    "cc-main-2021-jun-jul-sep": "2021-09",
    "cc-main-2021-22-oct-nov-jan": "2022-01",
    "cc-main-2022-may-jun-aug": "2022-08",
    "cc-main-2022-23-sep-nov-jan": "2023-01",
    "cc-main-2023-mar-may-oct": "2023-10",
    "cc-main-2023-24-sep-nov-feb": "2024-02",
    "cc-main-2024-feb-apr-may": "2024-05",
    "cc-main-2024-jun-jul-aug": "2024-08",
    "cc-main-2024-aug-sep-oct": "2024-10",
    "cc-main-2024-oct-nov-dec": "2024-12",
    "cc-main-2025-jan-feb-mar": "2025-03",
    "cc-main-2025-apr-may-jun": "2025-06",
    "cc-main-2025-jul-aug-sep": "2025-09",
    "cc-main-2025-oct-nov-dec": "2025-12",
    "cc-main-2026-jan-feb-mar": "2026-03",
    "cc-main-2026-apr-may-jun": "2026-06",
    "cc-main-2026-jul-aug-sep": "2026-09",
}
# The release the long-tail benign pool is sampled from.
LONGTAIL_RELEASE = "cc-main-2024-aug-sep-oct"
# A release is assumed usable this many months after its last crawl month (publication lag).
GRAPH_LAG_MONTHS = 2


def _cpu_quota() -> int:
    """CPUs actually available: the cgroup quota if there is one (containers often report
    every host core in os.cpu_count() but are throttled to far fewer)."""
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            q = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            p = int(f.read())
        if q > 0:
            return max(1, q // p)
    except OSError:
        pass
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(1, int(q) // int(p))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


CPUS = int(os.environ.get("APH_CPUS", _cpu_quota()))

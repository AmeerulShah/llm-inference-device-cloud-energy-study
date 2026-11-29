#!/bin/bash
# Lists release assets of the public trace repositories (GitHub API, unauthenticated).
cd ${PROJ:?export PROJ=<repository root>}
for r in Azure/AzurePublicDataset uw-syfi/TraceLab HPMLL/BurstGPT; do
  echo "== $r"
  curl -s "https://api.github.com/repos/$r/releases?per_page=20" | /usr/bin/python3 -c '
import json,sys
for rel in json.load(sys.stdin):
    for a in rel.get("assets",[]): print(rel["tag_name"], a["size"], a["browser_download_url"], sep="\t")'
done > lab/probe/trace_assets.txt 2>&1

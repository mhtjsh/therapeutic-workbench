#!/usr/bin/env bash
# Download per-type OptimusKG parquet files (Harvard Dataverse doi:10.7910/DVN/IYNGEV) with curl.
# (the python `optimuskg` client gets HTTP 403 from Dataverse here; curl works.)
set -euo pipefail
OUT=${1:-data/optimuskg}
curl -fsSL "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/IYNGEV" |
python3 -c "
import sys,json
for f in json.load(sys.stdin)['data']['latestVersion']['files']:
    d=f.get('directoryLabel','')
    if d: print(f['dataFile']['id'],d+'/'+f['label'],f['dataFile']['filesize'])" |
while read id path size; do
  [ -f "$OUT/$path" ] && [ "$(stat -c%s "$OUT/$path")" = "$size" ] && continue
  mkdir -p "$OUT/$(dirname $path)"; echo "get $path"
  curl -fsSL -o "$OUT/$path" "https://dataverse.harvard.edu/api/access/datafile/$id"
done
echo done

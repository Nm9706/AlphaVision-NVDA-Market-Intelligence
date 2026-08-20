import json

PROC_DIR = "/home/claude/alphavision/processed"
SRC_DIR = "/home/claude/alphavision/src"
OUT_DIR = "/home/claude/alphavision/outputs"

with open(f"{PROC_DIR}/dashboard_data.json") as f:
    data = json.load(f)

with open(f"{SRC_DIR}/dashboard_template.html") as f:
    template = f.read()

final_html = template.replace("__DASHBOARD_DATA__", json.dumps(data))

with open(f"{OUT_DIR}/AlphaVision_Dashboard.html", "w") as f:
    f.write(final_html)

import os
size_mb = os.path.getsize(f"{OUT_DIR}/AlphaVision_Dashboard.html") / (1024*1024)
print(f"Built AlphaVision_Dashboard.html: {size_mb:.2f} MB")

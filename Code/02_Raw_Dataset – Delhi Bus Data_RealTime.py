"""
=============================================================================
Delhi Bus Transit Data — Local Test Ingestion Script
=============================================================================
NOTE:
  Live production data collection and scheduled compilation for the Delhi
  transit dataset has been decoupled into a dedicated repository using
  Oracle Cloud Infrastructure (OCI):
  👉 https://github.com/vishall211/Delhi-Bus-Data-Automation

  This local script is kept here for quick ad-hoc tests and debugging.
=============================================================================
"""

import sys
import os
import requests
import pandas as pd
from google.transit import gtfs_realtime_pb2
from datetime import datetime

# Find project root and add to sys.path so we can import secrets
project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project not in sys.path:
    sys.path.insert(0, project)

# Connect to the Delhi real-time API using local credentials
try:
    from credentials import DELHI_API_KEY as api_key
except (ImportError, AttributeError):
    api_key = os.environ.get("DELHI_API_KEY", "")

if not api_key or "PASTE" in api_key:
    print("Error: Delhi OTD API key not found!")
    print("Please copy credentials_template.py to credentials.py and add your API key.")
    sys.exit(1)

url = (
    "https://dts-backend.transportstack.in/api/dataset/otd/get-file"
    "?agency=delhi-buses&category=realtime_gtfs&filename=VehiclePositions.pb"
)

folder = os.path.join(project, "Datasets", "Delhi Bus Transit Data")
os.makedirs(folder, exist_ok=True)


# Download the data
print("Downloading Delhi bus data...")

response = requests.get(
    url,
    headers={"x-api-key": api_key},
    timeout=(15, 90),
)
if response.status_code != 200:
    print("API Error:", response.status_code)
    print(response.text)
    sys.exit(1)
print("Download successful!")


# Read the actual GTFS-RT response
feed = gtfs_realtime_pb2.FeedMessage()
feed.ParseFromString(response.content)


# Extract whatever is actually present
rows = []

for entity in feed.entity:
    if not entity.HasField("vehicle"):
        continue
    vehicle = entity.vehicle

    row = {"entity_id": entity.id}

    # Get every field defined in the vehicle message
    for field, value in vehicle.ListFields():

        name = field.name

        if field.message_type is not None:

            # Handle nested messages such as vehicle, trip and position
            for sub_field, sub_value in value.ListFields():

                row[f"{name}_{sub_field.name}"] = str(sub_value)
        else:
            row[name] = value

    rows.append(row)


# Put the extracted data into a CSV
df = pd.DataFrame(rows)

now = datetime.now()

filename = now.strftime("Delhi Bus - %d %b %Y – %-I:%M %p.csv")

filepath = os.path.join(folder, filename)

df.to_csv(filepath, index=False)

print("\nNumber of records:", len(df))
print("Columns found:")
print(df.columns.tolist())

print("\nCSV saved:")
print(filepath)

print("\nDone!")
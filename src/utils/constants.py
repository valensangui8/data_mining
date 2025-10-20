"""
Centralized constants for Munic data processing.
"""

# Raw column names from CSVs
COL_TIME = "time"
COL_RECEIVED_AT = "received_at"
COL_EVENT_ID = "cloud_event_id"
COL_GPS_SPEED = "TRACKS.MUNIC.GPS_SPEED (km/h)"
COL_OBD_SPEED = "TRACKS.MUNIC.MDI_OBD_SPEED (km/h)"
COL_OBD_FUEL = "TRACKS.MUNIC.MDI_OBD_FUEL (ml)"

# Derived/normalized column names
COL_SPEED = "speed_kmh"
COL_SPEED_MS = "speed_ms"
COL_ACCEL = "accel_ms2"
COL_JERK = "jerk_ms3"
COL_FUEL_CUM_ML = "fuel_cumulative_ml"
COL_FUEL_RATE_ML_S = "fuel_rate_ml_s"
COL_TRIP_ID = "trip_id"

# Defaults
MIN_COLUMNS = [COL_TIME, COL_GPS_SPEED, COL_OBD_SPEED, COL_OBD_FUEL]
MAX_SPEED_KMH = 180.0
MAX_ABS_ACCEL_MS2 = 4.0
TRIP_GAP_SECONDS = 300  # 5 minutes
MIN_TRIP_DURATION_SECONDS = 300  # 5 minutes
MIN_TRIP_DISTANCE_METERS = 2000  # 2 km


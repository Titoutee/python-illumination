from geometry.plane import Plane
from geometry.pyramid import Pyramid
from geometry.scene import Scene
from utils.vec3 import vec3
import matplotlib.pyplot as plt
from geometry.mesh import Mesh
import warnings
import numpy as np
from numba import njit, prange
from geometry.triangle import calcul_eclairement_triangle

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the weather file directly from the zip (or extracted .txt path)
df = pd.read_csv(
    "meteo.txt",
    sep=r"\s+",
    header=0,              # Use the first row as header
    skiprows=[1],          # Skip the units row (mm/dd/yyyy, hh:mm, Deg, W/m2, etc.)
    na_values=[-99, -99.0] # Automatically convert -99 error flags to NaN
)

# 2. Combine Date and Time into a proper datetime column (ENTPE uses MM/DD/YYYY)
df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%m/%d/%Y %H:%M")

# 3. Filter for a single day (e.g., July 15, 2025)
day_df = df[(df["Alts"] > 55) & (df["Eeg"] >= 0) & (df["Eed"] >= 0)]

def sun_xyz_from_weather(alts_deg: float, azis_deg: float, dist: float = 1.496e11) -> np.ndarray:
    """Convert ENTPE weather Alts (deg) and Azis (deg, N->E) to scene [x, y, z] (East, North, Up)."""
    alt = np.deg2rad(alts_deg)
    az = np.deg2rad(azis_deg)
    
    x = dist * np.cos(alt) * np.sin(az)  # East (+X)
    y = dist * np.cos(alt) * np.cos(az)  # North (+Y)
    z = dist * np.sin(alt)                    # Up (+Z)
         # Up
    return np.array([x, y, z], dtype=np.float64)


if __name__ == "__main__":
    source = vec3(500, 600, 700)
    
    scene = Scene(1, Mesh.from_files("sommets.mat", "triangles.mat"))
    # scene = scene + plane
    res = 10
    triangle = Mesh([[0, 0, 0], [100, 0, 0], [0, 100, 0]], triangles=[[0, 1, 2]], materials=[1], name="Triangle")
    print(f"Tessellating scene with resolution {res}...")
    scene.tessellate(res)
    # scene = Scene(1, triangle)
    

    row = day_df.iloc[len(day_df) // 2]
    tri = []
    irradiances = []  #

    dt = row["datetime"]
    eeg = row["Eeg"]
    eed = row["Eed"]
            
    solar_dt = dt - pd.Timedelta(hours=1)  # Adjust for solar time if needed
    day = [solar_dt.day, solar_dt.month, solar_dt.year]
    hour = [solar_dt.hour, solar_dt.minute]
    sunxyz = sun_xyz_from_weather(row["Alts"], row["Azis"])
    source = vec3(*sunxyz)
    shadows = triangle.compute_shadows(source)
    assert(len(shadows) == 1)

    irradiances = scene.eclairement(source, eeg, eed)
    print(irradiances)
    tri = [i for i in range(len(irradiances))]

    plt.figure(figsize=(10, 5))
    plt.plot(tri, irradiances, label="Triangle #10 (W/m²)", color="darkorange", linewidth=2)
    # plt.plot(times, eeg_l, label="eeg", color="red", linewidth=2) # This tests whether the global irradiance is equal to the pretended Eeg.
    
    plt.title("Calibrated Solar Irradiance Over Time")
    plt.xlabel("Time (Local Winter Time)")
    plt.ylabel("Irradiance (W/m²)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()
    scene.display(source, irradiances)

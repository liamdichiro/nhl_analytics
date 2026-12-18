import matplotlib.pyplot as plt
from sportypy.surfaces.hockey import NHLRink

rink = NHLRink(
    rink_updates={
        "bench_length": 0.0,
        "bench_depth": 0.0,
        "penalty_box_length": 0.0,
        "penalty_box_depth": 0.0,
    }
)

fig, ax = plt.subplots(figsize=(8, 8))
rink.draw(ax=ax, display_range="offense")
plt.show()
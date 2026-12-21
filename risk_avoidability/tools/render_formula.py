import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "stix"

formula = r"$\mathrm{cost}=w_s P_{hit}+w_a\frac{|a|}{a_{cap}}+w_j\min\left(1,\frac{j}{j_{cap}}\right)+w_y\frac{|y|}{3.5}+w_\ell\frac{|\Delta_{lane}|}{3.5}+w_e\cdot\mathrm{effort}$"

fig = plt.figure(figsize=(0.1, 0.1))
t = fig.text(0, 0, formula, fontsize=30)
fig.canvas.draw()
bbox = t.get_window_extent()
fig.set_size_inches(bbox.width / 100 + 0.2, bbox.height / 100 + 0.2)
plt.savefig(
    "/sessions/keen-charming-ridef42d7d/mnt/outputs/cost_formula.png",
    dpi=300,
    transparent=True,
    bbox_inches="tight",
    pad_inches=0.04,
)
print("done")

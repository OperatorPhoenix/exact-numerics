"""geometry/ — exact geometry for piecewise-linear (bias-free ReLU) nets (Stage 3, ATLAS_TOOLS_MANIFEST §3.4).

A DISTINCT capability class from the transformer fan: where the net is positively-homogeneous (no biases), its activation
charts are CONES and exact quantities are sums over the chart/cone geometry — accuracy as a solid-angle arc-sum, the
mean as a chart-sum, the deep cloud read in closed form — with NO Monte Carlo. The functions are defined in `atoms.py`
(gated by `--self-test`); these modules are the labeled DRAWERS (the manifest's geometry layout):
  - `cones.py`    — the cone compiler + the accuracy certificate (accuracy = ΣΩ(correct)/4π on S²; the T=2 wedge).
  - `cloud.py`    — the arc-cosine cloud reader (the per-neuron mean of a deep random ReLU net in closed form).
  - `chartsum.py` — the E[ReLU] chart-sum + κ4 cumulants over the ReLU charts.
"""

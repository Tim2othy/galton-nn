import matplotlib.pyplot as plt
import numpy as np


class GaltonBoard:
    """
    A Galton board where each node holds a weight w in [0, 1]:
    the probability a ball goes LEFT. Right probability is (1 - w).

    Layer i (0-indexed) has (i + 1) nodes, so the full board has
    num_layers * (num_layers + 1) / 2 weights, stored in a lower-triangular
    matrix of shape (num_layers, num_layers).

    Forward pass: propagates a probability distribution from the single
    entry node down to (num_layers + 1) output bins.
    """

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        # weights[i, j] = P(go left) at node j in layer i, valid for j <= i
        # Initialise to a fair board (0.5 everywhere)
        self.weights = np.full((num_layers, num_layers), 0.5)
        for i in range(num_layers):
            for j in range(num_layers):
                n = j + 1
                a = i + 1
                self.weights[i,j] = 1 - n / (a+1)

        self._probs = np.zeros((num_layers + 1, num_layers + 1))  # populated by forward()
        self.losses: list[float] = []
        self.weight_history: list[np.ndarray] = []
        self.snapshot_every: int = 1

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self) -> np.ndarray:
        """Return the output probability distribution over (num_layers + 1) bins."""
        n = self.num_layers
        # probs[i, j] = probability of being at node j after passing through layer i
        probs = np.zeros((n + 1, n + 1))
        probs[0, 0] = 1.0

        for i in range(n):
            p = probs[i, : i + 1]  # probabilities at layer i
            w = self.weights[i, : i + 1]    # left-probabilities at layer i
            probs[i + 1, : i + 1] += p * w  # go left
            probs[i + 1, 1 : i + 2] += p * (1 - w)  # go right

        self._probs = probs
        return probs[n, : n + 1]

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def loss(self, target: np.ndarray) -> float:
        """MSE between the output distribution and a target distribution."""
        output = self.forward()
        return float(np.mean((output - target) ** 2))

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, target: np.ndarray) -> np.ndarray:
        """
        Compute dL/d(weights) via backprop.
        Assumes forward() was already called (self._probs is populated).
        Returns gradient matrix with the same shape as self.weights.
        """
        n = self.num_layers
        output = self._probs[n, : n + 1]

        d_probs = np.zeros((n + 1, n + 1))
        d_probs[n, : n + 1] = 2 * (output - target) / (n + 1)  # dL/d(output)

        d_weights = np.zeros_like(self.weights)

        for i in range(n - 1, -1, -1):
            p = self._probs[i, : i + 1]
            w = self.weights[i, : i + 1]
            d_left = d_probs[i + 1, : i + 1]
            d_right = d_probs[i + 1, 1 : i + 2]

            # gradient w.r.t. weights: p * (d_left - d_right)
            d_weights[i, : i + 1] = p * (d_left - d_right)

            # gradient w.r.t. incoming probabilities
            d_probs[i, : i + 1] += d_left * w + d_right * (1 - w)

        return d_weights

    def plot(self, target: np.ndarray) -> None:
        """Plot the current output distribution overlaid with the target."""

        output = self.forward()
        x = np.arange(self.num_layers + 1)
        width = 0.4

        _, ax = plt.subplots(figsize=(10, 5))
        ax.bar(
            x - width / 2, target, width, label="Target", color="steelblue", alpha=0.8
        )
        ax.bar(x + width / 2, output, width, label="Output", color="coral", alpha=0.8)
        ax.set_xlabel("Bin")
        ax.set_ylabel("Probability")
        ax.set_title("Galton Board — target vs output")
        ax.set_xticks(x)
        ax.legend()
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Gradient descent step + training loop
    # ------------------------------------------------------------------

    def step(self, target: np.ndarray, lr: float) -> float:
        """One gradient descent step. Returns the loss before the update."""
        current_loss = self.loss(target)  # also populates self._probs
        d_weights = self.backward(target)
        self.weights -= lr * d_weights
        self.weights = np.clip(self.weights, 0.0, 1.0)
        return current_loss

    def train(
        self, target: np.ndarray, epochs: int, lr: float, snapshot_every: int = 1
    ) -> None:
        self.losses = []
        self.weight_history = []
        self.snapshot_every = snapshot_every
        for epoch in range(epochs):
            loss = self.step(target=target, lr=lr)
            self.losses.append(loss)
            if epoch % snapshot_every == 0:
                self.weight_history.append(self.weights.copy())
            if epoch % (epochs // 10) == 0:
                print(f"epoch {epoch:4d}  loss={loss:.6f}")
            if loss < 0.000001:
                print("stopping early, loss is very low")
                break
            

    def plot_loss(self) -> None:
        _, ax = plt.subplots(figsize=(10, 4))
        ax.plot(self.losses, color="steelblue")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.set_title("Training loss")
        plt.tight_layout()
        plt.show()

    def export_html(self, path: str = "weights.html", target: np.ndarray | None = None) -> None:
        """Generate a self-contained HTML visualiser of weight evolution over training."""
        import json

        # Precompute output distribution for every snapshot
        orig = self.weights.copy()
        outputs = []
        for snap in self.weight_history:
            self.weights = snap
            outputs.append(self.forward().tolist())
        self.weights = orig

        snapshots = [w.tolist() for w in self.weight_history]
        data_json = json.dumps(
            {
                "numLayers": self.num_layers,
                "snapshotEvery": self.snapshot_every,
                "snapshots": snapshots,
                "outputs": outputs,
                "target": target.tolist() if target is not None else None,
                "losses": self.losses,
            },
            separators=(",", ":"),
        )

        n = self.num_layers
        node_r = max(4, min(18, int(280 / max(n, 1))))
        h_gap = node_r * 2.6
        v_gap = node_r * 2.6
        svg_w = int((n + 1) * h_gap + node_r * 2)
        svg_h = int(n * v_gap + node_r * 2)
        cx0 = svg_w / 2

        circles = []
        for i in range(n):
            for j in range(i + 1):
                cx = cx0 + (j - i / 2) * h_gap
                cy = node_r + i * v_gap
                circles.append(
                    f'<circle id="n{i}_{j}" cx="{cx:.1f}" cy="{cy:.1f}"'
                    f' r="{node_r}" fill="#ffffff" stroke="#33384a" stroke-width="1"/>'
                )
        circles_html = "\n".join(circles)

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Galton Board — Weight Visualizer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #16213e; color: #e0e0e0; font-family: sans-serif;
          display: flex; flex-direction: column; align-items: center; padding: 16px; gap: 10px; }}
  h2 {{ font-size: 15px; opacity: 0.7; letter-spacing: 1px; }}
  #info {{ font-size: 13px; opacity: 0.85; }}
  #legend {{ display: flex; align-items: center; gap: 6px; font-size: 12px; opacity: 0.7; }}
  #grad {{ width: 120px; height: 10px; border-radius: 3px; }}
  svg {{ display: block; }}
  #controls {{ display: flex; align-items: center; gap: 10px; width: {svg_w}px; max-width: 95vw; }}
  #slider {{ flex: 1; accent-color: #e15759; }}
  button {{ background: #e15759; color: #fff; border: none; padding: 5px 16px;
            border-radius: 4px; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #c94042; }}
  canvas {{ display: block; opacity: 0.85; }}
</style>
</head>
<body>
<h2>GALTON BOARD — WEIGHT EVOLUTION</h2>
<div id="info">Epoch <b id="ep">0</b> &nbsp;|&nbsp; Loss <b id="ls">-</b></div>
<div id="legend"><span>0</span><canvas id="grad" width="120" height="10"></canvas><span>1</span>&nbsp;&nbsp;P(go left)</div>
<svg id="board" width="{svg_w}" height="{svg_h}" style="max-width:95vw">
{circles_html}
</svg>
<div id="controls">
  <button id="btn">&#9654; Play</button>
  <input type="range" id="slider" min="0" value="0">
</div>
<canvas id="dc" width="{svg_w}" height="120" style="max-width:95vw"></canvas>
<canvas id="lc" width="{svg_w}" height="90" style="max-width:95vw"></canvas>
<script>
const D = {data_json};
const n = D.numLayers;
const frames = D.snapshots.length;
const slider = document.getElementById('slider');
const btn = document.getElementById('btn');
const epEl = document.getElementById('ep');
const lsEl = document.getElementById('ls');
const dc = document.getElementById('dc');
const dctx = dc.getContext('2d');
const lc = document.getElementById('lc');
const ctx = lc.getContext('2d');

slider.max = frames - 1;

function lerp(a, b, t) {{ return a + (b - a) * t; }}

function biasWeight(x) {{
  if (x >= 0.5) return Math.sqrt(2 * (x - 0.5)) / 2 + 0.5;
  else          return -Math.sqrt(2 * (0.5 - x)) / 2 + 0.5;
}}

function weightColor(w) {{
  w = biasWeight(w);
  const blue = [78, 121, 167], white = [255, 255, 255], red = [225, 87, 89];
  let r, g, b;
  if (w <= 0.5) {{
    const t = w * 2;
    r = lerp(blue[0], white[0], t);
    g = lerp(blue[1], white[1], t);
    b = lerp(blue[2], white[2], t);
  }} else {{
    const t = (w - 0.5) * 2;
    r = lerp(white[0], red[0], t);
    g = lerp(white[1], red[1], t);
    b = lerp(white[2], red[2], t);
  }}
  return `rgb(${{Math.round(r)}},${{Math.round(g)}},${{Math.round(b)}})`;
}}

// Draw legend using the exact same colour function
(function() {{
  const gc = document.getElementById('grad');
  const gx = gc.getContext('2d');
  const W = gc.width, H = gc.height;
  for (let px = 0; px < W; px++) {{
    gx.fillStyle = weightColor(px / (W - 1));
    gx.fillRect(px, 0, 1, H);
  }}
}})();

function render(fi) {{
  const snap = D.snapshots[fi];
  for (let i = 0; i < n; i++) {{
    for (let j = 0; j <= i; j++) {{
      const el = document.getElementById(`n${{i}}_${{j}}`);
      if (el) el.setAttribute('fill', weightColor(snap[i][j]));
    }}
  }}
  const epoch = fi * D.snapshotEvery;
  epEl.textContent = epoch;
  const li = Math.min(epoch, D.losses.length - 1);
  lsEl.textContent = D.losses[li].toFixed(6);
  drawDist(fi);
  drawLoss(fi);
}}

function drawDist(fi) {{
  const W = dc.width, H = dc.height;
  dctx.clearRect(0, 0, W, H);
  const output = D.outputs[fi];
  const target = D.target;
  const bins = output.length;
  const pad = 4;
  const slotW = (W - pad * 2) / bins;
  const barW = slotW * 0.4;
  const maxVal = Math.max(...output, ...(target || [0]));
  const scale = (H - pad * 2 - 12) / (maxVal || 1);

  for (let b = 0; b < bins; b++) {{
    const x0 = pad + b * slotW + slotW * 0.1;
    // target bar
    if (target) {{
      const th = target[b] * scale;
      dctx.fillStyle = 'rgba(78,121,167,0.75)';
      dctx.fillRect(x0, H - pad - th, barW, th);
    }}
    // output bar
    const oh = output[b] * scale;
    dctx.fillStyle = 'rgba(225,87,89,0.85)';
    dctx.fillRect(x0 + barW, H - pad - oh, barW, oh);
  }}
  // legend
  dctx.font = '11px sans-serif';
  dctx.fillStyle = 'rgba(78,121,167,0.9)';
  dctx.fillRect(8, 6, 10, 10);
  dctx.fillStyle = '#ccc';
  dctx.fillText('target', 22, 15);
  dctx.fillStyle = 'rgba(225,87,89,0.9)';
  dctx.fillRect(70, 6, 10, 10);
  dctx.fillStyle = '#ccc';
  dctx.fillText('output', 84, 15);
}}

function drawLoss(fi) {{
  const W = lc.width, H = lc.height;
  ctx.clearRect(0, 0, W, H);
  const losses = D.losses;
  const maxL = Math.max(...losses);
  const minL = Math.min(...losses);
  const range = maxL - minL || 1;
  ctx.beginPath();
  ctx.strokeStyle = '#4e79a7';
  ctx.lineWidth = 1.5;
  for (let i = 0; i < losses.length; i++) {{
    const x = (i / (losses.length - 1)) * W;
    const y = H - 4 - ((losses[i] - minL) / range) * (H - 8);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }}
  ctx.stroke();
  const epoch = fi * D.snapshotEvery;
  const x = (Math.min(epoch, losses.length - 1) / (losses.length - 1)) * W;
  ctx.beginPath();
  ctx.strokeStyle = '#e15759';
  ctx.lineWidth = 1.5;
  ctx.moveTo(x, 0);
  ctx.lineTo(x, H);
  ctx.stroke();
}}

slider.addEventListener('input', () => render(+slider.value));

let playing = false, timer = null;
btn.addEventListener('click', () => {{
  playing = !playing;
  btn.textContent = playing ? '⏸ Pause' : '▶ Play';
  if (playing) {{
    timer = setInterval(() => {{
      const next = (+slider.value + 1) % frames;
      slider.value = next;
      render(next);
      if (next === frames - 1) {{
        playing = false;
        btn.textContent = '▶ Play';
        clearInterval(timer);
      }}
    }}, 80);
  }} else {{
    clearInterval(timer);
  }}
}});

render(0);
</script>
</body>
</html>"""

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Saved visualizer to {path}")

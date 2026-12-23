import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from model import GaltonBoard

st.set_page_config(page_title="Galton Board Trainer", layout="centered")
st.title("Galton Board — Interactive Trainer")

# --- Sidebar controls ---
with st.sidebar:
    st.header("Configuration")
    num_layers   = st.slider("Layers",         3,   20,   10)
    epochs       = st.slider("Epochs",       100, 5000, 1000, step=100)
    lr           = st.slider("Learning rate", 0.1,  50.0,  5.0, step=0.1)
    snapshot_every = max(1, epochs // 200)

    st.header("Target distribution")
    target_type = st.radio("Shape", ["Quadratic (U-shaped)", "Flat (uniform)", "Custom"])

num_bins = num_layers + 1

if target_type == "Quadratic (U-shaped)":
    t = np.array([(i - (num_bins - 1) / 2) ** 2 for i in range(num_bins)], dtype=float)
elif target_type == "Flat (uniform)":
    t = np.ones(num_bins, dtype=float)
else:
    st.subheader("Custom target weights")
    cols = st.columns(min(num_bins, 6))
    raw = []
    for b in range(num_bins):
        with cols[b % len(cols)]:
            raw.append(st.number_input(f"bin {b}", min_value=0.0, value=1.0, step=0.1, key=f"b{b}"))
    t = np.array(raw, dtype=float)

t /= t.sum() if t.sum() > 0 else 1

st.subheader("Target preview")
st.bar_chart({"probability": t})

if st.button("Train", type="primary"):
    with st.spinner("Training…"):
        board = GaltonBoard(num_layers)
        board.train(t, epochs=epochs, lr=lr, snapshot_every=snapshot_every)
        board.export_html("/tmp/weights.html", target=t)

    st.success(f"Done — final loss: {board.losses[-1]:.6f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Loss curve")
        st.line_chart(board.losses)
    with col2:
        st.subheader("Output vs target")
        output = board.forward()
        st.bar_chart({"target": t, "output": output})

    st.subheader("Weight evolution")
    html_content = open("/tmp/weights.html", encoding="utf-8").read()
    components.html(html_content, height=820, scrolling=True)

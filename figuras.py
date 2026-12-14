"""Genera las figuras del informe en figuras/. Ejecutar: python figuras.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

os.makedirs("figuras", exist_ok=True)
GREY, BLUE, LIGHT, RED, GREEN = "#7a7a7a", "#1f5fa8", "#dce8f5", "#c0392b", "#2e8b57"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- Roofline
PEAK, BW = 989, 3.35  # TFLOP/s, TB/s
ridge = PEAK / BW
ai = np.logspace(-1, 4, 400)
roof = np.minimum(PEAK, ai * BW)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.loglog(ai, roof, color="black", lw=2)
ax.loglog(ai, np.minimum(PEAK * 0.4, ai * BW), color=GREY, lw=1, ls="--")
ax.text(2000, PEAK * 0.4 * 0.8, "40 % del pico (sostenido)", color=GREY, ha="center", va="top", fontsize=8.5)
ax.axvline(ridge, color=GREY, lw=0.8, ls=":")
ax.text(ridge * 1.08, 1.0, f"cresta = {ridge:.0f} FLOP/B", color=GREY, fontsize=8.5)
ax.text(3, 150, "zona memory-bound", color=GREY, fontsize=9, ha="center")
ax.text(1500, PEAK * 1.15, "zona compute-bound (989 TFLOP/s)", color="black", fontsize=9, ha="center")
pts = [("Suma residual", 1 / 6, GREY), ("SwiGLU", 4 / 6, GREY), ("RMSNorm", 1.25, GREY),
       ("GEMM atención\n(4096×4096)", 1365, BLUE), ("GEMM feed-forward\n(4096×11008)", 1727, BLUE)]
offs = {"Suma residual": (0, -18), "SwiGLU": (-30, 8), "RMSNorm": (0, -20),
        "GEMM atención\n(4096×4096)": (-60, -38), "GEMM feed-forward\n(4096×11008)": (8, -38)}
for name, x, c in pts:
    y = min(PEAK, x * BW)
    ax.plot(x, y, "o", color=c, ms=8, zorder=3)
    ax.annotate(f"{name}\nIA={x:,.2f}" if x < 10 else f"{name}\nIA={x:.0f}", (x, y),
                textcoords="offset points", xytext=offs[name], fontsize=8, color=c, ha="center",
                va="top" if offs[name][1] < 0 else "bottom")
ax.set_xlabel("Intensidad aritmética (FLOP/byte)")
ax.set_ylabel("Rendimiento alcanzable (TFLOP/s)")
ax.set_title("Las multiplicaciones de matrices (>95 % de los FLOP) son compute-bound en una H100",
             fontsize=10.5, loc="left")
ax.set_ylim(0.1, 3000); ax.set_xlim(0.1, 10000)
fig.text(0.01, 0.01, "Fuente: cálculo propio (calculos.py). H100 SXM: 989 TFLOP/s BF16, 3,35 TB/s HBM3 (valores nominales aprox.)",
         fontsize=7.5, color=GREY)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figuras/roofline.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Amdahl
p = np.logspace(0, 4, 300)
am = lambda s, n: 1 / (s + (1 - s) / n)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.loglog(p, p, color=GREY, lw=1, ls=":", label="Ideal (lineal)")
ax.loglog(p, p - 0.002 * (p - 1), color=GREEN, lw=1.2, ls="--", label="Gustafson, s = 0,2 % (escalado débil)")
ax.loglog(p, am(0.0002, p), color=GREY, lw=1, alpha=0.6, label="Amdahl, s = 0,02 % (solo código secuencial)")
ax.loglog(p, am(0.01, p), color=GREY, lw=1, alpha=0.6, ls="-.", label="Amdahl, s = 1 % (escenario pesimista)")
ax.loglog(p, am(0.002, p), color=BLUE, lw=2.4, label="Amdahl, s = 0,2 % (valor de trabajo)")
ax.axhline(500, color=BLUE, lw=0.8, ls=":")
ax.text(9000, 560, "techo de Amdahl 1/s = 500", ha="right", color=BLUE, fontsize=8.5)
for n in [10, 100, 1000]:
    s_ = am(0.002, n)
    ax.plot(n, s_, "o", color=BLUE, ms=6)
    ax.annotate(f"p={n}: S={s_:.1f}\n(efic. {s_/n*100:.0f} %)", (n, s_), textcoords="offset points",
                xytext=(8, -26), fontsize=8, color=BLUE)
s64 = am(0.002, 64)
ax.plot(64, s64, "D", color=RED, ms=8, zorder=4)
ax.annotate(f"Propuesta: 64 GPUs\nS={s64:.1f} (efic. {s64/64*100:.0f} %)", (64, s64), textcoords="offset points",
            xytext=(-120, 12), fontsize=8.5, color=RED, fontweight="bold")
ax.set_xlabel("Número de GPUs (p)"); ax.set_ylabel("Speedup S(p)")
ax.set_title("Con s = 0,2 % el speedup se aplana por encima de ~500 GPUs", fontsize=10.5, loc="left")
ax.legend(fontsize=7.8, loc="upper left", bbox_to_anchor=(0, 0.93), frameon=False)
ax.set_xlim(1, 10000); ax.set_ylim(1, 10000)
fig.tight_layout(); fig.savefig("figuras/amdahl.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Comunicación
fig, ax = plt.subplots(figsize=(8, 2.4))
labels = ["Cómputo de un paso (64 GPUs)", "Allreduce con Ethernet 100 GbE", "Allreduce con InfiniBand NDR"]
vals = [7.83, 1.96, 0.061]
cols = [GREY, RED, BLUE]
ax.barh(labels[::-1], vals[::-1], color=cols[::-1], height=0.55)
for i, v in enumerate(vals[::-1]):
    ax.text(v + 0.08, i, f"{v:.2f} s" if v > 0.1 else f"{v:.3f} s", va="center", fontsize=9)
ax.set_xlabel("segundos por paso de entrenamiento"); ax.set_xlim(0, 9)
ax.set_title("Con InfiniBand la sincronización cuesta <1 % del paso; con 100 GbE, un 25 %", fontsize=10.5, loc="left")
fig.tight_layout(); fig.savefig("figuras/comunicacion.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- helpers diagramas
def box(ax, x, y, w, h, text, fc="white", ec="black", lw=1.2, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")

def arrow(ax, a, b, color="black", style="-|>", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=lw, linestyle=ls))

# ---------------------------------------------------------------- Paso de entrenamiento
fig, ax = plt.subplots(figsize=(10, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
ax.set_title("Un paso de entrenamiento: todo es paralelo salvo la barrera final (≈0,9 s de 7,8 s)",
             fontsize=11, loc="left")
y = 18
box(ax, 1, y, 14, 9, "Lectura de\nmicro-batches\n(prefetch, NVMe)", fc=LIGHT, ec=BLUE)
box(ax, 19, y, 18, 9, "Forward\n16 micro-batches\n(acumulación)", fc=LIGHT, ec=BLUE)
box(ax, 41, y, 20, 9, "Backward +\nAllreduce por cubos\n(solapados)", fc=LIGHT, ec=BLUE)
box(ax, 65, y, 15, 9, "Barrera global\nfin Allreduce +\nall-gather ZeRO-1", fc="#f6dcd8", ec=RED, bold=True, fs=8.5)
box(ax, 84, y, 14, 9, "Paso del\noptimizador\n(repartido)", fc=LIGHT, ec=BLUE)
for a, b in [(15, 37 - 18), (37, 41), (61, 65), (80, 84)]:
    pass
arrow(ax, (15, y + 4.5), (19, y + 4.5)); arrow(ax, (37, y + 4.5), (41, y + 4.5))
arrow(ax, (61, y + 4.5), (65, y + 4.5)); arrow(ax, (80, y + 4.5), (84, y + 4.5))
ax.annotate("", xy=(8, y), xytext=(91, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1,
            connectionstyle="arc3,rad=-0.12", ls="--"))
ax.text(50, 3, "siguiente paso (238.419 pasos en total)  ·  cada 250 pasos (~33 min): checkpoint asíncrono",
        ha="center", fontsize=8.5, color=GREY)
ax.text(1, 31, "Azul = paralelo en las 64 GPUs      Rojo = sincronización global (fracción secuencial efectiva)",
        fontsize=8.5, color=GREY)
fig.tight_layout(); fig.savefig("figuras/paso.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Arquitectura
fig, ax = plt.subplots(figsize=(10, 6.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
ax.set_title("Arquitectura propuesta: 8 nodos × 8 H100 unidos por InfiniBand NDR sin bloqueo",
             fontsize=11, loc="left")
# usuarios / login
box(ax, 2, 56, 18, 8, "Usuarios\n(SSH / VPN)", fs=8.5)
box(ax, 26, 56, 22, 8, "Nodo login +\ncontrolador Slurm", fs=8.5)
box(ax, 54, 56, 20, 8, "Registro de\nimágenes Apptainer", fs=8.5)
box(ax, 78, 56, 20, 8, "Nodo on-premise\ndesarrollo (híbrido)", fs=8.5, fc="#eeeeee")
arrow(ax, (20, 60), (26, 60)); arrow(ax, (48, 60), (54, 60), style="<|-|>")
# switch IB
box(ax, 2, 40, 96, 7, "Switch InfiniBand NDR 400 Gb/s (64 puertos, no bloqueante) — RDMA / GPUDirect",
    fc=LIGHT, ec=BLUE, bold=True, fs=8.5)
ax.text(37, 52, "Slurm reparte trabajos por la red de gestión (Ethernet, aparte)", fontsize=7.5, color=GREY, ha="center")
# nodos
for i in range(8):
    x = 2 + i * 12.2
    box(ax, x, 20, 11, 14, f"Nodo {i+1}\n8× H100 80 GB\nNVLink/NVSwitch\n2 TB RAM\n15 TB NVMe", fs=7.2)
    arrow(ax, (x + 5.5, 34), (x + 5.5, 40), color=BLUE, style="<|-|>", lw=1.6)
ax.text(98, 48, "8 enlaces de 400 Gb/s por nodo (1 por GPU)", ha="right", fontsize=7.8, color=BLUE)
# almacenamiento
box(ax, 8, 2, 40, 10, "Sistema de archivos paralelo (Lustre)\n100 TB · ≥20 GB/s · datos + checkpoints", fs=8.5)
box(ax, 56, 2, 36, 10, "Almacenamiento de objetos\n(archivo de checkpoints y modelos)", fs=8.5, fc="#eeeeee")
arrow(ax, (28, 20), (28, 12), style="<|-|>"); arrow(ax, (48, 7), (56, 7))
ax.text(29, 15.5, "red de almacenamiento (todos los nodos)", fontsize=7.5, color=GREY)
fig.tight_layout(); fig.savefig("figuras/arquitectura.png", dpi=200); plt.close(fig)
print("Figuras generadas en figuras/")

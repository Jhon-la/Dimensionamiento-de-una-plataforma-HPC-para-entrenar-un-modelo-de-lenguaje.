"""
Cálculos del Proyecto 2 — Dimensionamiento de una plataforma HPC
Caso: entrenamiento (pre-training) de un LLM de 7B parámetros con 1T tokens.

Ejecutar:  python calculos.py
Todas las cifras del informe salen de este script. Si cambias un supuesto
(arriba del todo), vuelve a ejecutarlo y actualiza el informe.
"""

# ----------------------------- SUPUESTOS ------------------------------------
N = 7e9                  # parámetros del modelo
D = 1e12                 # tokens de entrenamiento
SEQ = 4096               # longitud de contexto (tokens por secuencia)
GLOBAL_BATCH_SEQ = 1024  # secuencias por paso (batch global)
HIDDEN = 4096            # dimensión oculta
FFN = 11008              # dimensión de la capa feed-forward (SwiGLU)
LAYERS = 32

GPU_PEAK = 989e12        # H100 SXM, BF16 denso, FLOP/s (hoja del fabricante, aprox.)
GPU_BW = 3.35e12         # H100 SXM, HBM3, B/s (aprox.)
GPU_MEM = 80e9           # B
MFU = 0.40               # fracción del pico realmente sostenida (supuesto)
P_DESIGN = 64            # GPUs de la propuesta (8 nodos x 8)

S_EFF = 0.002            # fracción secuencial efectiva (justificada abajo)

# ----------------------------- 2.1 COSTE TOTAL -----------------------------
C = 6 * N * D
sustained = MFU * GPU_PEAK
T1 = C / sustained
print("== 2.1 Problema ==")
print(f"FLOP totales (6ND):          {C:.3e}")
print(f"T en 1 GPU H100 (40% MFU):   {T1:.3e} s = {T1/3600:,.0f} GPU-h = {T1/86400:,.0f} días = {T1/86400/365:.2f} años")
for name, flops in [("CPU sobremesa ~1 TFLOP/s", 1e12), ("GPU consumo ~80 TFLOP/s sostenidos", 80e12)]:
    print(f"  {name}: {C/flops/86400/365:,.1f} años")

bytes_state = 16 * N   # bf16 pesos(2)+grads(2)+fp32 maestro(4)+m(4)+v(4)
print(f"Estado de entrenamiento (16 B/param): {bytes_state/1e9:.0f} GB  (> {GPU_MEM/1e9:.0f} GB de una GPU)")
ckpt = 14 * N          # sin gradientes
print(f"Checkpoint (14 B/param):     {ckpt/1e9:.0f} GB")
print(f"Dataset tokenizado (uint16): {D*2/1e12:.1f} TB")

# ----------------------------- 2.2 ROOFLINE --------------------------------
print("\n== 2.2 Roofline ==")
ridge = GPU_PEAK / GPU_BW
print(f"Punto de cresta H100: {ridge:.0f} FLOP/B")

def gemm_ai(M, K, Nn, b=2):
    flops = 2 * M * K * Nn
    byts = b * (M * K + K * Nn + M * Nn)
    return flops / byts

M = SEQ  # micro-batch de 1 secuencia = 4096 tokens
kernels = {
    "GEMM atención QKV/salida (4096x4096)": gemm_ai(M, HIDDEN, HIDDEN),
    "GEMM feed-forward (4096x11008)": gemm_ai(M, HIDDEN, FFN),
    "RMSNorm (~5 FLOP / 4 B)": 5 / 4,
    "Activación SwiGLU (~4 FLOP / 6 B)": 4 / 6,
    "Suma residual (1 FLOP / 6 B)": 1 / 6,
}
for k, ai in kernels.items():
    perf = min(GPU_PEAK, ai * GPU_BW)
    print(f"  {k:40s} IA = {ai:8.2f}  -> techo {perf/1e12:7.1f} TFLOP/s  ({'compute' if ai > ridge else 'memory'}-bound)")

# ----------------------------- 2.2 FRACCIÓN SECUENCIAL ---------------------
print("\n== 2.2 Fracción secuencial ==")
steps = D / (GLOBAL_BATCH_SEQ * SEQ)
step_T1 = T1 / steps
print(f"Pasos de entrenamiento:  {steps:,.0f}")
print(f"Trabajo por paso en 1 GPU: {step_T1:.1f} s")
n_ckpt_run = steps / 250  # checkpoint cada 250 pasos (ver 2.5)
serial_strict = 900 + n_ckpt_run * 10 + steps * 0.02 + 1800
print(f"Secuencial estricto (arranque, checkpoints, control, export): {serial_strict:,.0f} s -> s = {serial_strict/T1*100:.3f} %")
non_overlap = 0.3 + 0.5 + 0.1
print(f"Sincronización no solapable por paso: {non_overlap:.1f} s -> s_eff = {non_overlap/step_T1*100:.2f} %")

# ----------------------------- 2.4 AMDAHL / GUSTAFSON ----------------------
print("\n== 2.4 Escalabilidad ==")
amdahl = lambda s, p: 1 / (s + (1 - s) / p)
gust = lambda s, p: p - s * (p - 1)
for p in [10, 64, 100, 128, 256, 512, 1000]:
    sa = amdahl(S_EFF, p)
    print(f"  p={p:5d}  Amdahl S={sa:7.1f}  eficiencia={sa/p*100:5.1f}%   Gustafson S={gust(S_EFF, p):7.1f}")
print(f"  Límite Amdahl 1/s = {1/S_EFF:.0f}")
for s in [0.0002, 0.002, 0.01]:
    print(f"  sensibilidad s={s*100:.2f}%: S(10)={amdahl(s,10):.1f} S(100)={amdahl(s,100):.1f} S(1000)={amdahl(s,1000):.1f}")

T64 = T1 * (S_EFF + (1 - S_EFF) / P_DESIGN)
print(f"Tiempo con {P_DESIGN} GPUs: {T64/86400:.1f} días ({T64/steps:.2f} s/paso)")
print(f"GPU-horas de la ejecución principal: {T64*P_DESIGN/3600:,.0f}")

# ----------------------------- 2.5 COMUNICACIÓN ----------------------------
print("\n== 2.5 Comunicaciones ==")
grad = 2 * N  # gradientes bf16
gpn = 8; nodes = P_DESIGN // gpn
inter_per_gpu = 2 * (nodes - 1) / nodes * grad / gpn  # allreduce jerárquico
ib_per_gpu = 50e9   # NDR 400 Gb/s = 50 GB/s, 1 NIC por GPU
eth_per_node = 12.5e9  # 100 GbE por nodo
t_ib = inter_per_gpu / ib_per_gpu
t_eth = inter_per_gpu * gpn / eth_per_node
print(f"Gradientes por paso: {grad/1e9:.0f} GB; tráfico inter-nodo por GPU: {inter_per_gpu/1e9:.2f} GB")
print(f"  InfiniBand NDR (8x400G/nodo): {t_ib:.3f} s  = {t_ib/(T64/steps)*100:.1f}% del paso")
print(f"  Ethernet 100 GbE (1/nodo):    {t_eth:.2f} s  = {t_eth/(T64/steps)*100:.1f}% del paso")

# ----------------------------- 2.5 ALMACENAMIENTO --------------------------
print("\n== 2.5 Almacenamiento ==")
read_rate = GLOBAL_BATCH_SEQ * SEQ * 2 / (T64 / steps)
print(f"Lectura de datos: {read_rate/1e6:.1f} MB/s (trivial)")
import math
delta, mtbf = 10, 24 * 3600
tau = math.sqrt(2 * delta * mtbf)
print(f"Intervalo óptimo de checkpoint (Young, δ=10 s, MTBF=24 h): {tau/60:.0f} min")
ckpt_every = 250
n_ckpt = steps / ckpt_every
print(f"Checkpoint cada {ckpt_every} pasos = {ckpt_every*T64/steps/60:.0f} min -> {n_ckpt:,.0f} checkpoints, {n_ckpt*ckpt/1e12:.0f} TB escritos en total")
print(f"Tiempo de escritura de 1 checkpoint a 20 GB/s: {ckpt/20e9:.1f} s")

# ----------------------------- 2.6 MEMORIA POR GPU -------------------------
print("\n== 2.6 Memoria por GPU (ZeRO-1, DP=64, micro-batch 1x4096) ==")
w_g = 4 * N
opt = 12 * N / P_DESIGN
act = SEQ * 1 * HIDDEN * 34 * LAYERS  # Korthikanti et al., con FlashAttention
print(f"Pesos+gradientes bf16: {w_g/1e9:.1f} GB | optimizador repartido: {opt/1e9:.2f} GB | activaciones: {act/1e9:.1f} GB")
print(f"Total ~ {(w_g+opt+act)/1e9:.0f} GB + ~5 GB buffers de 80 GB")

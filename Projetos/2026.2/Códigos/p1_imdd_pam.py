# %% [markdown]
# # Projeto 1 – Enlaces IM/DD PAM-4 para interconexão de data centers:
# # análise de penalidades
#
# **TDI – UFCG – 2026.2** – código-modelo (ponto de partida)
#
# Cadeia simulada:
#
#     bits -> PAM-4 (Gray) -> pulso NRZ -> MZM (laser CW) -> fibra (perda + dispersão)
#          -> atenuador (ROP) -> fotodiodo PIN (banda B + ruído) -> amostragem
#          -> [equalizador FFE] -> decisão -> BER
#
# Ideia central do projeto: medir **penalidades de potência**. Para cada
# configuração, obtém-se a curva BER x potência óptica recebida (ROP) e a
# **sensibilidade** (ROP necessária para BER = BER_REF). A penalidade de uma
# configuração é a diferença entre a sua sensibilidade e a de um caso de
# referência (back-to-back, banda larga).
#
# O que vocês devem fazer está marcado com `TODO` e descrito no guia.

# %%
import os
import numpy as np
import matplotlib.pyplot as plt

from optic.utils import parameters, dBm2W
from optic.comm.sources import bitSource
from optic.comm.modulation import modulateGray
from optic.comm.metrics import fastBERcalc, theoryBER
from optic.dsp.core import upsample, pulseShape, firFilter, pnorm, anorm
from optic.dsp.equalization import ffe
from optic.models.devices import mzm, photodiode
from optic.models.channels import linearFiberChannel
from optic.plot import eyediagram

os.makedirs("figuras", exist_ok=True)

# %% [markdown]
# ## 1. Parâmetros do sistema
#
# Estes são os "parâmetros sistêmicos" cujo efeito vocês vão quantificar.

# %%
M = 4                 # PAM-4
Rs = 53.125e9         # taxa de símbolos (baud) -> 106,25 Gb/s brutos
SpS = 8               # amostras por símbolo na simulação
Fs = SpS * Rs
nSymbols = 2**16
k = int(np.log2(M))

# Modulador Mach-Zehnder (polarizado em quadratura)
Vpi = 2.0
Vb = -Vpi/2
modIndex = 0.6        # fração da excursão máxima de tensão (0 < modIndex <= 1)
Ptx_dBm = 3.0         # potência do laser

# Fibra (banda O por padrão)
band = "O"


def fibra_params(band):
    """(Fc, alpha [dB/km], D [ps/nm/km]) para as bandas O e C."""
    if band == "O":
        return 228.85e12, 0.35, 2.0      # perto do zero de dispersão
    return 193.1e12, 0.20, 17.0          # banda C


Fc, alpha, D = fibra_params(band)

# Receptor
B_pd = 0.75 * Rs      # banda de -3 dB do receptor (fotodiodo + amplificador)
in_density = 20e-12   # densidade de corrente de ruído do receptor (A/sqrt(Hz))

BER_REF = 1e-3        # BER de referência para medir sensibilidade e penalidade

print(f"Taxa bruta: {k*Rs/1e9:.2f} Gb/s; BER de referência = {BER_REF:.0e}")

# %% [markdown]
# ## 2. Blocos do sistema

# %%
paramBits = parameters()
paramBits.nBits = k * nSymbols
paramBits.mode = "random"
paramBits.seed = 123
bitsTx = bitSource(paramBits)


def transmissor(bits, modIndex=modIndex):
    """Sinal PAM-4 NRZ -> MZM. Retorna o campo óptico, os símbolos e o sinal elétrico."""
    symbTx = pnorm(modulateGray(bits, M, "pam"))
    paramPulse = parameters()
    paramPulse.pulseType = "nrz"
    paramPulse.SpS = SpS
    pulse = pulseShape(paramPulse)
    sigTx = anorm(firFilter(pulse, upsample(symbTx, SpS)))   # excursão em [-1, 1]

    paramMZM = parameters()
    paramMZM.Vpi = Vpi
    paramMZM.Vb = Vb
    u = modIndex * (Vpi/2) * sigTx                           # tensão de RF aplicada
    Ai = np.sqrt(dBm2W(Ptx_dBm))                             # laser CW ideal
    return mzm(Ai, u, paramMZM), symbTx, sigTx


def fibra(Ein, L, band="O"):
    if L == 0:
        return Ein
    Fc, alpha, D = fibra_params(band)
    paramCh = parameters()
    paramCh.L = L
    paramCh.alpha = alpha
    paramCh.D = D
    paramCh.Fc = Fc
    paramCh.Fs = Fs
    return linearFiberChannel(Ein, paramCh)


def atenuador(E, Prx_dBm):
    """Ajusta a potência óptica média recebida (ROP)."""
    return E * np.sqrt(dBm2W(Prx_dBm) / np.mean(np.abs(E)**2))


def fotodiodo(E, B, seed=None):
    """Receptor: fotodiodo PIN (OptiCommPy, modelo ideal: i = R|E|^2) seguido de
    ruído térmico/TIA branco e de um filtro gaussiano de banda B (-3 dB em B).
    O ruído é somado ANTES do filtro, de modo que a variância do ruído na saída
    cresce com B (compromisso ruído x ISI)."""
    paramPD = parameters()
    paramPD.ideal = True
    paramPD.R = 1.0
    paramPD.Fs = Fs
    I = photodiode(E, paramPD)
    rng = np.random.default_rng(seed)
    I = I + in_density * np.sqrt(Fs/2) * rng.standard_normal(I.size)   # ruído branco
    f = np.fft.fftfreq(I.size, 1/Fs)
    H = np.exp(-np.log(2)/2 * (f/B)**2)                                  # |H(B)|^2 = 1/2
    return np.real(np.fft.ifft(np.fft.fft(I) * H))


def amostra(I, symbTx, discard=200):
    """Remove o nível DC, escolhe o melhor instante de amostragem dentro do
    símbolo (sincronismo ideal) e normaliza para potência unitária."""
    I = I - np.mean(I)
    best = (np.inf, None)
    for off in range(SpS):
        y = pnorm(I[off::SpS])
        ber = fastBERcalc(y[discard:-discard], symbTx[discard:-discard], M, "pam")[0][0]
        if ber < best[0]:
            best = (ber, y)
    return best[1]


def mede_ber(y, symbTx, discard=200):
    BER, SER, SNR = fastBERcalc(y[discard:-discard], symbTx[discard:-discard], M, "pam")
    return BER[0], SNR[0]


# %% [markdown]
# ## 3. Ferramentas para medir penalidades

# %%
def curva_ber_rop(Ech, symbTx, ROP, B, equalizador=None):
    """BER x ROP para um campo óptico já propagado (Ech)."""
    ber = np.zeros(ROP.size)
    for j, P in enumerate(ROP):
        y = amostra(fotodiodo(atenuador(Ech, P), B, seed=j), symbTx)
        if equalizador is not None:
            y = equalizador(y)
        ber[j] = mede_ber(y, symbTx)[0]
    return ber


def sensibilidade(ROP, BER, ber_ref=BER_REF):
    """ROP necessária para BER = ber_ref, por interpolação linear de log10(BER).
    Retorna NaN se a curva não cruza ber_ref no intervalo simulado."""
    ok = BER > 0
    x, y = ROP[ok], np.log10(BER[ok])
    for i in range(len(y) - 1):
        if (y[i] - np.log10(ber_ref)) * (y[i+1] - np.log10(ber_ref)) <= 0:
            return x[i] + (np.log10(ber_ref) - y[i]) * (x[i+1] - x[i]) / (y[i+1] - y[i])
    return np.nan


ROP = np.arange(-18, 2, 1.0)      # dBm

# %% [markdown]
# ## 4. Etapa 0/1 – Validação em back-to-back (B2B) e caso de referência

# %%
Etx, symbTx, sigTx = transmissor(bitsTx)
P = np.abs(Etx)**2
print(f"Potência após o MZM: {10*np.log10(P.mean()/1e-3):.2f} dBm, "
      f"razão de extinção ~ {10*np.log10(P.max()/P.min()):.1f} dB")

BER_b2b = curva_ber_rop(Etx, symbTx, ROP, B=B_pd)
S_ref = sensibilidade(ROP, BER_b2b)
print(f"Sensibilidade B2B (referência): {S_ref:.2f} dBm")

# Validação: BER x SNR elétrica estimada, comparada com a teoria de PAM-4
SNR_b2b = np.array([mede_ber(amostra(fotodiodo(atenuador(Etx, p), B_pd, seed=j), symbTx), symbTx)[1]
                    for j, p in enumerate(ROP)])
plt.figure(figsize=(6, 4.2))
s = np.linspace(SNR_b2b.min(), SNR_b2b.max(), 200)
plt.semilogy(s, [theoryBER(M, e - 10*np.log10(2*k), "pam") for e in s], "k-",
             label="teoria PAM-4 (ruído gaussiano)")
ok = BER_b2b > 0
plt.semilogy(SNR_b2b[ok], BER_b2b[ok], "o", mfc="none", label="simulação B2B")
plt.ylim(1e-5, 0.5); plt.grid(True, which="both", alpha=0.3)
plt.xlabel("SNR elétrica estimada (dB)"); plt.ylabel("BER"); plt.legend()
plt.tight_layout(); plt.savefig("figuras/p1_validacao.pdf")

I_eye = fotodiodo(atenuador(Etx, -6.0), B_pd, seed=1)
I_eye = I_eye - np.mean(I_eye)
eyediagram(I_eye[1000:1000 + 500*SpS], 500*SpS, SpS, n=3, ptype="fast",
           plotlabel="B2B, ROP = -6 dBm")
plt.savefig("figuras/p1_olho_b2b.png", dpi=150)

# %% [markdown]
# ## 5. Etapa 2 – Penalidade x índice de modulação do MZM
#
# Exemplo pronto: três valores. TODO: varrer mais valores, traçar a penalidade
# (e a razão de extinção) em função de modIndex e explicar o mínimo.

# %%
plt.figure(figsize=(6, 4.2))
for mi in [0.3, 0.6, 0.9]:
    E, sT, _ = transmissor(bitsTx, modIndex=mi)
    ber = curva_ber_rop(E, sT, ROP, B=B_pd)
    S = sensibilidade(ROP, ber)
    ok = ber > 0
    plt.semilogy(ROP[ok], ber[ok], "o-", mfc="none",
                 label=f"modIndex = {mi}: penalidade = {S - S_ref:+.2f} dB")
plt.axhline(BER_REF, color="k", ls="--", lw=1)
plt.ylim(1e-5, 0.5); plt.grid(True, which="both", alpha=0.3)
plt.xlabel("ROP (dBm)"); plt.ylabel("BER"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figuras/p1_pen_modindex.pdf")

# %% [markdown]
# ## 6. Etapa 3 – Penalidade x banda do receptor (B/Rs)

# %%
B_rel = np.array([0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.2])
pen_B = np.zeros(B_rel.size)
for i, b in enumerate(B_rel):
    ber = curva_ber_rop(Etx, symbTx, ROP, B=b*Rs)
    pen_B[i] = sensibilidade(ROP, ber) - S_ref
    print(f"B = {b:.2f} Rs: penalidade = {pen_B[i]:.2f} dB")

plt.figure(figsize=(6, 4))
plt.plot(B_rel, pen_B, "o-")
plt.axvline(0.5, color="gray", ls=":", label="banda de Nyquist ($R_s/2$)")
plt.xlabel(r"$B/R_s$"); plt.ylabel("penalidade de potência (dB)")
plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("figuras/p1_pen_banda.pdf")

# %% [markdown]
# ## 7. Etapa 4 – Penalidade x comprimento da fibra (bandas O e C)

# %%
lengths = np.array([0, 1, 2, 4, 6, 10])
plt.figure(figsize=(6, 4))
for bd in ["O", "C"]:
    pen = []
    for Li in lengths:
        ber = curva_ber_rop(fibra(Etx, Li, bd), symbTx, ROP, B=B_pd)
        pen.append(sensibilidade(ROP, ber) - S_ref)
    print(f"banda {bd}:", np.round(pen, 2))
    plt.plot(lengths, pen, "o-", label=f"banda {bd}")
plt.xlabel("L (km)"); plt.ylabel("penalidade de potência (dB)")
plt.title("pontos ausentes: BER_REF não alcançada (penalidade 'infinita')", fontsize=8)
plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("figuras/p1_pen_comprimento.pdf")

# TODO (Etapa 4): medir a resposta em frequência do enlace (razão entre as DEPs da
# corrente recebida e do sinal elétrico transmitido, sem ruído: fotodiodo ideal) e
# comparar com |cos(pi*lambda^2*D*L*f^2/c)|, localizando o primeiro nulo.

# %% [markdown]
# ## 8. Etapa 5 – Equalização passo a passo
#
# Cenário com ISI: banda C, L = 3 km, receptor de banda estreita (0,4 Rs),
# potência recebida 4 dB acima da sensibilidade B2B.
#
# **Passo 1.** Estimar a resposta ao pulso amostrada do canal completo,
# h_k = E[y_n a_{n-k}] / E[a^2]  (os símbolos são descorrelacionados, então a
# correlação cruzada entre a saída e a entrada "isola" cada coeficiente h_k).
#
# **Passo 2.** Calcular a distorção de pico  D = sum_{k != 0} |h_k| / |h_0|.
# Se D >= 1, o olho está fechado mesmo sem ruído.
#
# **Passo 3.** Projetar um equalizador zero-forcing (ZF) de N coeficientes:
# escolher w tal que a convolução h * w seja o mais próxima possível de um
# impulso (solução de mínimos quadrados de um sistema linear).
#
# **Passo 4.** Comparar com o equalizador adaptativo LMS do OptiCommPy
# (que encontra w sozinho a partir de uma sequência de treinamento).

# %%
B_eq = 0.4 * Rs
E_isi = fibra(Etx, 3.0, "C")
y_isi = amostra(fotodiodo(atenuador(E_isi, S_ref + 4), B_eq, seed=7), symbTx)
a = symbTx[:y_isi.size]

# Passo 1 – resposta ao pulso amostrada (lags -K..K)
K = 6
lags = np.arange(-K, K + 1)
h = np.array([np.mean(y_isi[K:-K] * np.roll(a, lag)[K:-K]) for lag in lags]) / np.mean(a**2)

# Passo 2 – distorção de pico
h0 = h[K]
Dpk = (np.sum(np.abs(h)) - np.abs(h0)) / np.abs(h0)
print(f"h_0 = {h0:.3f}, distorção de pico D = {Dpk:.2f}")

plt.figure(figsize=(6, 3.5))
plt.stem(lags, h)
plt.xlabel("k (símbolos)"); plt.ylabel(r"$h_k$"); plt.grid(alpha=0.3)
plt.title(f"resposta ao pulso amostrada (D = {Dpk:.2f})")
plt.tight_layout(); plt.savefig("figuras/p1_resposta_pulso.pdf")


# Passo 3 – equalizador ZF de N coeficientes por mínimos quadrados
def zf_coeficientes(h, N):
    """w (N coef.) que minimiza ||conv(h, w) - delta||^2, com o impulso no centro."""
    L = len(h) + N - 1
    H = np.zeros((L, N))
    for j in range(N):
        H[j:j + len(h), j] = h          # coluna j = h deslocado de j amostras
    target = np.zeros(L)
    target[(len(h) - 1)//2 + N//2] = 1.0
    w, *_ = np.linalg.lstsq(H, target, rcond=None)
    return w


def aplica_fir(y, w):
    """Filtra y com w e compensa o atraso de N//2 símbolos."""
    N = len(w)
    return np.convolve(y, w)[N//2: N//2 + len(y)]


print(f"sem equalização: BER = {mede_ber(y_isi, symbTx)[0]:.2e}")
for N in [1, 3, 5, 9, 15]:
    w = zf_coeficientes(h, N)
    print(f"ZF, N = {N:2d}: BER = {mede_ber(pnorm(aplica_fir(y_isi, w)), symbTx)[0]:.2e}")

# Passo 4 – equalizador adaptativo LMS do OptiCommPy
paramEq = parameters()
paramEq.nTaps = 9          # número de coeficientes
paramEq.mu = 5e-3          # passo de adaptação
paramEq.SpS = 1
paramEq.nTrain = 5000      # símbolos de treinamento
paramEq.M = M
paramEq.constType = "pam"
y_lms, w_lms = ffe(y_isi, symbTx, paramEq)
n = min(len(y_lms), len(symbTx))
print(f"LMS, N = {paramEq.nTaps}: BER = "
      f"{mede_ber(y_lms[paramEq.nTrain:n], symbTx[paramEq.nTrain:n])[0]:.2e}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(y_isi[1000:], bins=200, alpha=0.6, label="sem equalização")
ax[0].hist(pnorm(aplica_fir(y_isi, zf_coeficientes(h, 9)))[1000:], bins=200, alpha=0.6, label="ZF, N = 9")
ax[0].set_xlabel("amostra na entrada do decisor"); ax[0].legend()
ax[1].stem(np.arange(9) - 4, zf_coeficientes(h, 9))
ax[1].set_xlabel("índice do coeficiente"); ax[1].set_title("coeficientes ZF (N = 9)")
plt.tight_layout(); plt.savefig("figuras/p1_equalizacao.pdf")
plt.show()

# TODO (Etapa 5): para o cenário acima e para L = 0, 1, 2, 4 km (banda C), meça a
# penalidade de potência sem equalização e com ZF de N = 3, 9 e 15 coeficientes.
# Dica: use curva_ber_rop(..., equalizador=lambda y: pnorm(aplica_fir(y, w))),
# com w calculado uma vez para cada L.

# %% [markdown]
# ## 9. Extensão (bônus) – resposta parcial (1 + D) com pré-codificação

# %%
def precodificador(a_idx, M):
    """b_n = (a_n - b_{n-1}) mod M, com a_n inteiros 0..M-1."""
    b = np.zeros_like(a_idx)
    prev = 0
    for n, an in enumerate(a_idx):
        prev = (an - prev) % M
        b[n] = prev
    return b


def decodificador_sem_memoria(c_idx, M):
    """a_n = c_n mod M, em que c_n = b_n + b_{n-1} (2M-1 níveis)."""
    return np.mod(c_idx, M)

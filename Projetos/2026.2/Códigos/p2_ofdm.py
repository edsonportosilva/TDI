# %% [markdown]
# # Projeto 2 – OFDM em canais seletivos em frequência: análise de penalidades
#
# **TDI – UFCG – 2026.2** – código-modelo (ponto de partida)
#
# Cadeia simulada (banda base complexa):
#
#     bits -> 16-QAM (Gray) -> subportadoras de dados + pilotos -> IFFT -> prefixo cíclico
#          -> canal multipercurso h[n] -> desvio de frequência -> AWGN
#          -> remoção do CP -> FFT -> estimação de canal -> equalização de 1 coeficiente
#          -> decisão -> BER
#
# Ideia central do projeto: medir **penalidades de SNR**. Para cada configuração,
# obtém-se a curva BER x Es/N0 e a Es/N0 **requerida** para BER = BER_REF.
# A penalidade é a diferença entre a Es/N0 requerida e a de um caso de referência.
#
# O OFDM está escrito explicitamente em NumPy, para que cada passo fique
# visível. O OptiCommPy é usado no mapeamento, na teoria e nos gráficos; o módulo
# optic.comm.ofdm (modulateOFDM/demodulateOFDM) pode ser usado para conferir.
# O que vocês devem fazer está marcado com `TODO` e descrito no guia.

# %%
import os
import numpy as np
import matplotlib.pyplot as plt

from optic.comm.modulation import modulateGray, grayMapping
from optic.comm.metrics import theoryBER
from optic.dsp.core import pnorm
from optic.plot import pconst

os.makedirs("figuras", exist_ok=True)

# %% [markdown]
# ## 1. Parâmetros do sistema

# %%
M = 16
constType = "qam"
k = int(np.log2(M))

Nfft = 256            # número de subportadoras
Ncp = 16              # comprimento do prefixo cíclico (amostras)
Df = 4                # espaçamento dos pilotos (subportadoras)
nOFDM = 300           # símbolos OFDM por simulação
# Pilotos: sequência QPSK pseudoaleatória conhecida pelo receptor (pilotos todos
# iguais somariam em fase na IFFT e criariam picos enormes no sinal)
pilotSeq = np.exp(1j*(np.pi/4 + np.pi/2*np.random.default_rng(99).integers(0, 4, Nfft)))

BER_REF = 1e-3        # BER de referência para medir Es/N0 requerida e penalidade

constSymb = grayMapping(M, constType)
constSymb = constSymb/np.sqrt(np.mean(np.abs(constSymb)**2))   # E_s = 1

# Canal multipercurso: perfil de atraso exponencial, taps de Rayleigh fixos (semente fixa)
rng_ch = np.random.default_rng(7)
Lh = 8                                     # número de taps (espalhamento de atraso, em amostras)
pdp = np.exp(-np.arange(Lh)/2.0)
h_mp = np.sqrt(pdp/2)*(rng_ch.standard_normal(Lh) + 1j*rng_ch.standard_normal(Lh))
h_mp = h_mp/np.linalg.norm(h_mp)           # ganho médio de potência unitário

# %% [markdown]
# ## 2. Blocos do sistema

# %%
def indices(Df):
    """Pilotos a cada Df subportadoras (Df deve dividir Nfft); o resto é dado."""
    pilotIdx = np.arange(0, Nfft, Df)
    dataIdx = np.setdiff1d(np.arange(Nfft), pilotIdx)
    return pilotIdx, dataIdx


def ofdm_tx(symbData, pilotIdx, dataIdx, Ncp):
    """Monta a grade X (nOFDM x Nfft), aplica a IFFT unitária e insere o CP."""
    X = np.zeros((nOFDM, Nfft), dtype=complex)
    X[:, dataIdx] = symbData.reshape(nOFDM, dataIdx.size)
    X[:, pilotIdx] = pilotSeq[pilotIdx]
    x = np.fft.ifft(X, axis=1, norm="ortho")          # E|x[n]|^2 = E|X_k|^2 = 1
    return np.hstack([x[:, Nfft - Ncp:], x]).flatten()


def ofdm_rx(r, Ncp):
    """Remove o CP e aplica a FFT."""
    r = r[:nOFDM*(Nfft + Ncp)].reshape(nOFDM, Nfft + Ncp)
    return np.fft.fft(r[:, Ncp:], axis=1, norm="ortho")


def canal(x, h, EsN0_dB, eps=0.0, rng=None):
    """Convolução com h[n], desvio de frequência normalizado eps (em unidades do
    espaçamento entre subportadoras) e AWGN. Es/N0 é definida por subportadora."""
    rng = np.random.default_rng() if rng is None else rng
    y = np.convolve(x, h)[:x.size]
    if eps != 0:
        y = y*np.exp(1j*2*np.pi*eps*np.arange(y.size)/Nfft)
    N0 = 10**(-EsN0_dB/10)
    return y + np.sqrt(N0/2)*(rng.standard_normal(y.size) + 1j*rng.standard_normal(y.size)), N0


def estima_ls(Y, pilotIdx):
    """Estimação LS nos pilotos (média sobre os símbolos OFDM) + interpolação
    linear entre pilotos (circular: H_k é periódico em k com período Nfft)."""
    Hp = np.mean(Y[:, pilotIdx]/pilotSeq[pilotIdx], axis=0)
    f = np.arange(Nfft)
    return (np.interp(f, pilotIdx, Hp.real, period=Nfft)
            + 1j*np.interp(f, pilotIdx, Hp.imag, period=Nfft))


def corrige_fase_comum(Y, H, pilotIdx):
    """Estima, em cada símbolo OFDM, a rotação de fase comum a todas as
    subportadoras (causada, p. ex., por desvio de frequência) usando os pilotos,
    e a remove."""
    ref = H[pilotIdx]*pilotSeq[pilotIdx]
    phi = np.angle(np.sum(Y[:, pilotIdx]*np.conj(ref)[None, :], axis=1))
    return Y*np.exp(-1j*phi)[:, None]


def equaliza_zf(Y, H):
    return Y/H


def equaliza_mmse(Y, H, N0):
    return Y*np.conj(H)/(np.abs(H)**2 + N0)


def ceifa(x, mu_dB):
    """Ceifamento da amplitude em A = mu * rms(x), preservando a fase."""
    A = 10**(mu_dB/20)*np.sqrt(np.mean(np.abs(x)**2))
    mag = np.abs(x)
    return np.where(mag > A, A*x/np.maximum(mag, 1e-12), x)


def ber_hd(rx, tx):
    """BER por mínima distância (sem renormalizar rx); erros de bit contados pelo
    XOR dos rótulos Gray (índices da constelação) transmitidos e decididos."""
    it = np.argmin(np.abs(tx[:, None] - constSymb[None, :]), axis=1)
    ir = np.argmin(np.abs(rx[:, None] - constSymb[None, :]), axis=1)
    nerr = np.unpackbits(np.bitwise_xor(it, ir).astype(np.uint8)[:, None], axis=1).sum()
    return nerr/(k*tx.size)


# %% [markdown]
# ## 3. Simulação de uma configuração e medida de penalidade

# %%
def simula(EsN0_range, h=np.array([1.0]), Ncp=Ncp, Df=Df, csi="perfeita",
           eq="zf", eps=0.0, clip_dB=None, seed=0):
    """Retorna a BER para cada Es/N0 da lista, na configuração especificada."""
    rng = np.random.default_rng(seed)
    pilotIdx, dataIdx = indices(Df)
    bits = rng.integers(0, 2, k*nOFDM*dataIdx.size)
    symbTx = pnorm(modulateGray(bits, M, constType))
    x = ofdm_tx(symbTx, pilotIdx, dataIdx, Ncp)
    if clip_dB is not None:
        x = ceifa(x, clip_dB)
    Htrue = np.fft.fft(h, Nfft)
    ber = np.zeros(len(EsN0_range))
    for i, EsN0 in enumerate(EsN0_range):
        r, N0 = canal(x, h, EsN0, eps, rng)
        Y = ofdm_rx(r, Ncp)
        H = Htrue if csi == "perfeita" else estima_ls(Y, pilotIdx)
        Y = corrige_fase_comum(Y, H, pilotIdx)
        Xeq = equaliza_zf(Y, H) if eq == "zf" else equaliza_mmse(Y, H, N0)
        ber[i] = ber_hd(Xeq[:, dataIdx].flatten(), symbTx)
    return ber


def esn0_requerida(EsN0_range, ber, ber_ref=BER_REF):
    """Es/N0 para BER = ber_ref, por interpolação linear de log10(BER)."""
    ok = ber > 0
    x, y = np.asarray(EsN0_range)[ok], np.log10(ber[ok])
    t = np.log10(ber_ref)
    for i in range(len(y) - 1):
        if (y[i] - t)*(y[i+1] - t) <= 0:
            return x[i] + (t - y[i])*(x[i+1] - x[i])/(y[i+1] - y[i])
    return np.nan


# %% [markdown]
# ## 4. Etapa 0 – Validação em AWGN

# %%
g_awgn = np.arange(6, 22, 1.0)
ber_awgn = simula(g_awgn)                       # canal ideal, CSI perfeita
req_awgn = esn0_requerida(g_awgn, ber_awgn)
g_f = np.linspace(g_awgn[0], g_awgn[-1], 200)
ber_teo = np.array([theoryBER(M, e - 10*np.log10(k), constType) for e in g_f])
req_teo = esn0_requerida(g_f, ber_teo)
print(f"Es/N0 requerida (BER = {BER_REF:.0e}): simulação {req_awgn:.2f} dB, teoria {req_teo:.2f} dB")
print(f"Penalidade de energia do CP: 10log10((N+Ncp)/N) = {10*np.log10((Nfft+Ncp)/Nfft):.2f} dB")

plt.figure(figsize=(6, 4.2))
plt.semilogy(g_f, ber_teo, "k-", label="teoria 16-QAM (AWGN)")
ok = ber_awgn > 0
plt.semilogy(g_awgn[ok], ber_awgn[ok], "o", mfc="none", label="OFDM simulado")
plt.axhline(BER_REF, color="gray", ls="--", lw=1)
plt.ylim(1e-5, 0.5); plt.grid(True, which="both", alpha=0.3)
plt.xlabel(r"$E_s/N_0$ por subportadora (dB)"); plt.ylabel("BER"); plt.legend()
plt.tight_layout(); plt.savefig("figuras/p2_validacao.pdf")

# %% [markdown]
# ## 5. O canal multipercurso
#
# Cada subportadora vê um ganho H_k diferente: a SNR efetiva da subportadora k
# é |H_k|^2 Es/N0. A curva de BER média é dominada pelas subportadoras em nulos.

# %%
H_mp = np.fft.fft(h_mp, Nfft)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].stem(np.arange(Lh), np.abs(h_mp))
ax[0].set_xlabel("n (amostras)"); ax[0].set_ylabel(r"$|h[n]|$")
ax[1].plot(np.arange(Nfft), 20*np.log10(np.abs(H_mp)))
ax[1].set_xlabel("subportadora k"); ax[1].set_ylabel(r"$|H_k|^2$ (dB)")
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figuras/p2_canal.pdf")

g_mp = np.arange(10, 40, 2.0)
ber_ref_mp = simula(g_mp, h=h_mp, Ncp=16)         # caso de referência no multipercurso
req_ref_mp = esn0_requerida(g_mp, ber_ref_mp)
print(f"Multipercurso, CP suficiente, CSI perfeita: Es/N0 requerida = {req_ref_mp:.2f} dB "
      f"(penalidade de {req_ref_mp - req_awgn:.2f} dB em relação ao AWGN)")

# %% [markdown]
# ## 6. Etapa 2 – Penalidade x comprimento do prefixo cíclico

# %%
cps = [0, 2, 4, 6, 7, 8, 16, 32]
pen_cp = []
for ncp in cps:
    ber = simula(g_mp, h=h_mp, Ncp=ncp)
    pen_cp.append(esn0_requerida(g_mp, ber) - req_ref_mp)
    print(f"Ncp = {ncp:2d} (Lh - 1 = {Lh-1}): penalidade = {pen_cp[-1]:.2f} dB, "
          f"eficiência = {Nfft/(Nfft+ncp):.3f}")

plt.figure(figsize=(6, 4))
plt.plot(cps, pen_cp, "o-")
plt.axvline(Lh - 1, color="gray", ls=":", label=r"$N_{cp} = L_h - 1$")
plt.xlabel(r"$N_{cp}$ (amostras)"); plt.ylabel("penalidade de $E_s/N_0$ (dB)")
plt.title("pontos ausentes: BER_REF não alcançada", fontsize=8)
plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("figuras/p2_pen_cp.pdf")

# Constelações equalizadas com CP suficiente e insuficiente (Es/N0 alta)
for ncp, nome in [(16, "cp_ok"), (4, "cp_curto")]:
    pilotIdx, dataIdx = indices(Df)
    rng = np.random.default_rng(1)
    s = pnorm(modulateGray(rng.integers(0, 2, k*nOFDM*dataIdx.size), M, constType))
    r, _ = canal(ofdm_tx(s, pilotIdx, dataIdx, ncp), h_mp, 35, rng=rng)
    Xeq = equaliza_zf(ofdm_rx(r, ncp), H_mp)
    pconst(Xeq[:, dataIdx].flatten(), R=1.5)
    plt.savefig(f"figuras/p2_const_{nome}.png", dpi=150)

# %% [markdown]
# ## 7. Etapa 3 – Penalidade da estimação de canal (pilotos)

# %%
for Dfi in [2, 4, 8, 16]:
    ber = simula(g_mp, h=h_mp, Df=Dfi, csi="LS")
    print(f"Df = {Dfi:2d}: penalidade (LS x CSI perfeita) = "
          f"{esn0_requerida(g_mp, ber) - req_ref_mp:.2f} dB, "
          f"fração de pilotos = {indices(Dfi)[0].size/Nfft:.3f}")

# TODO (Etapa 3):
#  a) traçar a penalidade x Df e calcular o erro quadrático médio normalizado da
#     estimação, NMSE = mean|H_est - H|^2 / mean|H|^2;
#  b) implementar a interpolação por DFT: h_est = IFFT dos Nfft/Df valores LS,
#     manter só as primeiras Ncp amostras (zerar o resto) e voltar com FFT de Nfft
#     pontos; repetir a) e relacionar o Df máximo com Nfft/Lh;
#  c) comparar ZF e MMSE (eq="mmse") com CSI perfeita.

# %% [markdown]
# ## 8. Etapa 4 – Penalidade x desvio de frequência da portadora (CFO)

# %%
g_cfo = np.arange(6, 34, 2.0)
for eps in [0.0, 0.01, 0.02, 0.05]:
    ber = simula(g_cfo, eps=eps)
    print(f"eps = {eps:.2f}: Es/N0 requerida = {esn0_requerida(g_cfo, ber):.2f} dB")

# TODO (Etapa 4): traçar a penalidade x eps (AWGN), comparar com a SNR limitada
# pela ICI, e mostrar a constelação para eps = 0,05 (rotação comum + espalhamento).

# %% [markdown]
# ## 9. Etapa 5 – PAPR e penalidade de ceifamento

# %%
pilotIdx, dataIdx = indices(Df)
rng = np.random.default_rng(3)
s = pnorm(modulateGray(rng.integers(0, 2, k*nOFDM*dataIdx.size), M, constType))
xb = ofdm_tx(s, pilotIdx, dataIdx, 0).reshape(nOFDM, Nfft)
p = np.abs(xb)**2
papr = 10*np.log10(p.max(axis=1)/p.mean(axis=1))
p0 = np.linspace(4, 13, 100)
plt.figure(figsize=(6, 3.8))
plt.semilogy(p0, [(papr > v).mean() for v in p0], label=f"simulação, N = {Nfft}")
plt.semilogy(p0, 1 - (1 - np.exp(-10**(p0/10)))**Nfft, "k--", label="aproximação gaussiana")
plt.xlabel(r"PAPR$_0$ (dB)"); plt.ylabel(r"Pr(PAPR > PAPR$_0$)"); plt.ylim(1e-3, 1)
plt.grid(True, which="both", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("figuras/p2_papr_ccdf.pdf")

for mu in [12, 8, 6, 4]:
    ber = simula(g_awgn, clip_dB=mu)
    print(f"ceifamento em {mu} dB acima do rms: penalidade = "
          f"{esn0_requerida(g_awgn, ber) - req_awgn:.2f} dB")
plt.show()

# TODO (Etapa 5): traçar a penalidade x nível de ceifamento; medir a EVM e o
# espectro fora da banda (use superamostragem: zero-padding na IFFT).

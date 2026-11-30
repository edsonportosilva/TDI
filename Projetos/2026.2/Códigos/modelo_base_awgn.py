# %% [markdown]
# # Modelo base: sistema de transmissão digital ponto-a-ponto em canal AWGN
#
# **Transmissão Digital da Informação (TDI) – UFCG – 2026.2 – Projetos**
#
# Este script é o ponto de partida comum a todos os projetos. Ele implementa,
# com o OptiCommPy, a cadeia
#
#     bits -> mapeamento Gray -> formatação de pulso (RRC) -> canal AWGN
#          -> filtro casado -> amostragem -> decisão -> BER
#
# e compara a BER simulada com a curva teórica. **Antes de modificar qualquer
# bloco para o seu projeto, verifique que este modelo reproduz a teoria.**
#
# Instalação: `pip install OptiCommPy` (Python >= 3.10).
#
# O arquivo usa células `# %%`: pode ser executado como script (`python
# modelo_base_awgn.py`), célula a célula no VS Code/Spyder, ou aberto como
# notebook (há uma versão .ipynb na mesma pasta).

# %%
import os
import numpy as np
import matplotlib.pyplot as plt

from optic.utils import parameters
from optic.comm.sources import bitSource
from optic.comm.modulation import modulateGray
from optic.comm.metrics import fastBERcalc, theoryBER
from optic.dsp.core import upsample, pulseShape, firFilter, pnorm
from optic.models.channels import awgn
from optic.plot import pconst, eyediagram, plotPSD

os.makedirs("figuras", exist_ok=True)

# %% [markdown]
# ## 1. Parâmetros do sistema

# %%
M = 16              # ordem da modulação
constType = "qam"   # 'pam', 'qam' ou 'psk'
Rs = 32e9           # taxa de símbolos (baud)
SpS = 8             # amostras por símbolo
Fs = SpS * Rs       # taxa de amostragem da simulação (amostras/s)
rollOff = 0.2       # fator de roll-off do pulso RRC
nFilterTaps = 1025  # nº de coeficientes do filtro RRC (ímpar: atraso inteiro)
nSymbols = 2**17    # número de símbolos por ponto da curva

k = int(np.log2(M))
nBits = k * nSymbols
print(f"Taxa de bits: {k*Rs/1e9:.1f} Gb/s  |  Fs = {Fs/1e9:.0f} GSa/s")

# %% [markdown]
# ## 2. Blocos do transmissor e do receptor
#
# Cada bloco é uma função. Nos projetos, vocês vão substituir ou acrescentar
# blocos (dispositivos ópticos, canal dispersivo, equalizador etc.) mantendo
# essa estrutura modular.

# %%
def transmissor(bits, M, constType, SpS, rollOff, nFilterTaps):
    """Mapeia bits em símbolos (Gray), superamostra e aplica o pulso RRC."""
    symbTx = pnorm(modulateGray(bits, M, constType))      # E_s = 1
    paramPulse = parameters()
    paramPulse.pulseType = "rrc"
    paramPulse.SpS = SpS
    paramPulse.nFilterTaps = nFilterTaps
    paramPulse.rollOff = rollOff
    pulse = pulseShape(paramPulse)
    sigTx = firFilter(pulse, upsample(symbTx, SpS))
    return sigTx, symbTx, pulse


def canal_awgn(sigTx, EsN0_dB, Fs, Rs, real_valued=False, seed=None):
    """Canal AWGN. A SNR é definida na banda B = Rs; com filtro casado RRC,
    a SNR por símbolo na saída do filtro é igual a Es/N0 (sinais complexos).
    Para sinais reais (PAM em banda base) use real_valued=True: nesse caso
    a SNR = 2Es/N0, pois só uma dimensão de ruído (N0/2) afeta o sinal."""
    paramCh = parameters()
    paramCh.snr = EsN0_dB + (10*np.log10(2) if real_valued else 0)
    paramCh.Fs = Fs
    paramCh.B = Rs
    paramCh.complexNoise = not real_valued
    paramCh.seed = seed
    return awgn(sigTx, paramCh)


def receptor(sigRx, pulse, SpS, sampling_offset=0):
    """Filtro casado (o RRC é simétrico: h(-t) = h(t)) + amostragem."""
    sigMF = firFilter(pulse, sigRx)
    symbRx = pnorm(sigMF[sampling_offset::SpS])
    return symbRx, sigMF


# %% [markdown]
# ## 3. Uma realização: constelação, diagrama de olho e DEP

# %%
paramBits = parameters()
paramBits.nBits = nBits
paramBits.mode = "random"
paramBits.seed = 123
bitsTx = bitSource(paramBits)

sigTx, symbTx, pulse = transmissor(bitsTx, M, constType, SpS, rollOff, nFilterTaps)
EbN0_dB = 12.0
EsN0_dB = EbN0_dB + 10*np.log10(k)
sigRx = canal_awgn(sigTx, EsN0_dB, Fs, Rs, real_valued=(constType == "pam"), seed=1)
symbRx, sigMF = receptor(sigRx, pulse, SpS)

discard = 100  # descarta símbolos das bordas (transitório dos filtros)
BER, SER, SNR = fastBERcalc(symbRx[discard:-discard], symbTx[discard:-discard], M, constType)
print(f"Eb/N0 = {EbN0_dB:.1f} dB -> BER = {BER[0]:.2e}, SER = {SER[0]:.2e}, "
      f"SNR estimada = {SNR[0]:.2f} dB (esperado: {EsN0_dB:.2f} dB)")

fig, ax = pconst(symbRx[discard:-discard], R=1.5)
plt.savefig("figuras/base_constelacao.png", dpi=150)

eyediagram(sigMF[1000:1000 + 400*SpS], 400*SpS, SpS, n=3, ptype="fast",
           plotlabel="saída do filtro casado")
plt.savefig("figuras/base_olho.png", dpi=150)

fig, ax = plotPSD(sigTx, Fs=Fs, Fc=0, label="sinal transmitido")
plt.savefig("figuras/base_dep.png", dpi=150)

# %% [markdown]
# ## 4. Curva de BER x Eb/N0 e comparação com a teoria

# %%
EbN0_range = np.arange(0, 17, 2)
BER_sim = np.zeros(EbN0_range.size)

for i, EbN0_dB in enumerate(EbN0_range):
    EsN0_dB = EbN0_dB + 10*np.log10(k)
    sigRx = canal_awgn(sigTx, EsN0_dB, Fs, Rs, real_valued=(constType == "pam"), seed=i)
    symbRx, _ = receptor(sigRx, pulse, SpS)
    BER_sim[i] = fastBERcalc(symbRx[discard:-discard], symbTx[discard:-discard],
                             M, constType)[0][0]
    print(f"Eb/N0 = {EbN0_dB:4.1f} dB  BER = {BER_sim[i]:.2e}")

EbN0_fine = np.linspace(EbN0_range[0], EbN0_range[-1], 200)
BER_teo = np.array([theoryBER(M, e, constType) for e in EbN0_fine])

plt.figure(figsize=(6, 4.2))
plt.semilogy(EbN0_fine, BER_teo, "k-", label="teoria")
ok = BER_sim > 0
plt.semilogy(EbN0_range[ok], BER_sim[ok], "o", mfc="none", label="simulação (Monte Carlo)")
plt.ylim(1e-6, 0.5)
plt.grid(True, which="both", alpha=0.3)
plt.xlabel(r"$E_b/N_0$ (dB)")
plt.ylabel("BER")
plt.title(f"{M}-{constType.upper()}, RRC (roll-off {rollOff}), canal AWGN")
plt.legend()
plt.tight_layout()
plt.savefig("figuras/base_ber.pdf")
plt.show()

# %% [markdown]
# ## 5. Verificações sugeridas (Etapa 0 de todos os projetos)
#
# 1. Troque `M` e `constType` (2-PAM, 4-PAM, QPSK, 16-QAM, 64-QAM) e confirme
#    a concordância com a teoria. Quantos erros, no mínimo, são necessários
#    para que um ponto de BER seja confiável? (ver Lista de Modulação e BER).
# 2. Desloque o instante de amostragem (`sampling_offset`) e observe a ISI no
#    diagrama de olho e a penalidade na BER.
# 3. Substitua o filtro casado por um filtro passa-baixas qualquer e meça a
#    perda de desempenho.
# 4. Compare a DEP simulada com a teoria (sigma_a^2 |G(f)|^2 / Ts).

# G1 — Segmentação de pólipos em colonoscopia com modelos fundacionais (Kvasir-SEG)
Projeto P2 · Deep Learning Aplicado · 2026/2027

**Elementos:** Eliana Monteiro, Sara Costa, José Peixoto, Daniel Moreira

---

## 1. Problema

Na colonoscopia, a forma e o tamanho de um pólipo condicionam a decisão de o remover e a técnica a usar. Desenhar a máscara exata do pólipo numa imagem é o primeiro passo para medir a área, acompanhar a lesão e apoiar a decisão do médico.

- **Utilizador:** gastroenterologista, durante a revisão de imagens de colonoscopia.
- **Decisão apoiada:** caracterizar a forma e o tamanho do pólipo para apoiar a remoção e a técnica; registar a lesão para seguimento.
- **Tarefa:** segmentação binária de pólipos (pólipo vs. fundo).

**Questão central:** Um modelo que nunca foi treinado especificamente com imagens de colonoscopia (SAM/SAM 2), orientado por prompts, consegue aproximar-se, igualar ou superar uma U-Net treinada com 800 imagens do domínio? Como varia o desempenho consoante o tipo de indicação fornecida pelo utilizador? Até que ponto se mantém quando essas indicações são imprecisas? E em que situações falha?

## 2. Dados

| Conjunto | Utilização | Conteúdo | Licença / citação |
|---|---|---|---|
| **Kvasir-SEG** | Treino, validação e teste | 1000 imagens de colonoscopia com máscara binária e caixa envolvente; resolução variável (de 332×487 a 1920×1072) | Uso em investigação e ensino, não comercial. Jha et al. (2020) |
| **CVC-ClinicDB** | Teste externo (mudança de distribuição) | 612 fotogramas extraídos de 31 sequências, com máscara | Público. Bernal et al. (2015) |

- **Divisão:** 80/10/10 (800/100/100), repetida com 3 seeds (`data/splits_seed{1,2,3}.json`, versionados com SHA-256 congelado em `PROTOCOLO.md`).
- **CVC-ClinicDB** reservado à avaliação externa, não sendo utilizado no treino ou na seleção e afinação dos modelos.
- Os dados em si ficam fora do git (ver `.gitignore`); só as divisões e a tabela de resoluções são versionadas.

**Limitação declarada:** o Kvasir-SEG não traz identificação do doente. Imagens do mesmo doente podem cair em treino e em teste, o que tende a inflacionar as métricas. A unidade de agrupamento possível é a imagem. A limitação é mitigada com várias seeds e divisões e com o teste externo no CVC-ClinicDB (que, por sua vez, contém fotogramas correlacionados dentro de cada sequência).

## 3. Métodos

| Modelo | Método |
|---|---|
| Baseline | U-Net com encoder pré-treinado em ImageNet (ResNet-34), Dice+BCE, augmentation, 352×352, 3 seeds |
| Método avançado (*zero-shot*) | SAM (ViT-B) e SAM 2 (Hiera-S) com prompt de ponto ou de caixa, sem treino no domínio |
| Método avançado (afinação leve) | Afinação do descodificador de máscara do SAM 1/2 (encoder congelado, embeddings pré-calculados, Dice+BCE) |
| *Pipeline* automático (exploratório) | U-Net → extração automática da caixa envolvente (margem 0 px) → SAM 2 afinado (mesma seed; máscara vazia se a U-Net não detetar pólipo) |

Os prompts "oráculo" (derivados da máscara real) funcionam como limite superior e são sempre identificados como tal. Os cenários realistas correspondem aos prompts com *jitter* (5%, 10% e 20%), aos pontos aleatórios no interior do pólipo e ao *pipeline* automático (acrescentado após o protocolo como análise exploratória).

## 4. Avaliação

- **Métrica principal:** Dice médio por imagem (mDice), com IC 95% por *bootstrap* de imagens (2000 reamostragens), calculado na resolução original da máscara.
- **Métricas secundárias:** mIoU; erro relativo da área; taxa de falhas graves (Dice < 0,5); HD95 (px); mDice por subgrupo (pólipos pequenos < 2% da área aparente, brilho especular, limites pouco definidos); estabilidade entre prompts com *jitter*; tempo médio de inferência (GPU T4).
- **Comparação justa:** mesmas imagens de teste, mesma divisão, mesma métrica, calculada pelo mesmo código (`src/avaliar.py`), 3 seeds.
- **Teste externo:** todas as condições avaliadas no CVC-ClinicDB sem re-treino.
- **Fiabilidade e XAI:** *Temperature Scaling* (ECE), curvas Risco-Cobertura (entropia na U-Net e estabilidade a prompts no SAM 1/2 FT) e Seg-Grad-CAM com curvas de deleção na U-Net.

O protocolo experimental completo (hipóteses H1–H5, critérios de seleção de modelo e resultados registados) está em [`PROTOCOLO.md`](PROTOCOLO.md).

## 5. Estrutura do Repositório

```text
DL_P2_TP2-G1/
  README.md        # problema, dados, como executar (Colab e local), resultados e tabela CRediT
  AI_LOG.md        # registo do uso de IA (todos os membros)
  PROTOCOLO.md     # protocolo experimental, fechado em 12/11/2026 antes de tocar no teste
  configs/         # YAML de configuração da afinação leve (sam_ft.yaml)
  data/            # dados fora do git; splits_seed{1,2,3}.json e resolucoes.csv versionados
  src/             # dados.py, sam_prompts.py, sam_finetune.py, sam_ft_multi.py, avaliar.py
  notebooks/       # 1_unet_sam_analise.py, 2_jitter.py, 3_cvc.py, 4_executar_app.ipynb
  runs/            # logs, checkpoints e máscaras previstas; fora do git (exceto tabela_global_3seeds.csv)
  app/             # app.py (interface Gradio) e inferencia.py (download automático da release v1.0-modelos)
  paper/           # resultados.csv (com coluna autor), todos_resultados_consolidados.csv, CLAIM.md,
                   # referencias.bib, figuras/, tabelas/ e manuscrito/
  requirements.txt
```

## 6. Como executar

> **Compatibilidade de sistema operativo (Windows vs. Linux/Colab):** com as versões fixadas em `requirements.txt`, o carregamento dos ficheiros `.keras` da U-Net via `tf-keras` pode falhar em **Windows** devido ao tratamento interno de caminhos do `tf_keras`. Recomenda-se executar a aplicação em **Google Colab** ou num ambiente **Linux** (ou **WSL2** em Windows).

### Opção A — Aplicação interativa no Google Colab (recomendada, sem Google Drive)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danysm2005/DL_P2_TP2-G1/blob/main/notebooks/4_executar_app.ipynb)

1. Clique no botão **Open in Colab** acima (ou abra um Colab novo com **GPU T4** ativa).
2. Execute a célula abaixo e aguarde 2–3 minutos: os pesos dos 5 modelos e o conjunto de teste **CVC-ClinicDB** são descarregados automaticamente a partir do [GitHub Release `v1.0-modelos`](https://github.com/danysm2005/DL_P2_TP2-G1/releases/tag/v1.0-modelos).
3. No final, abra o link público `https://....gradio.live` gerado na consola.

```python
import os

os.chdir("/content")
!rm -rf /content/DL_P2_TP2-G1
!git clone https://github.com/danysm2005/DL_P2_TP2-G1.git /content/DL_P2_TP2-G1
!pip install -q gradio segment-anything tf-keras image-classifiers hydra-core iopath
!SAM2_BUILD_CUDA=0 pip install -q --no-deps git+https://github.com/facebookresearch/sam2.git

os.environ["P2_BASE"] = "/content/assets_release"
os.environ["P2_GITHUB_REPO"] = "danysm2005/DL_P2_TP2-G1"
os.environ["P2_GITHUB_TAG"] = "v1.0-modelos"

os.chdir("/content/DL_P2_TP2-G1")
!python -u -m app.app --share
```

### Opção B — Execução local num computador (Linux / macOS / WSL2, sem Colab nem Drive)

Requer **Python 3.10+**, **Git** e ligação à Internet na primeira execução (os pesos são descarregados automaticamente da release `v1.0-modelos` para `./assets_release/`).

```bash
git clone https://github.com/danysm2005/DL_P2_TP2-G1.git
cd DL_P2_TP2-G1
git checkout v2-final

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install --no-deps git+https://github.com/facebookresearch/sam2.git

# Lança a aplicação apenas localmente (http://127.0.0.1:7860)
python -m app.app
```

Opções úteis:
- **Abrir link público Gradio:** `python -m app.app --share`
- **Mudar a porta:** `python -m app.app --port 7861`
- **Usar pesos já descarregados noutra pasta:** `P2_BASE=/caminho/para/pesos python -m app.app`
- **Indicar uma pasta local de imagens de teste:** `P2_TEST_DIR=/caminho/para/test python -m app.app`

### Reprodução do treino e avaliação (experiências)

O código de treino foi corrido no Google Colab (GPU T4), com os dados e os resultados numa pasta `P2_unet` da Google Drive. Os ficheiros `.py` em `notebooks/` são exportações do Colab e contêm comandos `!pip` e `drive.mount`: devem ser copiados célula a célula para um Colab, não corridos diretamente com `python`.

```text
1. Colab novo com GPU. Instalar: pip install -r requirements.txt
2. Drive: pasta MyDrive/P2_unet com o código de src/, os splits e os dados:
  - Kvasir-SEG: MyDrive/archive.zip
  - CVC-ClinicDB: P2_unet/data/cvc-clinicdb/{images,masks}
3. Ordem de execução:
   notebooks/1_unet_sam_analise.py   splits, U-Net, SAM zero-shot e afinado, análises e tabelas
   notebooks/2_jitter.py             robustez ao jitter (zero-shot e afinado)
   notebooks/3_cvc.py                teste externo no CVC-ClinicDB
4. Seeds 2 e 3: na U-Net muda-se SEED (célula de treino); no SAM afinado
   usam-se --split e --seed em src/sam_ft_multi.py.
5. Os resultados ficam em P2_unet/resultados_finais_relatorio (cópia em paper/tabelas/resultados_finais_relatorio/).
```

**Notas**
- Seed de treino = seed de divisão: a seed `s` usa `data/splits_seed{s}.json`. Em `runs_UNet/split1_seed{s}`, o «split1» é só parte do nome da pasta.
- Os pesos (`*.keras`, `*.pt`, `*.pth`), as probabilidades (`*.npz`) e o conjunto de teste `CVC-ClinicDB` não estão no git; ficam disponíveis no [GitHub Release `v1.0-modelos`](https://github.com/danysm2005/DL_P2_TP2-G1/releases/tag/v1.0-modelos).
- Aplicação: `app/app.py` usa `app/inferencia.py`, que descarrega automaticamente os pesos e o conjunto de teste do GitHub Release `v1.0-modelos` (ou lê localmente se a variável de ambiente `P2_BASE` apontar para uma pasta com os ficheiros).

> **Aviso:** Protótipo académico — apoio à decisão; não usar para decisões clínicas reais. A conversão da área para mm² exige calibração do endoscópio, não disponível nos conjuntos utilizados.

## 6.1. Resultados principais (Kvasir-SEG, teste, 3 seeds; CVC-ClinicDB, 612 imagens)

| Modelo | Kvasir-SEG mDice | Kvasir-SEG HD95 (px) | CVC-ClinicDB mDice | CVC-ClinicDB HD95 (px) |
|---|---:|---:|---:|---:|
| SAM 2 afinado (caixa)† | **0.9372 ± 0.0038** | **30.01** | **0.9244 ± 0.0039** | **12.21** |
| SAM 1 afinado (caixa)† | 0.9231 ± 0.0021 | 38.04 | 0.9103 ± 0.0057 | 14.91 |
| SAM 2 afinado (ponto)† | 0.9175 ± 0.0159 | 48.47 | 0.8719 ± 0.0038 | 27.19 |
| *Pipeline* automático (U-Net → Caixa → SAM 2 FT)* | 0.9007 ± 0.0050 | 44.60 | 0.8282 ± 0.0087 | 40.64 |
| **U-Net (Baseline)** | 0.8995 ± 0.0145 | 49.75 | 0.8361 ± 0.0101 | 43.37 |
| SAM 1 afinado (ponto)† | 0.8918 ± 0.0123 | 55.72 | 0.7973 ± 0.0115 | 41.32 |
| SAM 2 zero-shot (caixa)† | 0.8795 ± 0.0180 | 47.66 | 0.9211 ± 0.0000 | 13.17 |
| SAM 1 zero-shot (caixa)† | 0.8624 ± 0.0124 | 59.47 | 0.8968 ± 0.0000 | 18.77 |
| SAM 2 zero-shot (ponto)† | 0.7466 ± 0.0411 | 92.63 | 0.7361 ± 0.0000 | 47.65 |
| SAM 1 zero-shot (ponto)† | 0.5288 ± 0.0409 | 163.87 | 0.4467 ± 0.0000 | 114.63 |

*† Prompts derivados da máscara real (oráculo): constituem um limite superior. \* Condição exploratória acrescentada após o protocolo.*

**Nota sobre cenários realistas:** no Kvasir-SEG com **10% de *jitter*** na caixa, apenas o SAM 2 afinado mantém vantagem significativa sobre a U-Net (`0.9285`; Δ = `+0.0290 [+0.0135; +0.0446]`), enquanto o SAM 1 afinado (`0.9109`; Δ = `+0.0113 [−0.0056; +0.0283]`) não difere significativamente. Com **20% de *jitter*** (`0.8839` e `0.8680`) ou **pontos aleatórios** (`0.8332` e `0.7855`), ambos descem abaixo da U-Net (`0.8995`). O *pipeline* automático iguala a U-Net no Kvasir-SEG e reduz o HD95 nos dois conjuntos, mas herda os falsos negativos e erros de localização da U-Net no CVC-ClinicDB (`2.23%` de caixas vazias). Todos os resultados detalhados encontram-se em `paper/resultados.csv`, `paper/tabelas/resultados_finais_relatorio/` e na secção 12 do [`PROTOCOLO.md`](PROTOCOLO.md).

## 7. Papéis no grupo

| Papel | Responsável por | Elemento |
|---|---|---|
| A1 Dados | Divisões, CVC-ClinicDB, `PROTOCOLO.md`, consolidação de texto | Eliana Monteiro |
| A2 Modelos | Treino U-Net (seeds 1 e 3), execução/afinação SAM 1 e SAM 2 (zero-shot, FT e jitter), threshold na validação | Daniel Moreira |
| A3 Porta-voz | Seminário I, apoio ao código base do SAM, consolidação documental e revisão do protocolo | Sara Costa |
| A4 Aplicação | Interface Gradio, inferência, HD95 em tempo real, treino U-Net (seed 2) | José Peixoto |
| A5 Qualidade e IA | `avaliar.py`, bootstrap, subgrupos, piores casos, calibração, Grad-CAM, estabilidade a prompts e *pipeline* automático | Daniel Moreira |

## 8. Estado das vias

| Via | Estado |
|---|---|
| Repositório e estrutura | ✅ concluído |
| Proposta (P2-D1) | ✅ concluído |
| Divisões com 3 seeds (SHA-256) | ✅ concluído |
| U-Net baseline (3 seeds) | ✅ concluído |
| SAM / SAM 2 zero-shot | ✅ concluído |
| SAM / SAM 2 afinado (3 seeds × 2 prompts) | ✅ concluído |
| `avaliar.py`, bootstrap, subgrupos, piores casos, calibração | ✅ concluído |
| Robustez ao jitter (Kvasir-SEG e CVC-ClinicDB) | ✅ concluído |
| Seg-Grad-CAM e curva de deleção na U-Net (Kvasir-SEG e CVC-ClinicDB) | ✅ concluído |
| *Pipeline* automático (U-Net → Caixa → SAM 2 FT) | ✅ avaliado (exploratório; integração na app fica para trabalho futuro) |
| Aplicação Gradio (5 modelos, upload externo, métricas) | ✅ concluído |
| Teste externo (CVC-ClinicDB) | ✅ concluído |

## 9. Tabela CRediT

| Contributo CRediT | Eliana Monteiro (A1) | Sara Costa (A3) | José Peixoto (A4) | Daniel Moreira (A2/A5) |
|---|:---:|:---:|:---:|:---:|
| Conceptualization | ✓ | ✓ | ✓ | ✓ |
| Methodology | ✓ | ✓ | ✓ | ✓ |
| Software |  | ✓ | ✓ | ✓ |
| Validation | ✓ | ✓ | ✓ | ✓ |
| Formal Analysis |  |  |  | ✓ |
| Investigation | ✓ | ✓ | ✓ | ✓ |
| Resources | ✓ | ✓ | ✓ | ✓ |
| Data Curation | ✓ | ✓ | ✓ | ✓ |
| Writing – Original Draft | ✓ | ✓ | ✓ | ✓ |
| Writing – Review & Editing | ✓ | ✓ | ✓ | ✓ |
| Visualization | ✓ | ✓ | ✓ | ✓ |
| Supervision |  |  |  |  |
| Project Administration | ✓ | ✓ |  |  |
| Funding Acquisition |  |  |  |  |
| **Treino de modelos** | — | — | U-Net (seed 2) | U-Net (seeds 1, 3), SAM 1/2 (ZS e FT) |

## 10. Referências

- Jha, D. et al. (2020). *Kvasir-SEG: A Segmented Polyp Dataset.* (dados principais)
- Bernal, J. et al. (2015). *CVC-ClinicDB.* (teste externo)
- Ronneberger, O. et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
- Kirillov, A. et al. (2023). *Segment Anything.*
- Ravi, N. et al. (2024). *SAM 2: Segment Anything in Images and Videos.*
- Ma, J. et al. (2024). *Segment Anything in Medical Images* (MedSAM).
- Fan, D.-P. et al. (2020). *PraNet: Parallel Reverse Attention Network for Polyp Segmentation.*
- Maier-Hein, L. et al. (2024). *Metrics Reloaded.*
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks.*
- Vinogradova, K. et al. (2020). *Towards Interpretable Semantic Segmentation via Gradient-Weighted Class Activation Mapping (Seg-Grad-CAM).*

A lista BibTeX completa está em `paper/referencias.bib`.

## 11. Licenças e uso de IA

- Os conjuntos Kvasir-SEG e CVC-ClinicDB são para uso em investigação e ensino, não comercial. Jha et al. (2020) e Bernal et al. (2015) são citados sempre que os dados são mencionados.
- O SAM e o SAM 2 (código e pesos) estão sob licença Apache 2.0 (Meta); confirmar nos repositórios oficiais antes de qualquer utilização fora do contexto académico.
- O uso de assistentes de IA está registado em [`AI_LOG.md`](AI_LOG.md).

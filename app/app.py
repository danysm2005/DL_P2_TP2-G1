# gradio: U-Net, SAM e SAM 2 (com/sem afinação) + Pipeline Automático (U-Net -> Caixa -> SAM 2 FT)
import argparse
import inspect
import os
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

# app/app.py -> a raiz do projeto é o pai da pasta app/
try:
    RAIZ = Path(__file__).resolve().parents[1]
except NameError:
    RAIZ = Path.cwd()
sys.path.insert(0, str(RAIZ))

try:
    from app.inferencia import (MODELOS, carregar_imagem_teste, detalhe_modelo,
                                listar_imagens_teste, metricas_modelo, modelos_simulados,
                                pre_carregar, predict, ultimo_pipeline_auto)
except ImportError:
    from src.inferencia import (MODELOS, carregar_imagem_teste, detalhe_modelo,
                                listar_imagens_teste, metricas_modelo, modelos_simulados,
                                pre_carregar, predict, ultimo_pipeline_auto)

# --------------------------------------------------------------------------- #
# Estilo (compacto na vertical + largura total)
# --------------------------------------------------------------------------- #
TEMA = gr.themes.Soft(
    primary_hue="teal", secondary_hue="cyan", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
)

CSS = """
.gradio-container, .gradio-container .contain {
  max-width: 100% !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 6px 12px !important;
}
.gradio-container .gap { gap: 8px !important; }
.gradio-container .html-container,
.gradio-container .prose { overflow: visible !important; padding: 0 !important; }
footer { display: none !important; }

/* Cabeçalho compacto com aviso integrado */
.topo {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  background: linear-gradient(135deg, #0f766e 0%, #0891b2 100%);
  color: #fff; padding: 10px 18px; border-radius: 12px;
}
.topo h1 { margin: 0; font-size: 1.3rem; font-weight: 700; color: #fff; line-height: 1.2; }
.topo .sub-topo { margin: 2px 0 0; opacity: .9; font-size: .8rem; color: #fff; }
.topo-aviso {
  background: rgba(245, 158, 11, .22); border: 1px solid rgba(251, 191, 36, .65);
  color: #fef3c7; padding: 5px 11px; border-radius: 999px; font-size: .78rem; font-weight: 600;
  white-space: nowrap;
}

.dica { font-size: .8rem; color: var(--body-text-color-subdued); padding: 0 4px; margin: -2px 0; }
.aviso { border-left: 4px solid #f59e0b; background: rgba(245,158,11,.12);
  padding: 6px 10px; border-radius: 8px; font-size: .8rem; margin: 4px 0; }
.info-auto { border-left: 4px solid #0891b2; background: rgba(8,145,178,.10);
  padding: 6px 10px; border-radius: 8px; font-size: .78rem; margin: 4px 0; }

.grelha4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
.grelha3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
@media (max-width: 1100px) {
  .grelha4 { grid-template-columns: repeat(2, 1fr); }
}

.seccao { font-size: .7rem; text-transform: uppercase; letter-spacing: .08em; opacity: .65; margin: 8px 0 4px; }

.cartao { position: relative; background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 8px 10px;
  cursor: help; transition: border-color .15s ease; }
.cartao:hover { border-color: #0d9488; z-index: 40; }
.cartao .rotulo { font-size: .68rem; text-transform: uppercase; letter-spacing: .05em;
  opacity: .72; display: flex; justify-content: space-between; align-items: center; gap: 4px; }
.cartao .info-ic { font-size: .76rem; opacity: .55; font-weight: 700; }
.cartao:hover .info-ic { opacity: 1; color: #0d9488; }
.cartao .valor  { font-size: 1.15rem; font-weight: 700; margin-top: 2px; line-height: 1.2; }
.cartao .sub    { font-size: .7rem; opacity: .65; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Tooltip ao passar o rato */
.tip-box {
  visibility: hidden; opacity: 0; pointer-events: none;
  position: absolute; bottom: calc(100% + 8px); left: 0;
  width: 260px; max-width: 320px;
  background: #0f172a; color: #f8fafc; font-size: .77rem; line-height: 1.4;
  font-weight: 400; text-transform: none; letter-spacing: normal;
  padding: 9px 11px; border-radius: 9px;
  box-shadow: 0 10px 25px rgba(15, 23, 42, .3);
  transition: opacity .15s ease, transform .15s ease;
  transform: translateY(4px); z-index: 999;
}
.grelha4 .cartao:nth-child(n+3) .tip-box,
.grelha3 .cartao:last-child .tip-box { left: auto; right: 0; }
.cartao:hover .tip-box,
.badge-wrap:hover .tip-box { visibility: visible; opacity: 1; transform: translateY(0); }

.badge-wrap { position: relative; display: inline-block; cursor: help; }
.badge-wrap .tip-box { left: 0; right: auto; width: 310px; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.ok    { background: rgba(16,185,129,.18); color: #059669; }
.warn  { background: rgba(245,158,11,.20); color: #b45309; }

.legenda { display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
  font-size: .75rem; padding: 5px 10px; border-radius: 8px;
  background: var(--block-background-fill); border: 1px solid var(--border-color-primary); margin-top: 4px; }
.leg-item { display: inline-flex; align-items: center; gap: 5px; }
.cor-box { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }

.vazio { color: var(--body-text-color-subdued); text-align: center; padding: 36px 12px; font-size: .88rem; }
.rodape { font-size: .72rem; opacity: .6; text-align: center; margin-top: 4px; }

details.ref-box { margin-top: 8px; border: 1px solid var(--border-color-primary);
  border-radius: 10px; padding: 7px 10px; background: var(--block-background-fill); }
details.ref-box summary { cursor: pointer; font-size: .78rem; font-weight: 600; opacity: .85; }
details.ref-box[open] summary { margin-bottom: 8px; }
"""

HERO = """
<div class="topo">
  <div>
    <h1>🩺 Segmentação de Pólipos (Colonoscopia)</h1>
    <div class="sub-topo">Escolha uma imagem do conjunto de teste ou carregue uma nova imagem · Suporta prompts manuais e pipeline automático (U-Net → Caixa → SAM 2 FT)</div>
  </div>
  <div class="topo-aviso">⚠️ Protótipo académico — apoio à decisão; não usar para decisões clínicas reais</div>
</div>
"""

LEGENDA_COMP = """
<div class="legenda">
  <b>Sobreposição:</b>
  <span class="leg-item"><span class="cor-box" style="background:#22c55e"></span>Acerto</span>
  <span class="leg-item"><span class="cor-box" style="background:#facc15"></span>Não apanhado (só Real)</span>
  <span class="leg-item"><span class="cor-box" style="background:#ef4444"></span>Excesso (só Prevista)</span>
  <span class="leg-item"><span class="cor-box" style="background:#ffffff;border:1px solid #94a3b8"></span>Contorno real</span>
  <span class="leg-item"><span class="cor-box" style="background:#38bdf8"></span>Caixa auto (U-Net)</span>
</div>
"""

RODAPE = ('<div class="rodape">Dados: Kvasir-SEG, Jha et al. (2020), uso em investigação e ensino, '
          'não comercial · Teste externo: CVC-ClinicDB, Bernal et al. (2015)</div>')

ESTADO_INICIAL = '<div class="vazio">Os resultados aparecem aqui depois de segmentar.<br>Passe o rato sobre qualquer métrica para ler a explicação clínica.</div>'


# --------------------------------------------------------------------------- #
# Explicações (tooltips para clínicos)
# --------------------------------------------------------------------------- #
TIPS = {
    "area": (
        "Percentagem da imagem ocupada pelo pólipo detetado. Serve como noção relativa "
        "de tamanho (a medição em mm² exigiria calibração do endoscópio)."
    ),
    "estab": (
        "Nos modelos Zero-Shot (SAM / SAM 2), mede a concordância (Dice médio) entre as "
        "3 máscaras candidatas geradas para o mesmo prompt. Abaixo de 0.80 surge o alerta "
        "'Máscara instável' — tente clicar mais ao centro ou usar Caixa (2 cliques). "
        "Nos modelos afinados e na U-Net existe apenas 1 máscara."
    ),
    "tempo": (
        "Tempo de inferência para esta imagem. No pipeline automático mostra também o tempo "
        "de cada etapa (U-Net + SAM 2 FT). No SAM e SAM 2, a 1.ª segmentação numa nova "
        "imagem inclui o tempo do codificador; cliques seguintes são quase instantâneos."
    ),
    "modelo": (
        "Arquitetura utilizada e detalhe do checkpoint carregado (Zero-Shot, afinado "
        "para caixa/ponto, U-Net ou pipeline automático U-Net → Caixa → SAM 2 FT)."
    ),
    "dice": (
        "Grau de sobreposição entre a máscara prevista e a máscara real (0 a 1). "
        "1.00 é sobreposição perfeita; valores acima de 0.85 indicam boa concordância."
    ),
    "iou": (
        "Interseção sobre União entre a área prevista e a real (0 a 1). Semelhante ao "
        "Dice, mas penaliza mais desvios nas bordas do pólipo."
    ),
    "hd95": (
        "Distância de Hausdorff (percentil 95), em píxeis. Mede o maior desvio típico "
        "nas margens do pólipo, ignorando os 5% de pontos extremos. Quanto menor, mais fiel está o contorno."
    ),
    "erro_area": (
        "Diferença percentual entre a área prevista e a área real. Indica também se o "
        "modelo sobre-estimou (maior que o real) ou sub-estimou (menor que o real) o pólipo."
    ),
    "mdice": (
        "mDice (Mean Dice): média do Dice obtida por este modelo em todo o conjunto de teste. "
        "Serve como referência global de qualidade do modelo."
    ),
    "miou": (
        "mIoU (Mean IoU): média do IoU obtida por este modelo em todo o conjunto de teste "
        "(referência global, mais exigente nos contornos)."
    ),
    "m_erro_area": (
        "Erro relativo médio da área (%) obtido por este modelo em todo o conjunto de teste."
    ),
}


# --------------------------------------------------------------------------- #
# Lógica e Métricas
# --------------------------------------------------------------------------- #
MODELO_PIPELINE_AUTO = "SAM 2 afinado"
MODOS_MANUAIS = ["Ponto (1 clique)", "Caixa (2 cliques)"]
MODO_AUTO = "Automático (U-Net → Caixa → SAM 2 FT)"
MODOS_SAM2_FT = MODOS_MANUAIS + [MODO_AUTO]
LIMIAR_ESTABILIDADE = 0.80


def precisa_prompt(modelo):
    return modelo != "U-Net"


def suporta_pipeline_auto(modelo):
    return modelo == MODELO_PIPELINE_AUTO


def modos_para_modelo(modelo):
    return MODOS_SAM2_FT if suporta_pipeline_auto(modelo) else MODOS_MANUAIS


def e_modo_auto(modelo, modo):
    return (not precisa_prompt(modelo)) or (
        suporta_pipeline_auto(modelo) and isinstance(modo, str) and modo.startswith("Automático")
    )


def dica(modelo, modo=None):
    if not precisa_prompt(modelo):
        return '<div class="dica">🤖 A U-Net é automática (não usa prompts): escolha uma imagem de teste ou clique em <b>«📤 Carregar imagem»</b> e depois em <b>«Segmentar»</b>.</div>'
    if e_modo_auto(modelo, modo):
        return (
            '<div class="dica">🤖 <b>Pipeline automático (U-Net → Caixa → SAM 2 FT)</b>: '
            'a U-Net deteta o pólipo e gera automaticamente a caixa envolvente para o SAM 2 afinado. '
            'Clique em <b>«Segmentar»</b> (não precisa de clicar na imagem).</div>'
        )
    if isinstance(modo, str) and modo.startswith("Ponto"):
        return '<div class="dica">👆 Clique num ponto interior do pólipo na imagem à esquerda, ou use <b>«📤 Carregar imagem»</b> para abrir uma imagem externa.</div>'
    return '<div class="dica">👆 Clique nos dois cantos opostos de uma caixa à volta do pólipo na imagem à esquerda, ou use <b>«📤 Carregar imagem»</b> para abrir uma imagem externa.</div>'


def dice(a, b, eps=1e-7):
    return float((2 * (a & b).sum() + eps) / (a.sum() + b.sum() + eps))


def iou(a, b, eps=1e-7):
    return float(((a & b).sum() + eps) / ((a | b).sum() + eps))


def erro_rel_area(gt, pred):
    a_gt, a_pred = float(gt.sum()), float(pred.sum())
    if a_gt == 0:
        return None
    return 100.0 * abs(a_pred - a_gt) / a_gt


def _contorno(m):
    p = np.pad(m, 1)
    erosao = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~erosao


def hausdorff(a, b):
    """Devolve (HD95, HD_max) em píxeis entre os contornos de duas máscaras binárias."""
    if not a.any() or not b.any():
        return None, None
    ca, cb = _contorno(a), _contorno(b)
    if not ca.any() or not cb.any():
        return None, None
    dist_a_para_b = distance_transform_edt(~cb)[ca]
    dist_b_para_a = distance_transform_edt(~ca)[cb]
    todas = np.concatenate([dist_a_para_b, dist_b_para_a])
    return float(np.percentile(todas, 95)), float(todas.max())


def preparar_gt(gt, forma):
    """Devolve (máscara booleana ou None, aviso)."""
    if gt is None:
        return None, ""
    g = np.asarray(gt)
    if g.ndim == 3:
        g = g[..., 0]
    aviso = ""
    if g.shape != tuple(forma):
        if abs((g.shape[1] / g.shape[0]) / (forma[1] / forma[0]) - 1) > 0.02:
            aviso = "A máscara tem proporções diferentes da imagem: confirme que é a máscara desta imagem."
        g = np.array(Image.fromarray(g.astype(np.uint8)).resize((forma[1], forma[0]), Image.NEAREST))
    gb = g > (0 if g.max() <= 1 else 127)
    if not gb.any():
        return None, "A máscara real está vazia: não é possível calcular Dice, IoU e HD."
    return gb, aviso


def sobrepor(imagem, mascara, cor=(239, 68, 68), alpha=0.5):
    out = imagem.astype(np.float32).copy()
    m = mascara > 0
    out[m] = (1 - alpha) * out[m] + alpha * np.array(cor, dtype=np.float32)
    out[_contorno(m)] = (255, 255, 255)
    return out.clip(0, 255).astype(np.uint8)


def desenhar_caixa(imagem, caixa, cor=(56, 189, 248), espessura=2):
    """Desenha o retângulo da caixa automática gerada pela U-Net na imagem."""
    if caixa is None:
        return imagem
    out = imagem.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in caixa]
    x0, x1 = max(0, min(x0, w - 1)), max(0, min(x1, w - 1))
    y0, y1 = max(0, min(y0, h - 1)), max(0, min(y1, h - 1))
    t = max(1, int(espessura))
    out[y0:min(h, y0 + t), x0:x1 + 1] = cor
    out[max(0, y1 - t + 1):y1 + 1, x0:x1 + 1] = cor
    out[y0:y1 + 1, x0:min(w, x0 + t)] = cor
    out[y0:y1 + 1, max(0, x1 - t + 1):x1 + 1] = cor
    return out


def sobrepor_comparacao(imagem, pred, gt):
    """Sobrepõe Prevista vs Real: Verde=Acerto (TP), Amarelo=Não apanhado (FN), Vermelho=Excesso (FP)."""
    if gt is None:
        return None
    out = imagem.astype(np.float32).copy()
    p = pred > 0
    g = gt > 0
    tp = p & g
    fn = g & ~p
    fp = p & ~g

    out[tp] = 0.50 * out[tp] + 0.50 * np.array((34, 197, 94), dtype=np.float32)     # Verde: acerto
    out[fn] = 0.35 * out[fn] + 0.65 * np.array((250, 204, 21), dtype=np.float32)    # Amarelo: não apanhou
    out[fp] = 0.45 * out[fp] + 0.55 * np.array((239, 68, 68), dtype=np.float32)     # Vermelho: excesso
    out[_contorno(g)] = (255, 255, 255)                                             # Contorno real a branco
    return out.clip(0, 255).astype(np.uint8)


def marcar(img, ponto):
    out = img.copy()
    x, y = map(int, ponto)
    out[max(y - 5, 0):y + 6, max(x - 5, 0):x + 6] = (239, 68, 68)
    return out


def cartao(rotulo, valor, sub="", tip=""):
    tip_html = f'<div class="tip-box">{tip}</div>' if tip else ""
    ic_html = '<span class="info-ic">ⓘ</span>' if tip else ""
    return (f'<div class="cartao">'
            f'<div class="rotulo"><span>{rotulo}</span>{ic_html}</div>'
            f'<div class="valor">{valor}</div>'
            f'<div class="sub" title="{sub}">{sub}</div>'
            f'{tip_html}</div>')


def badge_estado(classe, texto, tip):
    return (f'<div class="badge-wrap">'
            f'<span class="badge {classe}">{texto} ⓘ</span>'
            f'<div class="tip-box">{tip}</div></div>')


def msg(texto):
    return f'<div class="vazio">{texto}</div>'


def fmt(v, casas=3):
    return "—" if v is None else f"{v:.{casas}f}"


def resultado(img, prompt, modelo, gt=None):
    t0 = time.perf_counter()
    masks, scores = predict(img, prompt, modelo)
    mask = masks[int(np.argmax(scores))]
    tempo = time.perf_counter() - t0

    info_auto = ultimo_pipeline_auto()
    auto_cascata = bool(info_auto.get("ativo"))
    caixa_auto = info_auto.get("caixa") if auto_cascata else None

    px = int(mask.sum())
    pct = 100 * px / mask.size

    e_unet = modelo == "U-Net"
    sem_candidatas = e_unet or modelo.endswith("afinado") or (auto_cascata and caixa_auto is None)
    estab = float(np.mean([dice(masks[i], masks[j]) for i, j in [(0, 1), (0, 2), (1, 2)]]))
    estab_txt = "—" if sem_candidatas else f"{estab:.2f}"
    estab_sub = "sem caixa U-Net" if (auto_cascata and caixa_auto is None) else ("1 máscara" if sem_candidatas else "3 candidatas")

    simulado = (modelo in modelos_simulados()) or (auto_cascata and bool(info_auto.get("unet_simulada")))
    nome_base = "U-Net → SAM 2 FT" if auto_cascata else modelo
    nome = nome_base + (" · SIMULADO" if simulado else "")
    detalhe = detalhe_modelo(modelo)
    sub_modelo = "sem checkpoint" if simulado else (f"Auto · {detalhe}" if auto_cascata and detalhe else detalhe)

    if simulado:
        estado = badge_estado(
            "warn", "⚠️ Resultado simulado (sem modelo real)",
            "O ficheiro de pesos ou biblioteca de pelo menos um modelo não foi carregado; a máscara desenhada é apenas ilustrativa."
        )
    elif auto_cascata and caixa_auto is None:
        estado = badge_estado(
            "warn", "🔴 U-Net não detetou pólipo",
            "Na etapa 1 do pipeline automático (U-Net → Caixa → SAM 2 FT), a U-Net não encontrou nenhuma região de pólipo acima do limiar, "
            "pelo que não foi gerada caixa para o SAM 2 afinado. Tente usar Caixa (2 cliques) ou Ponto (1 clique) manualmente."
        )
    elif px == 0:
        estado = badge_estado(
            "warn", "🔴 Máscara vazia",
            "O modelo não detetou nenhum pólipo nesta imagem/região. Tente outro ponto ou desenhe uma caixa à volta da lesão."
        )
    elif not sem_candidatas and estab < LIMIAR_ESTABILIDADE:
        estado = badge_estado(
            "warn", "🟠 Máscara instável",
            "As 3 máscaras candidatas geradas pelo modelo Zero-Shot discordaram entre si (estabilidade < 0.80). "
            "Tente clicar mais ao centro do pólipo ou use Caixa (2 cliques) para reduzir a ambiguidade."
        )
    else:
        estado = badge_estado(
            "ok", "🟢 Segmentação concluída",
            "Segmentação gerada normalmente. Compare visualmente a máscara prevista com a máscara real e a sobreposição à esquerda."
        )

    info_auto_html = ""
    if auto_cascata:
        if caixa_auto is not None:
            x0, y0, x1, y1 = caixa_auto
            info_auto_html = (
                f'<div class="info-auto">🤖 <b>Pipeline automático (U-Net → Caixa → SAM 2 FT):</b> '
                f'caixa <code>({x0}, {y0})–({x1}, {y1})</code> ({x1 - x0}×{y1 - y0} px) gerada pela U-Net '
                f'e desenhada a <b>azul-ciano</b> na imagem prevista.</div>'
            )
        else:
            info_auto_html = (
                '<div class="info-auto">🤖 <b>Pipeline automático (U-Net → Caixa → SAM 2 FT):</b> '
                'a U-Net não detetou pólipo nesta imagem, não tendo sido enviada caixa ao SAM 2 afinado.</div>'
            )

    # Métricas DESTA imagem (quando existe máscara real)
    g, aviso_gt = preparar_gt(gt, mask.shape)
    aviso_html = f'<div class="aviso">⚠️ {aviso_gt}</div>' if aviso_gt else ""
    d_img = None if g is None else dice(g, mask)
    i_img = None if g is None else iou(g, mask)
    hd95_img, hdmax_img = (None, None) if g is None else hausdorff(g, mask)
    err_img = None if g is None else erro_rel_area(g, mask)

    sub_img = "vs máscara real" if g is not None else "sem máscara real"
    hd95_txt = "—" if hd95_img is None else f"{hd95_img:.1f} px"
    hd95_sub = f"HD máx: {hdmax_img:.1f} px" if hdmax_img is not None else sub_img
    err_txt = "—" if err_img is None else f"{err_img:.1f}%"
    err_sub = ("sobre-estimação" if mask.sum() > g.sum() else "sub-estimação") if g is not None else sub_img

    # Referência global do modelo no conjunto de teste (recolhida por omissão)
    md, mi, ma = metricas_modelo(modelo, prompt)
    if auto_cascata:
        sub_mod = "ref. caixa oráculo" if md is not None else "não encontrado"
        resumo_ref = "📊 Referência global (SAM 2 afinado com caixa oráculo — pipeline automático não avaliado na tabela)"
    else:
        sub_mod = "média no teste" if md is not None else "não encontrado"
        resumo_ref = "📊 Desempenho global deste modelo no conjunto de teste (mDice, mIoU, Erro Área)"
    ma_txt = "—" if ma is None else f"{ma:.1f}%"

    tempo_txt = f"{tempo:.2f} s"
    if auto_cascata:
        t_u = info_auto.get("tempo_unet", 0.0)
        t_s = info_auto.get("tempo_sam", 0.0)
        tempo_sub = f"U-Net {t_u:.2f}s + SAM 2 FT {t_s:.2f}s"
    else:
        tempo_sub = "por imagem" if e_unet else "incl. encoder 1.ª vez"

    html = f"""
    <div style="margin-bottom:4px">{estado}</div>{info_auto_html}{aviso_html}
    <div class="seccao">Segmentação</div>
    <div class="grelha4">
      {cartao("Área estimada", f"{pct:.1f}%", f"{px:,} px".replace(",", " "), TIPS["area"])}
      {cartao("Estabilidade", estab_txt, estab_sub, TIPS["estab"])}
      {cartao("Tempo", tempo_txt, tempo_sub, TIPS["tempo"])}
      {cartao("Modelo", nome, sub_modelo, TIPS["modelo"])}
    </div>
    <div class="seccao">Qualidade (esta imagem)</div>
    <div class="grelha4">
      {cartao("Dice", fmt(d_img), sub_img, TIPS["dice"])}
      {cartao("IoU", fmt(i_img), sub_img, TIPS["iou"])}
      {cartao("HD95", hd95_txt, hd95_sub, TIPS["hd95"])}
      {cartao("Erro Rel. Área", err_txt, err_sub, TIPS["erro_area"])}
    </div>
    <details class="ref-box">
      <summary>{resumo_ref}</summary>
      <div class="grelha3">
        {cartao("mDice (teste)", fmt(md), sub_mod, TIPS["mdice"])}
        {cartao("mIoU (teste)", fmt(mi), sub_mod, TIPS["miou"])}
        {cartao("Erro Rel. Área", ma_txt, sub_mod, TIPS["m_erro_area"])}
      </div>
    </details>"""

    img_prev = sobrepor(img, mask)
    if caixa_auto is not None:
        img_prev = desenhar_caixa(img_prev, caixa_auto)
    img_comp = sobrepor_comparacao(img, mask, g)
    return img_prev, img_comp, html


def ao_clicar(imagem, modo, modelo, canto, gt, evt: gr.SelectData):
    if imagem is None:
        return None, None, msg("⬆️ Escolha uma imagem de teste ou clique em «📤 Carregar imagem» primeiro."), None
    img = imagem[..., :3]

    x, y = evt.index
    if e_modo_auto(modelo, modo):
        return gr.update(), gr.update(), dica(modelo, modo), None

    if modo.startswith("Ponto"):
        out_prev, out_comp, html = resultado(img, {"ponto": (x, y)}, modelo, gt)
        return out_prev, out_comp, html, None

    if canto is None:
        return marcar(img, (x, y)), None, msg("Canto 1 registado. Clique no canto oposto."), (x, y)

    x0, y0 = canto
    caixa = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
    out_prev, out_comp, html = resultado(img, {"caixa": caixa}, modelo, gt)
    return out_prev, out_comp, html, None


def sem_prompt(imagem, modelo, gt):
    if imagem is None:
        return None, None, msg("⬆️ Escolha uma imagem de teste ou clique em «📤 Carregar imagem» primeiro.")
    if precisa_prompt(modelo) and not suporta_pipeline_auto(modelo):
        return None, None, msg("O pipeline automático (U-Net → Caixa → SAM 2 FT) só está disponível para o modelo SAM 2 afinado.")
    return resultado(imagem[..., :3], {"auto": True}, modelo, gt)


def ao_selecionar_teste(etiqueta):
    if not etiqueta:
        return None, None, None, None, ESTADO_INICIAL, None
    img, gt = carregar_imagem_teste(etiqueta)
    return img, gt, None, None, ESTADO_INICIAL, None


def ao_upload_externo(ficheiro):
    """Carrega uma imagem externa escolhida no botão 'Carregar imagem'."""
    if ficheiro is None:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), None
    caminho = getattr(ficheiro, "name", ficheiro)
    img = np.array(Image.open(caminho).convert("RGB"))
    return None, img, None, None, None, ESTADO_INICIAL, None


def ao_carregar_nova_imagem():
    # Ao largar/limpar imagem diretamente no gr.Image, limpa o seletor de teste e a máscara antiga
    return None, None, None, None, ESTADO_INICIAL, None


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
GRADIO6 = "theme" in inspect.signature(gr.Blocks.launch).parameters
ESTILO = dict(theme=TEMA, css=CSS)

NOMES_TESTE = list(listar_imagens_teste().keys())
PRIMEIRA = NOMES_TESTE[0] if NOMES_TESTE else None
IMG_INICIAL, GT_INICIAL = carregar_imagem_teste(PRIMEIRA) if PRIMEIRA else (None, None)

with gr.Blocks(title="Segmentação de Pólipos", fill_width=True, **({} if GRADIO6 else ESTILO)) as demo:
    gr.HTML(HERO)
    canto = gr.State(None)

    # Barra superior de controlos numa única linha
    with gr.Row(equal_height=True):
        seletor_teste = gr.Dropdown(
            choices=NOMES_TESTE,
            value=PRIMEIRA,
            label=f"Imagem de teste ({len(NOMES_TESTE)} disponíveis)",
            scale=3,
        )
        btn_upload = gr.UploadButton(
            "📤 Carregar imagem",
            file_types=["image"],
            variant="secondary",
            scale=2,
        )
        modelo = gr.Dropdown(
            choices=MODELOS,
            value="SAM 2 afinado",
            label="Modelo",
            scale=2,
        )
        modo = gr.Radio(
            MODOS_SAM2_FT,
            value=MODOS_MANUAIS[1],
            label="Tipo de prompt",
            scale=4,
        )
        btn_seg = gr.Button("Segmentar", variant="primary", visible=False, scale=1)
        btn_limpar = gr.Button("Limpar", scale=1)

    aviso_modo = gr.HTML(dica("SAM 2 afinado", MODOS_MANUAIS[1]))

    # Linha 1: Imagem de colonoscopia (esquerda) lado a lado com Imagem + Máscara prevista (direita)
    with gr.Row(equal_height=True):
        imagem_entrada = gr.Image(
            value=IMG_INICIAL,
            label="Imagem de colonoscopia (clique para marcar o pólipo)",
            type="numpy",
            sources=["upload"],
            interactive=True,
            height=320,
        )
        imagem_saida = gr.Image(
            label="Imagem com máscara prevista",
            interactive=False,
            height=320,
        )

    # Linha 2: Máscara real + Sobreposição (esquerda) | Métricas compactas em 2 linhas de 4 cartões (direita)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            with gr.Row(equal_height=True):
                mascara_real = gr.Image(
                    value=GT_INICIAL,
                    label="Máscara real / Ground Truth (opcional em novas imagens)",
                    type="numpy",
                    sources=["upload"],
                    interactive=True,
                    height=220,
                )
                imagem_comparacao = gr.Image(
                    label="Sobreposição: Prevista vs Real",
                    interactive=False,
                    height=220,
                )
            gr.HTML(LEGENDA_COMP)

        with gr.Column(scale=6):
            resultados = gr.HTML(ESTADO_INICIAL)

    gr.HTML(RODAPE)

    seletor_teste.input(
        ao_selecionar_teste,
        [seletor_teste],
        [imagem_entrada, mascara_real, imagem_saida, imagem_comparacao, resultados, canto],
    )
    btn_upload.upload(
        ao_upload_externo,
        [btn_upload],
        [seletor_teste, imagem_entrada, mascara_real, imagem_saida, imagem_comparacao, resultados, canto],
    )
    imagem_entrada.upload(
        ao_carregar_nova_imagem,
        None,
        [seletor_teste, mascara_real, imagem_saida, imagem_comparacao, resultados, canto],
    )
    imagem_entrada.clear(
        ao_carregar_nova_imagem,
        None,
        [seletor_teste, mascara_real, imagem_saida, imagem_comparacao, resultados, canto],
    )
    imagem_entrada.select(
        ao_clicar,
        [imagem_entrada, modo, modelo, canto, mascara_real],
        [imagem_saida, imagem_comparacao, resultados, canto],
    )
    btn_seg.click(
        sem_prompt,
        [imagem_entrada, modelo, mascara_real],
        [imagem_saida, imagem_comparacao, resultados],
    )

    def ao_mudar_modelo(m, md):
        if not precisa_prompt(m):
            return gr.update(visible=False), gr.update(visible=True), dica(m, md), None
        opcoes = modos_para_modelo(m)
        novo_modo = md if md in opcoes else MODOS_MANUAIS[1]
        auto = e_modo_auto(m, novo_modo)
        return (
            gr.update(choices=opcoes, value=novo_modo, visible=True),
            gr.update(visible=auto),
            dica(m, novo_modo),
            None,
        )

    def ao_mudar_modo(m, md):
        auto = e_modo_auto(m, md)
        return gr.update(visible=auto), dica(m, md), None

    modelo.change(ao_mudar_modelo, [modelo, modo], [modo, btn_seg, aviso_modo, canto])
    modo.change(ao_mudar_modo, [modelo, modo], [btn_seg, aviso_modo, canto])
    btn_limpar.click(
        lambda: (None, None, ESTADO_INICIAL, None),
        None,
        [imagem_saida, imagem_comparacao, resultados, canto],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interface de segmentação de pólipos (Gradio)")
    parser.add_argument(
        "--share",
        action="store_true",
        default=os.environ.get("GRADIO_SHARE", "0").lower() in ("1", "true", "yes"),
        help="Abrir link público Gradio (desligado por omissão).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        help="Porta local (por omissão: 7860).",
    )
    args = parser.parse_args()

    pre_carregar()
    demo.launch(share=args.share, server_port=args.port, **(ESTILO if GRADIO6 else {}))

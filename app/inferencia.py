"""Inferência para a interface: U-Net, SAM e SAM 2 (com/sem afinação) + Pipeline Automático (U-Net → Caixa → SAM 2 FT).

Contrato:  predict(img, prompt, modelo) -> (masks[3,H,W] bool, scores[3])
  img     : np.ndarray HxWx3 uint8 RGB, resolução original
  prompt  : {"ponto": (x, y)} | {"caixa": (x0, y0, x1, y1)} | {"auto": True}
  modelo  : um dos valores de MODELOS

Notas sobre {"auto": True}:
  - Se modelo == "U-Net": executa a U-Net normalmente.
  - Se modelo == "SAM 2 afinado": executa o pipeline automático
    U-Net → extração da caixa envolvente → refinamento no SAM 2 FT (caixa).
  - Nos restantes modelos SAM/SAM 2, o modo automático não é suportado.
  - Os metadados da última execução automática (caixa gerada, tempos por etapa,
    área da U-Net, estado de simulação) ficam disponíveis em ultimo_pipeline_auto().
"""
import json
import os
import re
import tarfile
import time
import urllib.request
import zipfile

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from pathlib import Path
import numpy as np

# --------------------------------------------------------------------------- #
# Configuração do GitHub Release (substitui o Google Drive)
# --------------------------------------------------------------------------- #
GITHUB_REPO = os.environ.get("P2_GITHUB_REPO", "danysm2005/DL_P2_TP2-G1")
GITHUB_TAG = os.environ.get("P2_GITHUB_TAG", "v1.0-modelos")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")  # opcional (só se o repo for privado)
ASSETS_FALLBACK = ["pesos_modelos.zip"]            # fallback direto se a API atingir limite no Colab

_RAIZ_PROJETO = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("P2_BASE", str(_RAIZ_PROJETO / "assets_release")))
LOCAIS_BASE = [BASE] if BASE == _RAIZ_PROJETO else [BASE, _RAIZ_PROJETO]
IMG_UNET = (352, 352)
EXTS_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

MODELOS = ["U-Net", "SAM", "SAM afinado", "SAM 2", "SAM 2 afinado"]
_CHAVES = {
    "U-Net": "unet",
    "SAM": "sam",
    "SAM afinado": "sam_ft",
    "SAM 2": "sam2",
    "SAM 2 afinado": "sam2_ft",
}

_cache, _imagem_atual, _simulados, _detalhes, _estado = {}, {}, set(), {}, {}
_ultimo_auto = {"ativo": False}

_RE_PARTICAO_EXCLUIDA = re.compile(
    r"^(?:train(?:ing)?|treino|val|valid(?:ation|acao|ação)?)(?:[_\-\s].*)?$"
    r"|^.*[_\-\s](?:train(?:ing)?|treino|val|valid(?:ation|acao|ação)?)$"
)
_RE_AFINADO = re.compile(
    r"(?:^|[_\-/\\])(ft|fine|afin|caixa|box|ponto|point|decoder)",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Download e cache dos assets do GitHub Release
# --------------------------------------------------------------------------- #
class _RedirectSemAuth(urllib.request.HTTPRedirectHandler):
    """Remove o header Authorization ao seguir redirects para o CDN do GitHub."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        novo = super().redirect_request(req, fp, code, msg, headers, newurl)
        if novo is not None:
            novo.remove_header("Authorization")
            novo.remove_header("Accept")
        return novo


def _headers_github(accept="application/vnd.github+json"):
    h = {"User-Agent": "polyp-segmentation-app", "Accept": accept}
    if GITHUB_TOKEN:
        h["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return h


def _descarregar_ficheiro(url, destino, tamanho_esperado=None, usar_api_octet=False):
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.stat().st_size > 0:
        if tamanho_esperado is None or destino.stat().st_size == tamanho_esperado:
            return destino

    tmp = destino.with_suffix(destino.suffix + ".part")
    accept = "application/octet-stream" if usar_api_octet else "*/*"
    req = urllib.request.Request(url, headers=_headers_github(accept))
    opener = urllib.request.build_opener(_RedirectSemAuth())

    print(f"[release] A descarregar {destino.name}...")
    try:
        with opener.open(req, timeout=300) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or tamanho_esperado or 0)
            lido, ultimo_pct = 0, -10
            while True:
                bloco = resp.read(1024 * 1024)  # 1 MB
                if not bloco:
                    break
                f.write(bloco)
                lido += len(bloco)
                if total > 0:
                    pct = int(100 * lido / total)
                    if pct >= ultimo_pct + 10 or pct == 100:
                        ultimo_pct = pct
                        print(f"[release]   {destino.name}: {lido / 1e6:.1f}/{total / 1e6:.1f} MB ({pct}%)")
        tmp.replace(destino)
        print(f"[release] Concluído: {destino.name}")
        return destino
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _extrair_arquivo(caminho_arq, destino):
    nome = caminho_arq.name.lower()
    print(f"[release] A extrair {caminho_arq.name} para {destino}...")
    if nome.endswith(".zip"):
        with zipfile.ZipFile(caminho_arq, "r") as zf:
            zf.extractall(destino)
    elif nome.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(caminho_arq, "r:*") as tf:
            tf.extractall(destino)


def garantir_release():
    """Descarrega e extrai (uma única vez) os assets do GitHub Release para BASE."""
    if _estado.get("release_ok"):
        return
    _estado["release_ok"] = True

    if os.environ.get("P2_SKIP_RELEASE", "0").lower() in ("1", "true", "yes"):
        return

    BASE.mkdir(parents=True, exist_ok=True)
    endpoint = (
        f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
        if GITHUB_TAG == "latest"
        else f"https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{GITHUB_TAG}"
    )

    assets = []
    usar_api = bool(GITHUB_TOKEN)
    try:
        req = urllib.request.Request(endpoint, headers=_headers_github())
        with urllib.request.urlopen(req, timeout=30) as resp:
            release = json.loads(resp.read().decode("utf-8"))
        tag = release.get("tag_name", GITHUB_TAG)
        assets = release.get("assets", [])
        print(f"[release] Release {GITHUB_REPO}@{tag}: {len(assets)} asset(s) encontrado(s)")
    except Exception as e:
        print(
            f"[release] AVISO: falha na API ({type(e).__name__}: {e}). "
            f"A usar download direto da tag {GITHUB_TAG}..."
        )
        usar_api = False
        assets = [
            {
                "name": nome,
                "size": None,
                "id": f"direto-{GITHUB_TAG}",
                "updated_at": GITHUB_TAG,
                "browser_download_url": (
                    f"https://github.com/{GITHUB_REPO}/releases/latest/download/{nome}"
                    if GITHUB_TAG == "latest"
                    else f"https://github.com/{GITHUB_REPO}/releases/download/{GITHUB_TAG}/{nome}"
                ),
            }
            for nome in ASSETS_FALLBACK
        ]

    for asset in assets:
        nome = asset["name"]
        tamanho = asset.get("size")
        url_dl = asset["url"] if usar_api else asset["browser_download_url"]
        assinatura = f"{asset.get('id')}:{asset.get('updated_at')}:{tamanho}"
        try:
            if nome.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar")):
                marcador = BASE / f".extraido_{nome}"
                if marcador.exists() and marcador.read_text(encoding="utf-8").strip() == assinatura:
                    continue
                arq = _descarregar_ficheiro(url_dl, BASE / nome, tamanho, usar_api_octet=usar_api)
                _extrair_arquivo(arq, BASE)
                marcador.write_text(assinatura, encoding="utf-8")
                arq.unlink(missing_ok=True)
            else:
                _descarregar_ficheiro(url_dl, BASE / nome, tamanho, usar_api_octet=usar_api)
        except Exception as e:
            print(f"[release] ERRO ao processar '{nome}' ({type(e).__name__}: {e})")


def _procurar_ficheiro(nome):
    """Procura um ficheiro diretamente em LOCAIS_BASE ou em subpastas de BASE."""
    for pasta in LOCAIS_BASE:
        p = pasta / nome
        if p.exists():
            return p
    if BASE.exists():
        cands = sorted(BASE.rglob(nome))
        if cands:
            return cands[0]
    return None


def _rel_str(p):
    for raiz in LOCAIS_BASE:
        try:
            return str(p.relative_to(raiz)).lower()
        except ValueError:
            pass
    return p.name.lower()


def modelos_simulados():
    return set(_simulados)


def detalhe_modelo(modelo):
    chave = _CHAVES.get(modelo, "")
    return _detalhes.get(chave, "")


def ultimo_pipeline_auto():
    """Devolve uma cópia dos metadados da última execução do pipeline automático."""
    return dict(_ultimo_auto)


# --------------------------------------------------------------------------- #
# Imagens do conjunto de TESTE (olha apenas para o nome da partição)
# --------------------------------------------------------------------------- #
def _eh_treino_ou_val(caminho, raiz=None):
    p = Path(caminho)
    if raiz is not None:
        try:
            rel = p.relative_to(raiz)
            partes = rel.parts if p.is_dir() else rel.parent.parts
        except ValueError:
            partes = (p.name,) if p.is_dir() else (p.parent.name,)
    else:
        partes = (p.name,) if p.is_dir() else (p.parent.name,)
    return any(_RE_PARTICAO_EXCLUIDA.match(parte.lower()) for parte in partes)


def _achar_mascara(img_path, pastas_mascaras):
    stem = img_path.stem
    candidatas = []
    pai = img_path.parent
    for nome_m in ("masks", "mask", "Ground Truth", "ground_truth", "gt", "mascaras"):
        candidatas.append(pai.parent / nome_m)
        candidatas.append(pai / nome_m)
    candidatas.extend(pastas_mascaras)

    for pasta in candidatas:
        if not pasta.exists():
            continue
        for ext in (img_path.suffix, ".png", ".jpg", ".jpeg", ".tif", ".bmp"):
            p = pasta / f"{stem}{ext}"
            if p.exists() and p != img_path:
                return p
    return None


def _ler_ids_ficheiro_teste(caminho):
    suf = caminho.suffix.lower()
    if suf == ".json":
        try:
            dados = json.loads(caminho.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(dados, dict):
                for k, v in dados.items():
                    if "test" in k.lower() and isinstance(v, list):
                        return [Path(str(x)).stem for x in v]
            elif isinstance(dados, list):
                return [Path(str(x)).stem for x in dados]
        except Exception:
            return []
    elif suf == ".csv":
        try:
            import pandas as pd
            df = pd.read_csv(caminho, sep=None, engine="python")
            if "split" in [c.lower() for c in df.columns]:
                col_s = [c for c in df.columns if c.lower() == "split"][0]
                df = df[df[col_s].astype(str).str.lower().str.contains("test")]
            for c in df.columns:
                if any(k in c.lower() for k in ("id", "img", "image", "file", "nome", "path")):
                    return [Path(str(x)).stem for x in df[c].dropna().tolist()]
        except Exception:
            return []
    else:
        linhas = [l.strip() for l in caminho.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        return [Path(l.split(",")[0].strip()).stem for l in linhas if not l.lower().startswith(("id", "image", "file"))]
    return []


def listar_imagens_teste():
    """Devolve dict {etiqueta: (caminho_img, caminho_gt_ou_None)} apenas do conjunto de TESTE."""
    if "teste" in _estado:
        return _estado["teste"]

    garantir_release()

    pares = {}
    raizes_busca = []
    if os.environ.get("P2_TEST_DIR"):
        raizes_busca.append(Path(os.environ["P2_TEST_DIR"]))
    for r in LOCAIS_BASE:
        if r not in raizes_busca:
            raizes_busca.append(r)

    pastas_mascaras = [
        p for r in raizes_busca if r.exists()
        for p in r.rglob("*")
        if p.is_dir() and re.search(r"mask|ground.?truth|\bgt\b|mascara", p.name.lower())
    ]

    def _registar(origem, img_p, raiz):
        if not img_p.is_file() or img_p.suffix.lower() not in EXTS_IMG:
            return
        if _eh_treino_ou_val(img_p, raiz=raiz):
            return
        if re.search(r"mask|ground.?truth|mascara|figuras", img_p.parent.name.lower()):
            return
        etiqueta = f"[{origem}] {img_p.name}"
        if etiqueta not in pares:
            pares[etiqueta] = (img_p, _achar_mascara(img_p, pastas_mascaras))

    # 1. Pasta explícita definida pelo utilizador (P2_TEST_DIR)
    if os.environ.get("P2_TEST_DIR"):
        d = Path(os.environ["P2_TEST_DIR"])
        if d.exists():
            for p in sorted(d.rglob("*")):
                _registar("Teste", p, raiz=d)

    # 2. Ficheiros de lista de split de teste (*test*.txt/.csv/.json ou data/splits*.json)
    if not pares:
        todas_imgs = {}
        for raiz in LOCAIS_BASE:
            if not raiz.exists():
                continue
            for p in raiz.rglob("*"):
                if (
                    p.is_file()
                    and p.suffix.lower() in EXTS_IMG
                    and not re.search(r"mask|ground.?truth|mascara|figuras", p.parent.name.lower())
                ):
                    todas_imgs.setdefault(p.stem, p)

        if todas_imgs:
            padroes = (
                "*test*.txt", "*test*.csv", "*test*.json",
                "*/*test*.txt", "*/*test*.csv", "*/*test*.json",
                "splits*.json", "data/splits*.json",
            )
            for raiz in LOCAIS_BASE:
                if not raiz.exists():
                    continue
                for padrao in padroes:
                    for f in sorted(raiz.glob(padrao)):
                        if "resultados" in str(f).lower() or "tabela" in f.name.lower():
                            continue
                        for stem in _ler_ids_ficheiro_teste(f):
                            if stem in todas_imgs:
                                _registar(f.stem, todas_imgs[stem], raiz=raiz)
                        if pares:
                            break
                    if pares:
                        break
                if pares:
                    break

    # 3. Pastas explicitamente de teste ou teste externo (ex.: test/, teste/, CVC-ClinicDB/)
    if not pares:
        for raiz in LOCAIS_BASE:
            if not raiz.exists():
                continue
            for d in sorted(raiz.rglob("*")):
                if not d.is_dir() or _eh_treino_ou_val(d, raiz=raiz):
                    continue
                nome_l = d.name.lower()
                if re.search(r"\btest\b|\bteste\b|test_images|cvc", nome_l) and not re.search(r"mask|ground.?truth|mascara", nome_l):
                    for p in sorted(d.rglob("*")):
                        _registar(d.name, p, raiz=raiz)
            if pares:
                break

    pares = dict(sorted(pares.items()))
    _estado["teste"] = pares
    if pares:
        com_gt = sum(1 for _, m in pares.values() if m is not None)
        print(f"[inferencia] imagens de TESTE carregadas: {len(pares)} ({com_gt} com máscara real)")
    else:
        print(f"[inferencia] AVISO: nenhuma imagem de TESTE encontrada em {LOCAIS_BASE}. "
              "Use o botão 'Carregar imagem' na interface ou defina P2_TEST_DIR.")
    return pares


def carregar_imagem_teste(etiqueta):
    """Devolve (img_rgb_uint8, mask_uint8_ou_None) para a etiqueta escolhida."""
    from PIL import Image
    pares = listar_imagens_teste()
    if etiqueta not in pares:
        return None, None
    img_p, gt_p = pares[etiqueta]
    img = np.array(Image.open(img_p).convert("RGB"))
    gt = np.array(Image.open(gt_p).convert("L")) if gt_p and gt_p.exists() else None
    return img, gt


# --------------------------------------------------------------------------- #
# Procura de checkpoints
# --------------------------------------------------------------------------- #
def _eh_ckpt_afinado(p, raiz=None):
    try:
        rel = str(p.relative_to(raiz)) if raiz is not None else p.name
    except ValueError:
        rel = p.name
    if "runs_samfine" in rel.lower():
        return True
    return bool(_RE_AFINADO.search(rel))


def _escolher_seed_unet():
    """Seed com melhor mDice de VALIDAÇÃO (nunca o teste). UNET_SEED=2 força uma."""
    if os.environ.get("UNET_SEED"):
        s = int(os.environ["UNET_SEED"])
        _estado["seed_unet"] = s
        return s
    if "seed_unet" in _estado:
        return _estado["seed_unet"]
    melhor, seed = -1.0, None
    for s in (1, 2, 3):
        npz = _procurar_ficheiro(f"unet_val_seed{s}.npz")
        ck = _procurar_ficheiro(f"unet_seed{s}_final.keras")
        if npz and ck:
            d = float(np.mean(np.load(npz)["dice"]))
            print(f"[inferencia] U-Net seed {s}: mDice validação = {d:.4f}")
            if d > melhor:
                melhor, seed = d, s
    if seed is None:
        for s in (1, 2, 3):
            if _procurar_ficheiro(f"unet_seed{s}_final.keras"):
                seed = s
                break
    seed = seed if seed is not None else 1
    _estado["seed_unet"] = seed
    return seed


def _achar_sam_base():
    if os.environ.get("SAM_CKPT"):
        return Path(os.environ["SAM_CKPT"])
    p = _procurar_ficheiro("sam_vit_b_01ec64.pth")
    return p if p is not None else BASE / "sam_vit_b_01ec64.pth"


def _achar_sam2_base():
    if os.environ.get("SAM2_CKPT"):
        return Path(os.environ["SAM2_CKPT"])
    cands = []
    for pasta in LOCAIS_BASE:
        if pasta.exists():
            cands.extend(p for p in pasta.rglob("sam2*.pt") if not _eh_ckpt_afinado(p, pasta))
    cands = sorted(set(cands), key=lambda p: (0 if "2.1" in p.name.lower() else 1, 0 if "hiera" in p.name.lower() else 1, len(p.parts), p.name))
    return cands[0] if cands else None


def _checkpoints_afinados():
    """Todos os checkpoints afinados (*.pt/*.pth) em runs_SAMfine ou soltos no release."""
    achados = set()
    for raiz in LOCAIS_BASE:
        if not raiz.exists():
            continue
        for ext in ("*.pt", "*.pth"):
            for p in raiz.rglob(ext):
                if p.name == "sam_vit_b_01ec64.pth":
                    continue
                if _eh_ckpt_afinado(p, raiz):
                    achados.add(p)
    return sorted(achados)


def _achar_afinado(sam2, tipo):
    """Encontra o checkpoint afinado específico para (sam1/sam2) e (caixa/ponto)."""
    env_var = f"{'SAM2' if sam2 else 'SAM'}_AFINADO_{tipo.upper()}"
    if os.environ.get(env_var):
        return Path(os.environ[env_var])
    env_geral = "SAM2_AFINADO" if sam2 else "SAM_AFINADO"
    if os.environ.get(env_geral):
        return Path(os.environ[env_geral])

    cands = [p for p in _checkpoints_afinados() if ("sam2" in _rel_str(p)) == sam2]
    if tipo == "caixa":
        por_tipo = [p for p in cands if "caixa" in _rel_str(p) or "box" in _rel_str(p)]
    else:
        por_tipo = [p for p in cands if "ponto" in _rel_str(p) or "point" in _rel_str(p)]

    cands = por_tipo or cands
    seed_alvo = _escolher_seed_unet()
    pref = (
        [p for p in cands if f"split{seed_alvo}_seed{seed_alvo}" in _rel_str(p)]
        or [p for p in cands if f"seed{seed_alvo}" in _rel_str(p)]
        or [p for p in cands if "split1_seed1" in _rel_str(p)]
        or cands
    )
    return pref[0] if pref else None


# --------------------------------------------------------------------------- #
# Carregamento (uma só vez)
# --------------------------------------------------------------------------- #
def _carregar_unet():
    import tensorflow as tf
    try:
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
    except RuntimeError:
        pass
    try:
        import tf_keras as keras
    except ImportError:
        from tensorflow import keras

    s = _escolher_seed_unet()
    ck = _procurar_ficheiro(f"unet_seed{s}_final.keras")
    if ck is None:
        cands_keras = sorted(BASE.rglob("*.keras")) if BASE.exists() else []
        if not cands_keras:
            raise FileNotFoundError(f"sem modelo U-Net (*.keras) em {LOCAIS_BASE}")
        ck = cands_keras[0]

    model = keras.models.load_model(str(ck), compile=False)
    npz = _procurar_ficheiro(f"unet_val_seed{s}.npz")
    thr = float(np.load(npz)["thr"]) if npz else 0.5
    _estado["seed_unet"] = s
    _detalhes["unet"] = f"seed {s} · thr {thr:.2f}"
    print(f"[inferencia] U-Net carregada (tf_keras): {ck.name}, threshold {thr}")
    return model, thr


def _aplicar_pesos(rede, caminho, decoder_attr):
    import torch
    try:
        ck = torch.load(caminho, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(caminho, map_location="cpu")
    sd = ck.get("state_dict", ck.get("model", ck)) if isinstance(ck, dict) else ck.state_dict()
    alvo = rede if any(k.startswith(decoder_attr + ".") for k in sd) else getattr(rede, decoder_attr)
    alvo.load_state_dict(sd, strict=True)
    print(f"[inferencia]   pesos de {Path(caminho).name} carregados (strict=True)")


def _carregar_sam(afinado, tipo=None):
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    ckpt_sam = _achar_sam_base()
    if not ckpt_sam.exists():
        raise FileNotFoundError(f"sem sam_vit_b_01ec64.pth em {LOCAIS_BASE}")
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt_sam))
    if afinado:
        ck = _achar_afinado(sam2=False, tipo=tipo)
        if ck is None:
            raise FileNotFoundError(f"sem checkpoint SAM afinado ({tipo}) em {LOCAIS_BASE}")
        _aplicar_pesos(sam, ck, "mask_decoder")
        rotulo_ck = ck.stem if ck.parent in LOCAIS_BASE else ck.parent.name
        _detalhes[f"sam_ft_{tipo}"] = f"ViT-B · FT {tipo} ({rotulo_ck})"
        _detalhes["sam_ft"] = f"ViT-B · FT ({tipo})"
    else:
        _detalhes["sam"] = "ViT-B · Zero-Shot"
    sam.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    print(f"[inferencia] {'SAM afinado (' + tipo + ')' if afinado else 'SAM'} carregado")
    return SamPredictor(sam)


def _configs_sam2_candidatos(ck):
    if os.environ.get("SAM2_CFG"):
        return [os.environ["SAM2_CFG"]]
    nome = ck.name.lower()
    tam = "t" if "tiny" in nome else "b+" if ("base" in nome or "b+" in nome) else "l" if "large" in nome else "s"
    cfg_21 = f"configs/sam2.1/sam2.1_hiera_{tam}.yaml"
    cfg_20 = f"configs/sam2/sam2_hiera_{tam}.yaml"
    return [cfg_21, cfg_20] if "2.1" in nome else [cfg_20, cfg_21]


def _carregar_sam2(afinado, tipo=None):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    base = _achar_sam2_base()
    if base is None:
        raise FileNotFoundError(f"sem sam2*.pt em {LOCAIS_BASE}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rede, ultimo_erro = None, None
    for cfg in _configs_sam2_candidatos(base):
        try:
            rede = build_sam2(cfg, str(base), device=dev)
            break
        except Exception as e:
            ultimo_erro = e
    if rede is None:
        raise ultimo_erro

    if afinado:
        ck = _achar_afinado(sam2=True, tipo=tipo)
        if ck is None:
            raise FileNotFoundError(f"sem checkpoint SAM 2 afinado ({tipo}) em {LOCAIS_BASE}")
        _aplicar_pesos(rede, ck, "sam_mask_decoder")
        rotulo_ck = ck.stem if ck.parent in LOCAIS_BASE else ck.parent.name
        _detalhes[f"sam2_ft_{tipo}"] = f"Hiera · FT {tipo} ({rotulo_ck})"
        _detalhes["sam2_ft"] = f"Hiera · FT ({tipo})"
    else:
        _detalhes["sam2"] = f"Hiera · Zero-Shot ({base.name})"
    print(f"[inferencia] {'SAM 2 afinado (' + tipo + ')' if afinado else 'SAM 2'} carregado")
    return SAM2ImagePredictor(rede)


_CARREGADORES = {
    "unet": _carregar_unet,
    "sam": lambda: _carregar_sam(False),
    "sam_ft_caixa": lambda: _carregar_sam(True, "caixa"),
    "sam_ft_ponto": lambda: _carregar_sam(True, "ponto"),
    "sam2": lambda: _carregar_sam2(False),
    "sam2_ft_caixa": lambda: _carregar_sam2(True, "caixa"),
    "sam2_ft_ponto": lambda: _carregar_sam2(True, "ponto"),
}


def _get(chave):
    garantir_release()
    if chave not in _cache:
        try:
            _cache[chave] = _CARREGADORES[chave]()
        except Exception as e:
            print(f"[inferencia] '{chave}' indisponível ({type(e).__name__}: {e}) -> STUB")
            _cache[chave] = None
    return _cache[chave]


def pre_carregar():
    garantir_release()
    print(f"[inferencia] P2_BASE = {BASE}")
    afinados = _checkpoints_afinados()
    print("[inferencia] checkpoints afinados encontrados:", [_rel_str(p) for p in afinados] or "nenhum")
    for k in _CARREGADORES:
        _get(k)
    _ler_ranking(diagnostico=True)
    listar_imagens_teste()


# --------------------------------------------------------------------------- #
# Inferência e Pipeline Automático (U-Net → Caixa → SAM 2 FT)
# --------------------------------------------------------------------------- #
def _unet(img):
    import tensorflow as tf
    model, thr = _get("unet")
    h, w = img.shape[:2]
    x = tf.image.resize(img, IMG_UNET) / 255.0
    p = model.predict(x[None], verbose=0)[0]
    p = tf.image.resize(p, (h, w)).numpy()[..., 0]
    return p > thr, p


def _caixa_de_mascara(mask, min_rel_area=0.05):
    """Extrai a caixa envolvente (x0, y0, x1, y1) de uma máscara binária.

    Remove pequenas ilhas de ruído (< 5% da maior componente conexa) para evitar
    que píxeis isolados distorçam a caixa passada ao SAM / SAM 2.
    """
    m = np.asarray(mask) > 0
    if not m.any():
        return None
    try:
        from scipy.ndimage import label
        rotulos, n = label(m)
        if n > 1:
            areas = np.bincount(rotulos.ravel())[1:]  # ignora fundo (0)
            limiar = max(1.0, areas.max() * float(min_rel_area))
            manter = np.where(areas >= limiar)[0] + 1
            m = np.isin(rotulos, manter)
    except Exception:
        pass

    ys, xs = np.where(m)
    if len(xs) == 0:
        return None

    h, w = m.shape[:2]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if x1 == x0:
        x1 = min(w - 1, x0 + 1)
        x0 = max(0, x1 - 1)
    if y1 == y0:
        y1 = min(h - 1, y0 + 1)
        y0 = max(0, y1 - 1)
    return (x0, y0, x1, y1)


def _sam(img, prompt, chave, multimask=True):
    import torch
    pred = _get(chave)
    k = (chave, img.shape, hash(img.tobytes()))
    with torch.inference_mode():
        if _imagem_atual.get(chave) != k:
            pred.set_image(img)
            _imagem_atual[chave] = k
        if "caixa" in prompt:
            kw = dict(box=np.array(prompt["caixa"], dtype=np.float32))
        else:
            x, y = prompt["ponto"]
            kw = dict(point_coords=np.array([[x, y]], dtype=np.float32), point_labels=np.array([1]))
        masks, scores, _ = pred.predict(multimask_output=multimask, **kw)

    if not multimask:
        m = np.asarray(masks[0], dtype=bool)
        s = float(scores[0])
        return np.stack([m] * 3), np.array([s] * 3)
    return np.asarray(masks).astype(bool), np.asarray(scores, dtype=float)


def _predict_pipeline_auto(img, modelo="SAM 2 afinado"):
    """Pipeline automático em 2 etapas: U-Net gera caixa -> SAM 2 FT (caixa) refina."""
    global _ultimo_auto
    h, w = img.shape[:2]
    chave_base = _CHAVES[modelo]
    afinado = modelo.endswith("afinado")
    chave_sam = f"{chave_base}_caixa" if afinado else chave_base

    # Etapa 1: U-Net deteta o pólipo e gera a máscara inicial
    t0 = time.perf_counter()
    unet_simulada = _get("unet") is None
    if unet_simulada:
        _simulados.add("U-Net")
        masks_u, scores_u = _stub(img, {"auto": True})
        mask_unet = masks_u[int(np.argmax(scores_u))]
    else:
        _simulados.discard("U-Net")
        mask_unet, _ = _unet(img)
    tempo_unet = time.perf_counter() - t0

    caixa = _caixa_de_mascara(mask_unet)
    area_unet_px = int(np.asarray(mask_unet, dtype=bool).sum())

    # Se a U-Net não detetou nenhum pólipo, devolve máscara vazia (sem inventar caixa)
    if caixa is None:
        sam_simulado = _get(chave_sam) is None
        if sam_simulado:
            _simulados.add(modelo)
        else:
            _simulados.discard(modelo)
            if afinado and chave_sam in _detalhes:
                _detalhes[chave_base] = _detalhes[chave_sam]
        _ultimo_auto = {
            "ativo": True,
            "modelo_sam": modelo,
            "caixa": None,
            "tempo_unet": tempo_unet,
            "tempo_sam": 0.0,
            "area_unet_px": 0,
            "unet_simulada": unet_simulada,
            "sam_simulado": sam_simulado,
        }
        return np.zeros((3, h, w), dtype=bool), np.zeros(3, dtype=float)

    # Etapa 2: SAM / SAM 2 refina a segmentação usando a caixa gerada pela U-Net
    t1 = time.perf_counter()
    sam_simulado = _get(chave_sam) is None
    if sam_simulado:
        _simulados.add(modelo)
        masks, scores = _stub(img, {"caixa": caixa})
    else:
        _simulados.discard(modelo)
        if afinado and chave_sam in _detalhes:
            _detalhes[chave_base] = _detalhes[chave_sam]
        masks, scores = _sam(img, {"caixa": caixa}, chave_sam, multimask=not afinado)
    tempo_sam = time.perf_counter() - t1

    _ultimo_auto = {
        "ativo": True,
        "modelo_sam": modelo,
        "caixa": caixa,
        "tempo_unet": tempo_unet,
        "tempo_sam": tempo_sam,
        "area_unet_px": area_unet_px,
        "unet_simulada": unet_simulada,
        "sam_simulado": sam_simulado,
    }
    return masks, scores


def predict(img, prompt, modelo):
    global _ultimo_auto
    img = np.ascontiguousarray(img[..., :3])

    # Pipeline automático exclusivo: U-Net -> Caixa -> SAM 2 FT
    if prompt.get("auto") and modelo != "U-Net":
        if modelo != "SAM 2 afinado":
            raise ValueError(
                f"O pipeline automático (U-Net → Caixa → SAM 2 FT) só está disponível para 'SAM 2 afinado' (recebido: '{modelo}')."
            )
        return _predict_pipeline_auto(img, modelo)

    _ultimo_auto = {"ativo": False}

    chave_base = _CHAVES[modelo]
    afinado = modelo.endswith("afinado")
    tp = "caixa" if "caixa" in prompt else "ponto"
    chave = f"{chave_base}_{tp}" if afinado else chave_base

    if _get(chave) is None:
        _simulados.add(modelo)
        return _stub(img, prompt)
    _simulados.discard(modelo)

    if afinado and chave in _detalhes:
        _detalhes[chave_base] = _detalhes[chave]

    if modelo == "U-Net":
        m, p = _unet(img)
        s = float(p[m].mean()) if m.any() else 0.0
        return np.stack([m] * 3), np.array([s] * 3)

    return _sam(img, prompt, chave, multimask=not afinado)


# --------------------------------------------------------------------------- #
# mDice / mIoU / Erro Rel. Área de cada modelo no conjunto de TESTE
# --------------------------------------------------------------------------- #
def _ler_ranking(diagnostico=False):
    garantir_release()
    if "df" not in _estado:
        cands = [
            _RAIZ_PROJETO / "paper" / "tabelas" / "resultados_finais_relatorio" / "tabela_global_3seeds.csv",
            _RAIZ_PROJETO / "paper" / "tabelas" / "ranking_modelos.csv",
            BASE / "resultados_finais_relatorio" / "tabela_global_3seeds.csv",
            BASE / "runs" / "tabela_global_3seeds.csv",
            BASE / "tabela_global_3seeds.csv",
            BASE / "ranking_modelos.csv",
            _RAIZ_PROJETO / "runs" / "tabela_global_3seeds.csv",
        ]
        for nome_csv in ("tabela_global_3seeds.csv", "ranking_modelos.csv"):
            achado = _procurar_ficheiro(nome_csv)
            if achado and achado not in cands:
                cands.append(achado)

        df = None
        for p in cands:
            if p.exists():
                try:
                    import pandas as pd
                    df = pd.read_csv(p, sep=None, engine="python")
                    print(f"[inferencia] tabela de métricas lida: {p}")
                    break
                except Exception as e:
                    print(f"[inferencia] erro ao ler {p} ({type(e).__name__}: {e})")
        _estado["df"] = df
    if diagnostico and _estado["df"] is not None:
        print("[inferencia] colunas:", list(_estado["df"].columns))
        print(_estado["df"].head(15).to_string())
    return _estado["df"]


def _num(serie):
    """Extrai o primeiro número (ex.: '0.9372 ± 0.0038' -> 0.9372)."""
    import pandas as pd
    extraido = serie.astype(str).str.extract(r"([-+]?\d+[.,]?\d*)")[0]
    return pd.to_numeric(extraido.str.replace(",", ".", regex=False), errors="coerce")


def _coluna(df, chave):
    cols = [c for c in df.columns if chave in str(c).lower()
            and not re.search(r"std|desvio|ic\s*95|ci\s*95|bootstrap|falhas|low|high|_lo|_hi", str(c).lower())]
    pref = [c for c in cols if "test" in str(c).lower()] or cols
    return pref[0] if pref else None


def _linha_casa(txt, modelo, prompt):
    sam2 = bool(re.search(r"sam\s*[-_ ]?2", txt))
    unet = "unet" in txt or "u-net" in txt
    sem_ft = bool(re.search(r"sem[_\- ]?(fine|ft|afin)|zero|baseline|\bzs\b", txt))
    ft = (not sem_ft) and bool(re.search(r"fine|\bft\b|_ft|ft\b|afin", txt))
    caixa, ponto = bool(re.search(r"caixa|box", txt)), bool(re.search(r"ponto|point", txt))

    if modelo == "U-Net":
        return unet
    if unet or "sam" not in txt:
        return False
    if sam2 != modelo.startswith("SAM 2") or ft != modelo.endswith("afinado"):
        return False
    return (ponto and not caixa) if prompt == "ponto" else (caixa or not ponto)


def _ler_metricas_pipeline_auto():
    """Lê (mDice, mIoU, erro_rel_area_pct) do pipeline automático (Kvasir-SEG) do CSV oficial."""
    garantir_release()
    if "auto_metricas" not in _estado:
        cands = [
            _RAIZ_PROJETO / "paper" / "tabelas" / "resultados_finais_relatorio" / "tabela_pipeline_automatico_unet_sam2.csv",
            BASE / "resultados_finais_relatorio" / "tabela_pipeline_automatico_unet_sam2.csv",
            BASE / "tabela_pipeline_automatico_unet_sam2.csv",
        ]
        achado = _procurar_ficheiro("tabela_pipeline_automatico_unet_sam2.csv")
        if achado and achado not in cands:
            cands.append(achado)

        res = (None, None, None)
        for p in cands:
            if p.exists():
                try:
                    import pandas as pd
                    df = pd.read_csv(p, sep=None, engine="python")
                    col_ds = next((c for c in df.columns if "dataset" in str(c).lower()), df.columns[0])
                    sel = df[df[col_ds].astype(str).str.lower().str.contains("kvasir")]
                    if sel.empty:
                        sel = df.head(1)
                    cd = next(
                        (c for c in df.columns
                         if "pipeline" in str(c).lower() and "dice" in str(c).lower()
                         and not re.search(r"ic\s*95|ci\s*95|delta|Δ", str(c).lower())),
                        None,
                    )
                    ci = next((c for c in df.columns if "iou" in str(c).lower()), None)
                    ca = next((c for c in df.columns if "área" in str(c).lower() or "area" in str(c).lower()), None)
                    if not sel.empty and cd is not None and ci is not None:
                        md = float(_num(sel[cd]).mean())
                        mi = float(_num(sel[ci]).mean())
                        ea = float(_num(sel[ca]).mean()) if ca is not None else None
                        res = (md, mi, ea)
                        print(f"[inferencia] métricas do pipeline automático lidas de: {p}")
                        break
                except Exception as e:
                    print(f"[inferencia] erro ao ler {p} ({type(e).__name__}: {e})")
        _estado["auto_metricas"] = res
    return _estado["auto_metricas"]


def metricas_modelo(modelo, prompt=None):
    """Devolve (mDice, mIoU, erro_rel_area_pct) no conjunto de teste."""
    try:
        if modelo == "SAM 2 afinado" and isinstance(prompt, dict) and prompt.get("auto"):
            return _ler_metricas_pipeline_auto()

        df = _ler_ranking()
        if df is not None:
            tp = "ponto" if (prompt and "ponto" in prompt) else "caixa"
            txt = df.apply(lambda r: " ".join(str(v).lower() for v in r.values if isinstance(v, str)), axis=1)
            sel = df[[_linha_casa(t, modelo, tp) for t in txt]]
            cd, ci = _coluna(df, "dice"), _coluna(df, "iou")
            ca = _coluna(df, "área") or _coluna(df, "area")
            if not sel.empty and cd is not None and ci is not None:
                ea = float(_num(sel[ca]).mean()) if ca is not None else None
                return float(_num(sel[cd]).mean()), float(_num(sel[ci]).mean()), ea

        if modelo == "U-Net":
            s = _estado.get("seed_unet") or _escolher_seed_unet()
            f = _procurar_ficheiro(f"unet_test_seed{s}.npz")
            if f and f.exists():
                z = np.load(f)
                if "dice" in z.files and "iou" in z.files:
                    return float(np.mean(z["dice"])), float(np.mean(z["iou"])), None
        return None, None, None
    except Exception as e:
        print(f"[inferencia] métricas de '{modelo}' não calculadas ({type(e).__name__}: {e})")
        return None, None, None


# --------------------------------------------------------------------------- #
# STUB (só quando falta o checkpoint)
# --------------------------------------------------------------------------- #
def _stub(img, prompt):
    h, w = img.shape[:2]
    rng = np.random.default_rng(0)
    if "caixa" in prompt:
        x0, y0, x1, y1 = prompt["caixa"]
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2
    elif "ponto" in prompt:
        (cx, cy), rx, ry = prompt["ponto"], w * 0.08, h * 0.08
    else:
        cx, cy, rx, ry = w / 2, h / 2, w * 0.12, h * 0.12
    yy, xx = np.ogrid[:h, :w]
    masks, scores = [], []
    for _ in range(3):
        f = 1 + rng.uniform(-0.15, 0.15)
        masks.append(((xx - cx) / max(rx * f, 1)) ** 2 + ((yy - cy) / max(ry * f, 1)) ** 2 <= 1)
        scores.append(float(rng.uniform(0.80, 0.97)))
    return np.stack(masks), np.array(scores)

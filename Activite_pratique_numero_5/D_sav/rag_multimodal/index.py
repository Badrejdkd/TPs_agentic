"""Index multimodal des manuels : PyMuPDF (texte + figures) -> CLIP (espace latent commun) -> ChromaDB.

- Les passages sont découpés en fragments de 60 tokens (limite de CLIP : 77 tokens).
- Chaque figure est indexée avec son embedding d'IMAGE et sa légende (« Figure N – ... ») en métadonnée.
- Chaque manuel reçoit un identifiant SHA-256 de son contenu : un manuel modifié est réindexé, un manuel
  inchangé n'est pas recalculé.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import chromadb
import pymupdf
from PIL import Image

from .. import config

_lock = threading.Lock()
_model = None


# ----------------------------------------------------------------------------- CLIP
def _clip():
    """Charge CLIP une seule fois (modèle, prétraitement, tokeniseur, tokeniseur BPE)."""
    global _model
    with _lock:
        if _model is None:
            import open_clip
            import torch
            from open_clip.tokenizer import SimpleTokenizer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pretrained = None if config.CLIP_PRETRAINED.lower() == "none" else config.CLIP_PRETRAINED
            model, _, preprocess = open_clip.create_model_and_transforms(config.CLIP_MODEL, pretrained=pretrained)
            _model = {"model": model.to(device).eval(), "preprocess": preprocess, "device": device,
                      "tokenizer": open_clip.get_tokenizer(config.CLIP_MODEL), "bpe": SimpleTokenizer(),
                      "torch": torch}
    return _model


def encoder_textes(textes: list[str]) -> list[list[float]]:
    m = _clip()
    with m["torch"].inference_mode():
        v = m["model"].encode_text(m["tokenizer"](textes).to(m["device"])).float()
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v.cpu().tolist()


def encoder_image(image) -> list[float]:
    """`image` : chemin ou objet PIL."""
    m = _clip()
    img = Image.open(image) if not isinstance(image, Image.Image) else image
    with m["torch"].inference_mode():
        t = m["preprocess"](img.convert("RGB")).unsqueeze(0).to(m["device"])
        v = m["model"].encode_image(t).float()
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v.cpu().tolist()[0]


def decouper(texte: str, taille: int = 60, chevauchement: int = 10):
    bpe = _clip()["bpe"]
    tokens = bpe.encode(texte)
    for debut in range(0, len(tokens), taille - chevauchement):
        frag = bpe.decode(tokens[debut:debut + taille]).strip()
        if frag:
            yield frag
        if debut + taille >= len(tokens):
            break


# ----------------------------------------------------------------------------- Chroma
def collection():
    client = chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma"))
    return client.get_or_create_collection("manuels_clip", embedding_function=None,
                                           metadata={"hnsw:space": "cosine"})


def _legende(page, rect) -> str:
    """Bloc de texte commençant par « Figure » juste sous l'image."""
    for b in sorted(page.get_text("blocks"), key=lambda b: b[1]):
        texte = b[4].strip().replace("\n", " ")
        if texte.lower().startswith("figure") and -5 <= b[1] - rect.y1 <= 60:
            return texte
    return ""


def indexer_manuel(pdf: Path, force: bool = False) -> dict:
    col = collection()
    doc_id = hashlib.sha256(pdf.read_bytes()).hexdigest()[:24]
    deja = col.get(where={"document_id": doc_id}, limit=1)
    if deja["ids"] and not force:
        return {"manuel": pdf.name, "document_id": doc_id, "statut": "déjà indexé"}
    col.delete(where={"pdf": pdf.name})            # supprime l'ancienne version de ce manuel

    fig_dir = config.INDEX_DIR / "figures" / pdf.stem
    fig_dir.mkdir(parents=True, exist_ok=True)
    pages_txt, n_txt, n_fig = {}, 0, 0
    with pymupdf.open(pdf) as document:
        for num, page in enumerate(document, start=1):
            texte = page.get_text("text", sort=True)
            pages_txt[num] = texte
            frags = list(decouper(texte))
            if frags:
                col.upsert(ids=[f"{doc_id}:texte:{num}:{i}" for i in range(len(frags))],
                           documents=frags, embeddings=encoder_textes(frags),
                           metadatas=[{"type": "texte", "document_id": doc_id, "pdf": pdf.name, "page": num,
                                       "fragment": i} for i in range(len(frags))])
                n_txt += len(frags)
            for info in page.get_images(full=True):
                xref = info[0]
                img = document.extract_image(xref)
                if not img or min(img["width"], img["height"]) < 80:
                    continue
                rects = page.get_image_rects(xref)
                legende = _legende(page, rects[0]) if rects else ""
                chemin = fig_dir / f"page_{num:03d}_image_{xref}.{img['ext']}"
                chemin.write_bytes(img["image"])
                col.upsert(ids=[f"{doc_id}:image:{chemin.name}"], embeddings=[encoder_image(chemin)],
                           documents=[legende or f"Figure de la page {num}"],
                           metadatas=[{"type": "image", "document_id": doc_id, "pdf": pdf.name, "page": num,
                                       "legende": legende, "chemin": str(chemin.resolve())}])
                n_fig += 1
    (config.INDEX_DIR / f"{pdf.stem}_pages.json").write_text(json.dumps(pages_txt, ensure_ascii=False),
                                                              encoding="utf-8")
    return {"manuel": pdf.name, "document_id": doc_id, "statut": "indexé", "fragments": n_txt, "figures": n_fig}


def indexer_tout(force: bool = False) -> list[dict]:
    return [indexer_manuel(p, force) for p in sorted(config.MANUELS_DIR.glob("*.pdf"))]


# ----------------------------------------------------------------------------- recherche
def rechercher(texte: str | None = None, image=None, type_resultat: str | None = None, k: int = 5) -> list[dict]:
    col = collection()
    if col.count() == 0:
        return []
    vecteur = encoder_textes([texte])[0] if texte else encoder_image(image)
    res = col.query(query_embeddings=[vecteur], n_results=min(k, col.count()),
                    where={"type": type_resultat} if type_resultat else None,
                    include=["documents", "metadatas", "distances"])
    return [{"contenu": d, "similarite": round(1 - dist, 3), **m}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def texte_page(pdf_name: str, page: int, max_car: int = 1800) -> str:
    f = config.INDEX_DIR / f"{Path(pdf_name).stem}_pages.json"
    if not f.exists():
        return ""
    return json.loads(f.read_text(encoding="utf-8")).get(str(page), "")[:max_car]


def resoudre_image(image_ref: str) -> Path | None:
    """Une photo client est référencée par un identifiant (ex. img_px200_01) -> fichier dans data/photos."""
    if not image_ref:
        return None
    for ext in ("", ".png", ".jpg", ".jpeg", ".webp"):
        p = config.PHOTOS_DIR / f"{image_ref}{ext}"
        if p.is_file():
            return p
    return None

"""Génère les données FICTIVES du projet de synthèse SAV :
- manuels/manuel_px200.pdf : manuel de l'imprimante fictive PrintNova PX-200 (texte, tableaux, pictogrammes)
- photos/img_px200_01.png  : « photo » de l'écran de l'imprimante avec un pictogramme allumé
- registre_garantie.db      : registre SQLite des garanties (ouvert en lecture seule par l'agent garantie)

Lancer :  python D_sav/data/generer_donnees.py
"""
import io
import random
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Wedge
from PIL import Image, ImageDraw, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ICI = Path(__file__).resolve().parent
(ICI / "manuels").mkdir(exist_ok=True)
(ICI / "photos").mkdir(exist_ok=True)
FIG = ICI / "_figures"
FIG.mkdir(exist_ok=True)

ORANGE, VERT, ROUGE, BLEU, GRIS = "#F28C28", "#2E9E44", "#D62728", "#1F6FB2", "#555555"


# ============================================================================ pictogrammes
def _canvas():
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); ax.set_aspect("equal")
    return fig, ax


def picto_bourrage(ax, c=ORANGE):
    ax.add_patch(Polygon([[2, 2], [7, 2], [8, 3], [8, 8], [3, 8], [2, 7]], closed=True, fc="white", ec=c, lw=4))
    xs = np.linspace(2.5, 7.5, 9); ys = [5 + (0.9 if i % 2 else -0.9) for i in range(9)]
    ax.plot(xs, ys, color=c, lw=4)
    ax.annotate("", xy=(9.2, 5), xytext=(7.8, 5), arrowprops=dict(arrowstyle="-|>", color=c, lw=3))


def picto_toner(ax, c=ORANGE):
    ax.add_patch(Polygon([[5, 9], [2.5, 4.5], [7.5, 4.5]], closed=True, fc=c, ec=c))
    ax.add_patch(Circle((5, 4.2), 2.5, fc=c, ec=c))
    ax.text(5, 3.8, "!", ha="center", va="center", fontsize=34, color="white", weight="bold")


def picto_papier_vide(ax, c=ORANGE):
    ax.add_patch(Rectangle((1.5, 2), 7, 2.2, fc="white", ec=c, lw=4))
    ax.add_patch(Rectangle((3, 4.2), 4, 4, fc="white", ec=c, lw=3, ls="--"))
    ax.plot([2.5, 7.5], [8.8, 3.2], color=c, lw=4)


def picto_wifi(ax, c=BLEU):
    for r, w in [(2, 1.0), (4, 1.0), (6, 1.0)]:
        ax.add_patch(Wedge((5, 2), r, 45, 135, width=w, fc=c, ec=c))
    ax.add_patch(Circle((5, 2), 0.8, fc=c))


def picto_capot(ax, c=ORANGE):
    ax.add_patch(Rectangle((1.5, 1.5), 7, 4, fc="white", ec=c, lw=4))
    ax.add_patch(Polygon([[1.5, 5.5], [8.5, 5.5], [7, 9], [3, 9]], closed=True, fc="white", ec=c, lw=4))
    ax.annotate("", xy=(5, 9.6), xytext=(5, 6.5), arrowprops=dict(arrowstyle="-|>", color=c, lw=3))


def picto_erreur(ax, c=ROUGE):
    ax.add_patch(Polygon([[5, 9.2], [0.8, 1.2], [9.2, 1.2]], closed=True, fc=c, ec=c))
    ax.text(5, 4.0, "!", ha="center", va="center", fontsize=46, color="white", weight="bold")


PICTOS = {
    "bourrage": (picto_bourrage, ORANGE),
    "toner": (picto_toner, ORANGE),
    "papier_vide": (picto_papier_vide, ORANGE),
    "wifi": (picto_wifi, BLEU),
    "capot": (picto_capot, ORANGE),
    "erreur": (picto_erreur, ROUGE),
}


def dessiner_picto(nom, chemin=None, size=3):
    f, c = PICTOS[nom]
    fig, ax = _canvas()
    fig.set_size_inches(size, size)
    f(ax, c)
    chemin = chemin or FIG / f"picto_{nom}.png"
    fig.savefig(chemin, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return chemin


def figure_panneau():
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.set_xlim(0, 20); ax.set_ylim(0, 8); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.3, 0.3), 19.4, 7.4, boxstyle="round,pad=0.1,rounding_size=0.6", fc="#2B2F36", ec="black"))
    ax.add_patch(Rectangle((1, 2.2), 8, 4.6, fc="#CFE3D4", ec="black"))
    ax.text(5, 6.2, "PX-200  Prête", ha="center", fontsize=11, family="monospace")
    for i, nom in enumerate(["bourrage", "toner", "papier_vide", "wifi", "capot", "erreur"]):
        x = 10.3 + (i % 3) * 3.1; y = 4.7 if i < 3 else 1.6
        f, c = PICTOS[nom]
        sub = fig.add_axes([0, 0, 0.1, 0.1])
        bb = ax.transData.transform([[x, y], [x + 2.2, y + 2.2]])
        inv = fig.transFigure.inverted().transform(bb)
        sub.set_position([inv[0][0], inv[0][1], inv[1][0] - inv[0][0], inv[1][1] - inv[0][1]])
        sub.set_xlim(0, 10); sub.set_ylim(0, 10); sub.axis("off")
        sub.add_patch(Rectangle((0, 0), 10, 10, fc="#3A3F47"))
        f(sub, c)
        ax.text(x + 1.1, y - 0.4, f"({i + 1})", ha="center", color="white", fontsize=9)
    for j, lab in enumerate(["OK", "Annuler", "Wi-Fi"]):
        ax.add_patch(Circle((2.2 + j * 2.8, 1.2), 0.6, fc="#555", ec="white"))
        ax.text(2.2 + j * 2.8, 0.25, lab, ha="center", color="white", fontsize=8)
    chemin = FIG / "panneau_commande.png"
    fig.savefig(chemin, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return chemin


# ============================================================================ manuel PDF
def generer_manuel():
    ss = getSampleStyleSheet()
    B = ParagraphStyle("b", parent=ss["Normal"], fontSize=10, leading=14, spaceAfter=6)
    H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor("#1F3A5F"))
    H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor("#1F3A5F"))
    CAP = ParagraphStyle("cap", parent=B, fontSize=9, textColor=colors.HexColor("#444444"), alignment=1)
    s = []
    P = lambda t, st=B: s.append(Paragraph(t, st))

    def fig(path, cap, w=4.5):
        im = Image.open(path)
        h = w * im.height / im.width
        s.append(KeepTogether([RLImage(str(path), width=w * cm, height=h * cm), Paragraph(cap, CAP), Spacer(1, 8)]))

    def table(rows, widths):
        t = Table([[Paragraph(str(c), B) for c in r] for r in rows], colWidths=[w * cm for w in widths], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2")),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        s.append(t); s.append(Spacer(1, 10))

    P("PrintNova PX-200 – Manuel d'utilisation et de dépannage", H1)
    P("<i>Document fictif créé pour un travail pratique d'IA générative. La marque PrintNova et le modèle PX-200 "
      "n'existent pas.</i>")
    P("1. Présentation", H2)
    P("La PX-200 est une imprimante laser monochrome A4 de bureau. Elle imprime jusqu'à 30 pages par minute, "
      "dispose d'un bac de 250 feuilles, d'une connexion Wi-Fi et USB, et d'un écran de contrôle avec six "
      "pictogrammes d'état. Chaque pictogramme peut être éteint, allumé fixe ou clignotant.")
    P("2. Panneau de commande", H2)
    P("Le panneau de commande comprend un écran texte, trois boutons (OK, Annuler, Wi-Fi) et six pictogrammes "
      "d'état numérotés de (1) à (6).")
    fig(figure_panneau(), "Figure 1 – Panneau de commande de la PX-200 et emplacement des pictogrammes (1) à (6).", 14)
    s.append(PageBreak())

    P("3. Signification des pictogrammes et des voyants", H2)
    P("Un voyant <b>fixe</b> indique un état ou un avertissement. Un voyant <b>clignotant</b> indique une "
      "intervention obligatoire : l'impression est suspendue jusqu'à la résolution du problème.")
    descr = [
        ("bourrage", "Figure 2 – Pictogramme (1) Bourrage papier : feuille froissée avec une flèche. "
         "Orange clignotant = papier coincé, l'impression est arrêtée."),
        ("toner", "Figure 3 – Pictogramme (2) Toner : goutte avec point d'exclamation. "
         "Orange fixe = toner bas ; orange clignotant = cartouche vide ou absente."),
        ("papier_vide", "Figure 4 – Pictogramme (3) Bac papier vide : bac barré. "
         "Orange clignotant = bac vide ou mal inséré."),
        ("wifi", "Figure 5 – Pictogramme (4) Wi-Fi : ondes bleues. "
         "Bleu fixe = connecté ; bleu clignotant = recherche du réseau ou échec de connexion."),
        ("capot", "Figure 6 – Pictogramme (5) Capot ouvert : imprimante avec capot soulevé. "
         "Orange fixe = capot avant ou arrière ouvert."),
        ("erreur", "Figure 7 – Pictogramme (6) Erreur système : triangle rouge avec point d'exclamation. "
         "Rouge clignotant = erreur interne (code E-xx affiché à l'écran)."),
    ]
    for nom, cap in descr:
        fig(dessiner_picto(nom), cap, 3.2)
    s.append(PageBreak())

    P("4. Tableau récapitulatif des voyants", H2)
    table([
        ["Pictogramme", "Couleur", "État", "Signification", "Action"],
        ["(1) Bourrage papier", "Orange", "Clignotant", "Papier coincé dans le trajet papier",
         "Voir section 5 – Résoudre un bourrage"],
        ["(2) Toner", "Orange", "Fixe", "Toner bas (moins de 10 %)", "Commander une cartouche PN-T20"],
        ["(2) Toner", "Orange", "Clignotant", "Cartouche vide ou absente", "Remplacer la cartouche (section 6)"],
        ["(3) Bac papier vide", "Orange", "Clignotant", "Bac vide ou mal inséré", "Recharger le bac, l'enfoncer jusqu'au déclic"],
        ["(4) Wi-Fi", "Bleu", "Clignotant", "Échec de connexion au réseau", "Section 7 – Wi-Fi"],
        ["(5) Capot ouvert", "Orange", "Fixe", "Capot avant ou arrière ouvert", "Refermer fermement le capot"],
        ["(6) Erreur système", "Rouge", "Clignotant", "Erreur interne E-xx", "Éteindre 30 s puis rallumer ; si persiste, contacter le SAV"],
    ], [3.2, 1.8, 2.0, 4.2, 5.0])

    P("5. Résoudre un bourrage papier (pictogramme (1) orange clignotant)", H2)
    for i, t in enumerate([
        "Ne mettez pas l'imprimante hors tension pendant l'impression : attendez l'arrêt complet des rouleaux.",
        "Ouvrez le capot avant. <b>Attention : l'unité de fusion est chaude</b> (jusqu'à 180 °C). Attendez 10 minutes.",
        "Retirez la cartouche de toner en la tirant vers vous.",
        "Retirez doucement la feuille coincée en la tirant des deux mains dans le sens du trajet papier, sans la déchirer.",
        "Vérifiez le bac papier et le capot arrière : retirez les morceaux de papier restants.",
        "Réinsérez la cartouche, refermez le capot : le pictogramme s'éteint et l'impression reprend.",
        "Si le bourrage se répète, utilisez du papier 70-90 g/m², aérez la ramette et ne dépassez pas le repère de remplissage.",
    ], 1):
        P(f"<b>Étape {i}.</b> {t}")
    P("6. Remplacer la cartouche de toner", H2)
    P("Ouvrez le capot avant, retirez l'ancienne cartouche PN-T20, secouez la nouvelle cinq fois horizontalement, "
      "retirez la bande de protection et insérez-la jusqu'au déclic. Rendement : environ 2 600 pages.")
    P("7. Problèmes de connexion Wi-Fi", H2)
    P("Si le pictogramme (4) clignote en bleu : maintenez le bouton Wi-Fi 3 secondes pour lancer le mode WPS, "
      "puis appuyez sur WPS sur votre box dans les 2 minutes. Vérifiez que le réseau est en 2,4 GHz.")
    s.append(PageBreak())
    P("8. Entretien", H2)
    P("Nettoyez la vitre et les rouleaux d'entraînement tous les 3 mois avec un chiffon non pelucheux légèrement "
      "humide. Le kit de rouleaux PN-R5 est à remplacer toutes les 50 000 pages.")
    P("9. Garantie", H2)
    P("La PX-200 est garantie <b>24 mois</b> à compter de la date d'achat figurant sur la facture. Une extension "
      "de 12 mois peut être souscrite. La garantie ne couvre pas les consommables (toner, rouleaux), les dommages "
      "dus à un papier non conforme ou à une chute. Le numéro de série (format PX200-XXXX) figure à l'arrière de "
      "l'appareil.")
    P("10. Caractéristiques techniques", H2)
    table([["Caractéristique", "Valeur"], ["Technologie", "Laser monochrome"], ["Vitesse", "30 ppm (A4)"],
           ["Résolution", "1200 × 1200 ppp"], ["Bac papier", "250 feuilles, 60-163 g/m²"],
           ["Connectivité", "USB 2.0, Wi-Fi 2,4 GHz, WPS"], ["Consommables", "Toner PN-T20, rouleaux PN-R5"]], [5, 10])
    SimpleDocTemplate(str(ICI / "manuels" / "manuel_px200.pdf"), pagesize=A4,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm).build(s)


# ============================================================================ photo de l'écran
def generer_photo():
    """Simule une photo smartphone de l'écran : pictogramme bourrage allumé, perspective, flou, bruit."""
    picto = Image.open(dessiner_picto("bourrage", FIG / "_photo_src.png", size=2.2)).convert("RGB")
    W, H = 900, 650
    img = Image.new("RGB", (W, H), (70, 62, 55))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([90, 110, 820, 560], radius=30, fill=(40, 43, 48))          # façade
    d.rectangle([150, 170, 470, 360], fill=(150, 175, 155))                            # écran LCD
    d.text((175, 200), "PX-200", fill=(20, 20, 20))
    d.text((175, 240), "Impression suspendue", fill=(20, 20, 20))
    d.text((175, 280), "Voir pictogramme", fill=(20, 20, 20))
    p = picto.resize((210, 210))
    img.paste(p, (530, 170))
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    ImageDraw.Draw(glow).ellipse([500, 140, 770, 410], fill=(120, 60, 0))
    img = Image.blend(img, Image.composite(glow, img, glow.convert("L").point(lambda v: 90 if v else 0)), 0.3)
    for j in range(3):
        ImageDraw.Draw(img).ellipse([200 + j * 110, 450, 250 + j * 110, 500], fill=(90, 90, 90))
    img = img.transform((W, H), Image.Transform.PERSPECTIVE,
                        (1.05, 0.06, -40, 0.02, 1.04, -30, 0.00006, 0.00003), Image.Resampling.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(42)
    arr = np.clip(arr + rng.normal(0, 7, arr.shape), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(ICI / "photos" / "img_px200_01.png")


# ============================================================================ registre garantie
def generer_registre():
    db = ICI / "registre_garantie.db"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE garanties (
        numero_serie TEXT PRIMARY KEY, modele TEXT NOT NULL, date_achat TEXT NOT NULL,
        duree_mois INTEGER NOT NULL, extension_mois INTEGER NOT NULL DEFAULT 0,
        revendeur TEXT, statut_produit TEXT NOT NULL)""")
    lignes = [
        ("PX200-0042", "PX-200", "2025-03-15", 24, 0, "Revendeur Casablanca Centre", "actif"),
        ("PX200-0007", "PX-200", "2023-06-02", 24, 0, "Revendeur Rabat Agdal", "actif"),
        ("PX200-0100", "PX-200", "2024-01-20", 24, 12, "Boutique en ligne", "actif"),
        ("PX200-0255", "PX-200", "2026-09-30", 24, 0, "Revendeur Marrakech", "actif"),
        ("PX200-0300", "PX-200", "2025-11-11", 24, 0, "Revendeur Tanger", "remplace"),
    ]
    con.executemany("INSERT INTO garanties VALUES (?,?,?,?,?,?,?)", lignes)
    con.commit()
    con.close()


if __name__ == "__main__":
    random.seed(0)
    generer_manuel()
    generer_photo()
    generer_registre()
    print("OK :", sorted(str(p.relative_to(ICI)) for p in ICI.rglob("*") if p.is_file() and "_figures" not in str(p)))

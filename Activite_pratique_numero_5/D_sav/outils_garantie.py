"""Outil LOCAL de l'agent garantie : consulte le registre des garanties en LECTURE SEULE."""
import json
import re
import sqlite3
from datetime import date

from langchain_core.tools import tool

from agentic_ai_tp.D_sav import config

FORMAT_SERIE = re.compile(r"^PX\d{3}-\d{4}$")


def _ajouter_mois(d: date, mois: int) -> date:
    annee, m = divmod(d.month - 1 + mois, 12)
    jours = [31, 29 if (d.year + annee) % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return date(d.year + annee, m + 1, min(d.day, jours[m]))


@tool
def consulter_garantie(numero_serie: str) -> str:
    """Vérifie la garantie d'un appareil à partir de son numéro de série (format PX200-XXXX).
    Renvoie la date d'achat, la date de fin de garantie, le statut (valide / expirée) et les jours restants."""
    numero = numero_serie.strip().upper()
    if not FORMAT_SERIE.match(numero):
        return json.dumps({"erreur": f"Numéro de série invalide : '{numero_serie}'. Format attendu : PX200-XXXX."},
                          ensure_ascii=False)
    # mode=ro : l'outil ne peut PAS modifier le registre
    con = sqlite3.connect(f"file:{config.REGISTRE_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    ligne = con.execute("SELECT * FROM garanties WHERE numero_serie = ?", (numero,)).fetchone()
    con.close()
    if ligne is None:
        return json.dumps({"numero_serie": numero, "trouve": False,
                           "message": "Numéro de série absent du registre."}, ensure_ascii=False)
    achat = date.fromisoformat(ligne["date_achat"])
    fin = _ajouter_mois(achat, ligne["duree_mois"] + ligne["extension_mois"])
    aujourd_hui = date.today()
    return json.dumps({
        "numero_serie": numero, "trouve": True, "modele": ligne["modele"],
        "date_achat": achat.isoformat(), "duree_mois": ligne["duree_mois"],
        "extension_mois": ligne["extension_mois"], "fin_garantie": fin.isoformat(),
        "statut": "valide" if aujourd_hui <= fin else "expirée",
        "jours_restants": max((fin - aujourd_hui).days, 0),
        "statut_produit": ligne["statut_produit"], "revendeur": ligne["revendeur"],
        "date_verification": aujourd_hui.isoformat(),
    }, ensure_ascii=False)

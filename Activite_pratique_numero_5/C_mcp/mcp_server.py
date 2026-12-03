"""Serveur MCP de démonstration : expose DEUX tools via le transport streamable-http.

Lancer :
    python C_mcp/mcp_server.py
Point d'accès : http://localhost:8000/mcp

Tester avec l'inspecteur officiel :
    npx @modelcontextprotocol/inspector
    -> Transport Type : Streamable HTTP   URL : http://localhost:8000/mcp   -> Connect -> Tools -> List Tools
"""
import os

from mcp.server.fastmcp import FastMCP

# host 0.0.0.0 : accessible aussi depuis un conteneur Docker (n8n) via host.docker.internal
mcp = FastMCP("demo-employes", host=os.getenv("MCP_HOST", "0.0.0.0"), port=int(os.getenv("MCP_PORT", "8000")))

# Petite « base de données » en mémoire (données fictives)
EMPLOYES = {
    "Hassan": {"poste": "Data Engineer", "departement": "Data & IA", "salaire": 18000, "anciennete": 3},
    "Salma": {"poste": "Data Scientist", "departement": "Data & IA", "salaire": 21000, "anciennete": 5},
    "Youssef": {"poste": "Développeur Backend", "departement": "IT", "salaire": 16000, "anciennete": 2},
    "Imane": {"poste": "Cheffe de projet", "departement": "PMO", "salaire": 24000, "anciennete": 8},
}


@mcp.tool()
def obtenir_info_employe(nom: str) -> dict:
    """Renvoie les informations d'un employé (poste, département, salaire mensuel en MAD, ancienneté en années).

    Args:
        nom: prénom de l'employé (ex. 'Salma').
    """
    for cle, info in EMPLOYES.items():
        if cle.lower() == nom.strip().lower():
            return {"nom": cle, **info}
    return {"erreur": f"Employé '{nom}' introuvable.", "employes_connus": list(EMPLOYES)}


@mcp.tool()
def lister_employes(departement: str = "") -> list[dict]:
    """Liste les employés, éventuellement filtrés par département (ex. 'Data & IA').

    Args:
        departement: nom du département ; vide = tous les employés.
    """
    return [{"nom": n, "poste": i["poste"], "departement": i["departement"]}
            for n, i in EMPLOYES.items()
            if not departement or i["departement"].lower() == departement.strip().lower()]


if __name__ == "__main__":
    print("Serveur MCP : http://localhost:8000/mcp  (transport streamable-http)")
    mcp.run(transport="streamable-http")

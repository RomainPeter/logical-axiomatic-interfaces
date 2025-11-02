"""
Module de Re-Diagrammation Théorématique (MRD-v1) - Stub.

Ce module est un stub (implémentation vide) de l'interface IModuleReDiagrammation.
Il respecte le contrat défini dans lia_interfaces_v25.py pour être intégré
à l'architecture LIA (v25).

Selon Ticket 1, Section 2.3 - Créer le stub du Module MRD-v1.

Une fois ce stub validé, l'implémentation complète (Phases 5a et 5b) sera
développée selon les tickets suivants du programme de travail v25.
"""

from typing import Protocol
from loguru import logger

from ..lia_interfaces_v25 import (
    IModuleReDiagrammation,
    ImpasseCertifiee,
    GesteFormel,
    TypeGesteFormel
)


class ModuleReDiagrammationStub:
    """
    Stub du Module de Re-Diagrammation Théorématique (MRD-v1).
    
    Cette classe implémente l'interface IModuleReDiagrammation avec
    une implémentation minimale (retour d'un geste par défaut).
    
    Elle sert de placeholder pour valider l'intégration avec l'architecture
    LIA avant de développer la logique complète d'imagination théorématique.
    """
    
    def generer_geste_theorique(self, impasse: ImpasseCertifiee) -> GesteFormel:
        """
        Stub de la méthode generer_geste_theorique.
        
        Actuellement, cette méthode retourne un geste par défaut (LEMME_PONT)
        avec un payload minimal. L'implémentation complète viendra dans
        les tickets suivants.
        
        Args:
            impasse: Impasse certifiée par le Levier (v4)
        
        Returns:
            Geste formel (stub - sera remplacé par l'implémentation complète)
        """
        logger.warning(
            f"[MRD-v1 STUB] Appelé avec impasse: {impasse.id_tache_source}\n"
            f"  - Diagnostic global: {impasse.diagnostic_global[:100]}...\n"
            f"  - Historique échecs: {len(impasse.historique_echecs)} entrées\n"
            f"  - Contre-exemples valides: {len(impasse.contre_exemples_valides)}"
        )
        
        # Stub: retourner un geste minimal
        # L'implémentation complète utilisera l'impasse pour générer un geste réel
        geste_stub = GesteFormel(
            type_geste=TypeGesteFormel.LEMME_PONT,
            payload="# STUB: Ce payload sera remplacé par la logique d'imagination\n"
                   "# Format attendu: code .iface ou diff de mutation",
            source_analyse_theorique="STUB: Analyse théorématique non encore implémentée. "
                                    "Cette trace viendra de la Phase 5a (imagination) "
                                    "lorsque le module sera complètement implémenté."
        )
        
        logger.info(f"[MRD-v1 STUB] Retour d'un geste stub: {geste_stub.type_geste.value}")
        
        return geste_stub


# Validation du protocole
# Vérification que ModuleReDiagrammationStub respecte bien IModuleReDiagrammation
def _valider_interface():
    """
    Fonction utilitaire pour valider que le stub respecte l'interface Protocol.
    Cette fonction peut être utilisée dans les tests.
    """
    stub = ModuleReDiagrammationStub()
    
    # Vérifier que la méthode existe avec la bonne signature
    assert hasattr(stub, 'generer_geste_theorique'), \
        "Le stub doit implémenter generer_geste_theorique"
    
    # Vérifier que c'est callable
    assert callable(getattr(stub, 'generer_geste_theorique')), \
        "generer_geste_theorique doit être callable"
    
    logger.info("[MRD-v1 STUB] Interface validée correctement")


if __name__ == "__main__":
    _valider_interface()


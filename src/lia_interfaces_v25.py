"""
Interfaces v25 - Structures de données et contrat pour le Module de Re-Diagrammation Théorématique (MRD-v1).

Ce module définit les structures de données d'entrée/sortie et l'interface Protocol
pour le MRD-v1, selon le Ticket 1 du programme de travail v25.

Le MRD-v1 implémente la Voie 2 (L'Enrichissement du Geste) en externalisant
l'imagination théorématique dans un module isolé.
"""

from typing import List, Optional, Protocol
from enum import Enum
from pydantic import BaseModel, Field


# === Structure de données d'entrée ===

class ImpasseCertifiee(BaseModel):
    """
    Structure de données d'entrée pour le MRD-v1.
    
    Capture l'échec intégral du Levier (v4) avec N=15 échecs cumulés.
    Cette structure formalise l'artefact que le MRD-v1 doit ingérer pour
    produire un Geste formel.
    
    Selon Ticket 1, Section 2.1.
    """
    
    id_tache_source: str = Field(
        ...,
        description="L'ID de l'ARO-Task qui a échoué, ex: 'iface_graph_theory_hamilton_v1'"
    )
    
    diagnostic_global: str = Field(
        ...,
        description="La 'Synthèse d'Impasse' (v19) générée, ex: [log 15:10:52]. "
                   "Meta-critique synthétisant le thème commun des échecs."
    )
    
    historique_echecs: List[str] = Field(
        ...,
        description="La liste brute des N=15 diagnostics d'échec du Superviseur. "
                   "Chaque élément est une critique textuelle d'un échec individuel."
    )
    
    contre_exemples_valides: List[str] = Field(
        default_factory=list,
        description="Tâche critique de la Voie 2. Une liste des contre-exemples formels "
                   "extraits par le Levier, ex: ['K₂,₃', 'P={a} dans G={a,b}'] "
                   "[logs 15:11:06, 15:11:23]. Les contre-exemples valides sont cruciaux "
                   "pour la génération de gestes falsifiables."
    )


# === Structure de données de sortie ===

class TypeGesteFormel(str, Enum):
    """
    Types de gestes formels que le MRD-v1 peut produire.
    
    Selon Ticket 1, Section 2.2 - Nouveau protocole.
    Ticket 2, Section 2.1 : Ajout de ABANDON_DU_GESTE pour gérer les échecs techniques.
    """
    LEMME_PONT = "LEMME_PONT"              # Création d'un lemme pont (bridging lemma)
    MUTATION_AXIOMATIQUE = "MUTATION_AXIOMATIQUE"  # Mutation de l'interface axiomatique
    ABANDON_DU_GESTE = "ABANDON_DU_GESTE"  # Abandon du geste en cas d'échec technique (parsing JSON, etc.)


class GesteFormel(BaseModel):
    """
    Structure de données de sortie pour le MRD-v1.
    
    Représente un Geste falsifiable par le Levier (v4) dans le prochain cycle (N=5).
    Ce geste est le résultat de l'imagination théorématique (Phase 5a) suivie
    de la formalisation (Phase 5b).
    
    Selon Ticket 1, Section 2.2.
    """
    
    type_geste: TypeGesteFormel = Field(
        ...,
        description="Type du geste formel. Doit contenir LEMME_PONT et MUTATION_AXIOMATIQUE."
    )
    
    payload: str = Field(
        ...,
        description="Le contenu formel : le code '.iface' du nouveau lemme ou le *diff* "
                   "de la mutation. Format textuel représentant la structure mathématique."
    )
    
    source_analyse_theorique: str = Field(
        ...,
        description="Traçabilité. Le texte de 'l'imagination' (Phase 5a) qui a justifié "
                   "ce Geste formel (Phase 5b). Cette trace permet de comprendre le "
                   "raisonnement créatif qui a mené à cette proposition."
    )


# === Interface Protocol pour le MRD-v1 ===

class IModuleReDiagrammation(Protocol):
    """
    Interface pour le Module de Re-Diagrammation Théorématique (MRD-v1).
    
    Implémente le Geste Scindé :
    - Phase 5a : Imagination théorématique (analyse de l'impasse, génération d'idées)
    - Phase 5b : Formalisation (transformation en Geste formel falsifiable)
    
    Cette interface définit le contrat que le MRD-v1 doit respecter pour
    communiquer avec l'architecture LIA (v25).
    
    Selon Ticket 1, Section 2.3.
    """
    
    def generer_geste_theorique(self, impasse: ImpasseCertifiee) -> GesteFormel:
        """
        Prend une impasse certifiée par le Levier (v4) et retourne un
        Geste formel pour le prochain cycle de falsification (N=5).
        
        Cette méthode est appelée lorsque le seuil N=15 est atteint,
        en lieu et place de l'appel direct au Consistoire SOTA.
        
        Args:
            impasse: Structure d'entrée contenant l'échec intégral du Levier,
                    incluant la synthèse d'impasse, l'historique des échecs,
                    et les contre-exemples valides extraits.
        
        Returns:
            Geste formel falsifiable, avec :
            - type_geste : LEMME_PONT ou MUTATION_AXIOMATIQUE
            - payload : Code formel (.iface ou diff)
            - source_analyse_theorique : Trace de l'imagination qui a justifié le geste
        
        Raises:
            ValueError: Si l'impasse est invalide ou ne peut pas être traitée
            RuntimeError: Si la génération du geste échoue pour des raisons techniques
        """
        ...


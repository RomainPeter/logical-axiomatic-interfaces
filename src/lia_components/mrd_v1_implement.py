"""
Module de Re-Diagrammation Théorématique (MRD-v1) - Implémentation complète.

Ce module implémente la logique complète du MRD-v1 selon le Ticket 2.
Il réalise le Geste Scindé en deux phases :
- Phase 5a : Analyse Diagrammatique (imagination contrainte par les falsifications)
- Phase 5b : Formalisation du Geste (transformation en Geste formel falsifiable)

Selon Ticket 2, Section 2 - Implémentation du Geste Scindé.
"""

import json
from typing import Optional
from loguru import logger

# Import absolu pour compatibilité (lia_interfaces_v25 est au niveau src/)
try:
    from ..lia_interfaces_v25 import (
        IModuleReDiagrammation,
        ImpasseCertifiee,
        GesteFormel,
        TypeGesteFormel
    )
except ImportError:
    # Fallback pour imports directs
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from lia_interfaces_v25 import (
        IModuleReDiagrammation,
        ImpasseCertifiee,
        GesteFormel,
        TypeGesteFormel
    )

from .consistoire import LLMClient


class MRD_v1_Implement:
    """
    Implémentation complète du Module de Re-Diagrammation Théorématique (MRD-v1).
    
    Implémente la Voie 2 (L'Enrichissement du Geste) en scindant l'invention en deux actes :
    1. Phase 5a : Analyse Diagrammatique (analyse de l'impasse contrainte par les falsifications)
    2. Phase 5b : Formalisation du Geste (génération d'un Geste formel falsifiable)
    
    Cette classe gère explicitement les échecs techniques (parsing JSON, etc.) en
    retournant un GesteFormel de type ABANDON_DU_GESTE sans lever d'exception.
    """
    
    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Initialise le MRD-v1 avec un client LLM pour l'Agent SOTA.
        
        Args:
            llm_client: Client LLM pour l'Agent SOTA (ex: meta-llama/llama-4-maverick-17b-128e-instruct sur Groq).
                       Si None, crée un client par défaut.
        """
        self.llm_client = llm_client or LLMClient()
        logger.info("[MRD-v1] Module de Re-Diagrammation Théorématique initialisé")
    
    def generer_geste_theorique(self, impasse: ImpasseCertifiee) -> GesteFormel:
        """
        Implémente le Geste Scindé (Phase 5a → Phase 5b).
        
        Prend une impasse certifiée par le Levier (v4) et retourne un
        Geste formel pour le prochain cycle de falsification (N=5).
        
        Cette méthode effectue deux appels séquentiels à l'agent SOTA :
        1. Phase 5a : Analyse Diagrammatique (imagination contrainte)
        2. Phase 5b : Formalisation du Geste (génération formelle)
        
        Args:
            impasse: Structure d'entrée contenant l'échec intégral du Levier,
                    incluant la synthèse d'impasse, l'historique des échecs,
                    et les contre-exemples valides extraits.
        
        Returns:
            Geste formel falsifiable. En cas d'échec technique (parsing JSON, etc.),
            retourne un GesteFormel de type ABANDON_DU_GESTE sans lever d'exception.
        """
        logger.info(f"[MRD-v1] Démarrage génération geste théorique pour: {impasse.id_tache_source}")
        logger.info(f"[MRD-v1] Diagnostic global: {impasse.diagnostic_global[:100]}...")
        logger.info(f"[MRD-v1] Contre-exemples valides: {len(impasse.contre_exemples_valides)}")
        
        # === Phase 5a : Analyse Diagrammatique ===
        try:
            analyse_theorique = self._phase_5a_analyse_diagrammatique(impasse)
            
            # VALIDATION CRITIQUE : Vérifier que l'analyse n'est pas vide
            if not analyse_theorique or len(analyse_theorique.strip()) == 0:
                logger.error("[MRD-v1 Phase 5a] ÉCHEC CRITIQUE : Analyse théorématique vide (0 caractères)")
                logger.error("[MRD-v1 Phase 5a] L'agent SOTA n'a pas produit d'analyse. Abandon du geste.")
                return self._creer_geste_abandon(
                    "Échec Phase 5a : Analyse théorématique vide (0 caractères). "
                    "L'agent SOTA n'a pas produit d'analyse diagrammatique. "
                    "La Phase 5b ne peut pas être exécutée sans analyse.",
                    ""
                )
            
            # Validation minimale : l'analyse doit avoir une longueur significative
            if len(analyse_theorique.strip()) < 50:
                logger.warning(f"[MRD-v1 Phase 5a] Analyse très courte ({len(analyse_theorique)} caractères) - risque d'échec Phase 5b")
            
            logger.success(f"[MRD-v1 Phase 5a] Analyse théorématique générée ({len(analyse_theorique)} caractères)")
            logger.debug(f"[MRD-v1 Phase 5a] Analyse (premiers 200 caractères): {analyse_theorique[:200]}...")
            
        except Exception as e:
            logger.error(f"[MRD-v1 Phase 5a] Échec de l'analyse diagrammatique: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return self._creer_geste_abandon(
                f"Échec Phase 5a (Analyse Diagrammatique): {e}",
                ""
            )
        
        # === Phase 5b : Formalisation du Geste ===
        try:
            geste_formel = self._phase_5b_formalisation_geste(impasse, analyse_theorique)
            logger.success(f"[MRD-v1 Phase 5b] Geste formel généré: {geste_formel.type_geste.value}")
            return geste_formel
        except json.JSONDecodeError as e:
            # Échec de parsing JSON - ne pas lever d'exception, retourner ABANDON_DU_GESTE
            logger.error(f"[MRD-v1 Phase 5b] Échec du parsing JSON: {e}")
            logger.error(f"[MRD-v1 Phase 5b] Raw response (premiers 500 caractères): {getattr(e, 'raw_response', 'N/A')[:500]}")
            return self._creer_geste_abandon(
                f"Échec Phase 5b (Parsing JSON): {e}",
                analyse_theorique
            )
        except Exception as e:
            logger.error(f"[MRD-v1 Phase 5b] Échec de la formalisation: {e}")
            return self._creer_geste_abandon(
                f"Échec Phase 5b (Formalisation): {e}",
                analyse_theorique
            )
    
    def _phase_5a_analyse_diagrammatique(self, impasse: ImpasseCertifiee) -> str:
        """
        Phase 5a : Analyse Diagrammatique.
        
        L'agent SOTA n'invente pas, il analyse. Il ingère l'échec N=15 et les
        contre-exemples du Levier (v4) pour "cartographier l'impasse".
        
        Args:
            impasse: Impasse certifiée par le Levier (v4)
        
        Returns:
            Analyse théorématique (texte structuré) identifiant l'ellipse logique
            et proposant des diagrammes/analogies structurelles.
        """
        logger.info("[MRD-v1 Phase 5a] Démarrage analyse diagrammatique")
        
        # Construire le prompt d'imagination (Prompt 1)
        prompt_5a = self._construire_prompt_5a(impasse)
        
        # Appel LLM (SOTA) - pas de force_json car on veut une analyse textuelle
        logger.debug("[MRD-v1 Phase 5a] Appel à l'agent SOTA...")
        logger.debug(f"[MRD-v1 Phase 5a] Prompt longueur: {len(prompt_5a)} caractères")
        
        try:
            analyse_raw = self.llm_client.call(prompt_5a, force_json=False, max_retries=3, retry_delay=2.0)
        except Exception as e:
            logger.error(f"[MRD-v1 Phase 5a] Erreur lors de l'appel LLM après retries: {e}")
            raise RuntimeError(f"Échec appel LLM pour Phase 5a: {e}") from e
        
        # Nettoyer et retourner
        analyse_theorique = analyse_raw.strip() if analyse_raw else ""
        
        # Log de la réponse brute pour diagnostic
        if not analyse_theorique:
            logger.error("[MRD-v1 Phase 5a] Réponse LLM vide ou None après retry")
            logger.debug(f"[MRD-v1 Phase 5a] Raw response type: {type(analyse_raw)}, value: {repr(analyse_raw[:200]) if analyse_raw else 'None'}")
            # Retourner une chaîne vide - sera géré par la validation dans generer_geste_theorique
        else:
            logger.debug(f"[MRD-v1 Phase 5a] Réponse LLM reçue ({len(analyse_theorique)} caractères)")
            logger.debug(f"[MRD-v1 Phase 5a] Analyse (premiers 300 caractères): {analyse_theorique[:300]}...")
            # Logger la réponse complète en DEBUG pour traçabilité complète
            logger.debug(f"[MRD-v1 Phase 5a] Réponse complète (pour extraction):\n{analyse_theorique}")
        
        return analyse_theorique
    
    def _phase_5b_formalisation_geste(self, impasse: ImpasseCertifiee, analyse_theorique: str) -> GesteFormel:
        """
        Phase 5b : Formalisation du Geste.
        
        L'agent SOTA utilise son "analyse" (5a) pour formaliser un Geste
        spécifiquement conçu pour neutraliser les contre-exemples identifiés.
        
        Args:
            impasse: Impasse certifiée (pour le contexte)
            analyse_theorique: Résultat de la Phase 5a
        
        Returns:
            Geste formel falsifiable (LEMME_PONT ou MUTATION_AXIOMATIQUE)
        
        Raises:
            json.JSONDecodeError: Si le parsing JSON échoue (sera géré par l'appelant)
        """
        logger.info("[MRD-v1 Phase 5b] Démarrage formalisation du geste")
        
        # Construire le prompt de formalisation (Prompt 2)
        prompt_5b = self._construire_prompt_5b(impasse, analyse_theorique)
        
        # Appel LLM (SOTA) avec force_json=True pour obtenir un GesteFormel structuré
        logger.debug("[MRD-v1 Phase 5b] Appel à l'agent SOTA (JSON requis)...")
        response_str = self.llm_client.call(prompt_5b, force_json=True)
        
        # Parser la réponse JSON en GesteFormel
        # Si le parsing échoue, l'exception JSONDecodeError sera propagée
        # et gérée dans generer_geste_theorique
        try:
            response_data = json.loads(response_str)
        except json.JSONDecodeError as e:
            # Stocker la raw_response dans l'exception pour le débogage
            e.raw_response = response_str
            raise
        
        # Construire et valider le GesteFormel
        geste = self._parser_geste_json(response_data, analyse_theorique)
        
        return geste
    
    def _construire_contexte_impasse(self, impasse: ImpasseCertifiee) -> str:
        """
        Construit la partie contexte commune aux prompts 5a et 5b.
        
        Args:
            impasse: Impasse certifiée
        
        Returns:
            Section contexte formatée
        """
        contre_exemples_str = "\n".join([
            f"  - {ce}" for ce in impasse.contre_exemples_valides
        ]) if impasse.contre_exemples_valides else "  Aucun contre-exemple formel extrait."
        
        historique_sample = chr(10).join(impasse.historique_echecs[:5])
        historique_count = len(impasse.historique_echecs) - 5
        
        return f"""CONTEXTE D'ÉCHEC:
L'architecture de falsification a échoué 15 fois sur la tâche suivante:
- ID Tâche: {impasse.id_tache_source}

SYNTHÈSE D'IMPASSE (Diagnostic Global):
{impasse.diagnostic_global}

CONTRE-EXEMPLES VALIDÉS PAR LE LEVIER (v4):
{contre_exemples_str}

HISTORIQUE DES ÉCHECS (échantillon des N=15):
{historique_sample}
[... {historique_count} autres échecs ...]"""
    
    def _construire_prompt_5a(self, impasse: ImpasseCertifiee) -> str:
        """
        Construit le Prompt d'Imagination (Prompt 1) pour la Phase 5a.
        
        Args:
            impasse: Impasse certifiée
        
        Returns:
            Prompt complet pour l'analyse diagrammatique
        """
        contexte = self._construire_contexte_impasse(impasse)
        
        # Adapter le prompt selon la présence ou absence de contre-exemples
        if impasse.contre_exemples_valides:
            instruction_contre_exemples = f"""
Les contre-exemples suivants ont été identifiés et doivent être neutralisés:
{chr(10).join([f"  - {ce}" for ce in impasse.contre_exemples_valides])}

Votre analyse doit expliquer comment chaque diagramme proposé neutralise ces contre-exemples spécifiques.
"""
        else:
            instruction_contre_exemples = """
AUCUN contre-exemple explicite n'a été extrait des diagnostics. Cependant, les diagnostics indiquent des problèmes structurels récurrents.
Votre analyse doit identifier les problèmes structurels implicites dans les diagnostics (circularité, hypothèses manquantes, ellipses logiques)
et proposer des diagrammes qui résolvent ces problèmes fondamentaux.
"""
        
        prompt = f"""Vous êtes un analyste théorématique spécialisé en analyse structurelle des impasses mathématiques.

{contexte}

=====

INSTRUCTION CRITIQUE:
N'ESSAYEZ PAS de résoudre le problème directement.
Votre tâche est de produire une *analyse structurelle* DÉTAILLÉE et SUBSTANTIELLE de l'échec.

**EXIGENCE FORMELLE : Votre réponse doit contenir AU MINIMUM 500 caractères (et idéalement 800-1500 caractères).**
Si votre analyse est trop courte, elle sera rejetée comme invalide.

{instruction_contre_exemples}

OBJECTIFS DE VOTRE ANALYSE (vous DEVEZ répondre à tous) :

1. Identifier l'ellipse logique fondamentale révélée par les échecs répétés.
   - Quelle propriété mathématique manque-t-elle ?
   - Quelle hypothèse est implicitement assumée mais non vérifiée ?
   - Quelle connexion structurelle est absente ?
   - Analysez les diagnostics pour trouver les patterns communs (circularité, conditions non vérifiées, etc.)

2. Proposer 3 à 5 'diagrammes' (au sens de Peirce) ou 'analogies structurelles' (au sens de Polya)
   qui reconfigurent l'espace du problème.
   - Chaque diagramme/analogie doit être une manière différente de conceptualiser le problème.
   - Chaque proposition doit expliquer comment elle résout les problèmes identifiés.
   - Vous pouvez proposer des généralisations, spécialisations, ou transformations conceptuelles.

3. Pour chaque diagramme/analogie, identifier:
   - Le concept mathématique central qu'il introduit ou modifie
   - Comment il résout les problèmes structurels identifiés (mécanisme spécifique)
   - Sa fécondité potentielle pour la résolution

FORMAT DE RÉPONSE:
Produisez une analyse structurée et détaillée (MINIMUM 500 caractères).
Structurez votre réponse avec des sections claires pour chaque diagramme/analogie proposé.

COMMENCEZ VOTRE RÉPONSE MAINTENANT. N'écrivez pas de préambule, commencez directement par l'analyse.
"""
        
        return prompt
    
    def _construire_prompt_5b(self, impasse: ImpasseCertifiee, analyse_theorique: str) -> str:
        """
        Construit le Prompt de Formalisation (Prompt 2) pour la Phase 5b.
        
        Args:
            impasse: Impasse certifiée (pour le contexte)
            analyse_theorique: Résultat de la Phase 5a
        
        Returns:
            Prompt complet pour la formalisation du geste
        """
        # Réutiliser le contexte (version courte pour Phase 5b)
        contre_exemples_str = ", ".join([
            f'"{ce}"' for ce in impasse.contre_exemples_valides
        ]) if impasse.contre_exemples_valides else "aucun contre-exemple spécifique"
        
        prompt = f"""Vous êtes un formalisateur de gestes théorématiques.

ANALYSE THÉORÉMATIQUE (Phase 5a):
{analyse_theorique[:2000]}{'...' if len(analyse_theorique) > 2000 else ''}

=====

CONTRE-EXEMPLES À NEUTRALISER:
{contre_exemples_str}

=====

INSTRUCTION:
En vous basant *exclusivement* sur l'analyse théorématique ci-dessus :
1. Sélectionnez le diagramme/analogie le plus fécond pour neutraliser les contre-exemples.
2. Formalisez ce diagramme en un Geste formel falsifiable.

Le Geste doit être de type:
- `LEMME_PONT` : Créez un nouveau lemme (interface mathématique) qui sert de pont
  entre les hypothèses et la conclusion. Format: code `.iface` avec requirements et guarantees.
  
- `MUTATION_AXIOMATIQUE` : Modifiez l'interface existante pour ajouter/modifier des requirements.
  Format: diff montrant les modifications (ex: `- requirement: "...", + requirement: "..."`).

CRITÈRES DU GESTE:
1. Le Geste doit être formellement falsifiable (le Levier v4 pourra le tester)
2. Le Geste doit être conçu pour invalider les contre-exemples [{contre_exemples_str}]
3. Le payload doit être syntaxiquement valide (format .iface ou diff)

FORMAT JSON REQUIS:
Répondez UNIQUEMENT avec un objet JSON valide de cette structure:
{{
  "type_geste": "LEMME_PONT" | "MUTATION_AXIOMATIQUE",
  "payload": "code formel du geste (format .iface ou diff)",
  "source_analyse_theorique": "résumé de l'analyse qui a justifié ce geste (référence à la Phase 5a)"
}}

IMPORTANT: Répondez UNIQUEMENT avec le JSON, sans texte avant ou après.
"""
        
        return prompt
    
    def _parser_geste_json(self, response_data: dict, analyse_theorique: str) -> GesteFormel:
        """
        Parse la réponse JSON du LLM en objet GesteFormel.
        
        Args:
            response_data: Dictionnaire parsé depuis la réponse JSON du LLM
            analyse_theorique: Analyse de la Phase 5a (pour source_analyse_theorique)
        
        Returns:
            GesteFormel validé
        
        Raises:
            ValueError: Si les données JSON sont invalides ou incomplètes
        """
        # Extraire les champs requis
        type_geste_str = response_data.get("type_geste", "").upper()
        
        # Valider et convertir le type_geste
        try:
            type_geste = TypeGesteFormel[type_geste_str]
        except KeyError:
            raise ValueError(
                f"Type de geste invalide: '{type_geste_str}'. "
                f"Attendu: LEMME_PONT ou MUTATION_AXIOMATIQUE"
            )
        
        # Extraire le payload
        payload = response_data.get("payload", "")
        if not payload or not payload.strip():
            raise ValueError("Le payload du geste ne peut pas être vide")
        
        # Extraire ou construire source_analyse_theorique
        source = response_data.get("source_analyse_theorique", "")
        if not source or not source.strip():
            # Si absent, utiliser un résumé de l'analyse
            source = f"Analyse Phase 5a: {analyse_theorique[:200]}..."
        
        # Construire et retourner le GesteFormel
        geste = GesteFormel(
            type_geste=type_geste,
            payload=payload.strip(),
            source_analyse_theorique=source.strip()
        )
        
        logger.debug(f"[MRD-v1] Geste parsé avec succès: {type_geste.value}")
        return geste
    
    def _creer_geste_abandon(self, raison_erreur: str, analyse_theorique: str) -> GesteFormel:
        """
        Crée un GesteFormel de type ABANDON_DU_GESTE en cas d'échec technique.
        
        Args:
            raison_erreur: Raison de l'abandon (message d'erreur)
            analyse_theorique: Analyse de la Phase 5a (si disponible) pour traçabilité
        
        Returns:
            GesteFormel de type ABANDON_DU_GESTE
        """
        source_combined = f"[ÉCHEC TECHNIQUE]\n"
        source_combined += f"Raison: {raison_erreur}\n"
        if analyse_theorique:
            source_combined += f"\nAnalyse Phase 5a (partielle):\n{analyse_theorique[:500]}..."
        
        return GesteFormel(
            type_geste=TypeGesteFormel.ABANDON_DU_GESTE,
            payload="",  # Pas de payload pour un abandon
            source_analyse_theorique=source_combined
        )


"""
Oracle Théorématique (v30) - Interprétation Dynamique des Gestes MRD-v1.

L'Oracle v30 résout l'Aporie du Mapping (v29) en utilisant un agent SOTA
pour interpréter et mapper dynamiquement les gestes théorématiques générés
par MRD-v1, en s'appuyant sur l'analyse théorématique qui a produit le geste.
"""

import json
import os
from typing import List, Optional, Dict, Any
from loguru import logger
from dotenv import load_dotenv

from ..lia_interfaces_v25 import GesteFormel
from ..lia_core.data_structures import (
    ORATache,
    ConceptMapping,
    Interface,
    ProblemDescription
)
from .consistoire import LLMClient

load_dotenv()


class ContexteDeMapping:
    """
    Contexte nécessaire pour l'interprétation théorématique d'un geste.
    
    Cette structure contient toutes les informations dont l'Oracle v30
    a besoin pour construire le mapping sémantique dynamique.
    """
    
    def __init__(
        self,
        geste_formel: GesteFormel,
        interface_generee: Interface,
        concepts_probleme: Dict[str, str],
        problem_description: Optional[str] = None
    ):
        """
        Args:
            geste_formel: Le GesteFormel produit par MRD-v1 (contient payload et source_analyse_theorique)
            interface_generee: L'Interface créée à partir du payload du geste
            concepts_probleme: Les concepts du problème d'origine (ex: {'graph_G': 'Le graphe G', ...})
            problem_description: Description textuelle du problème (optionnel, pour contexte)
        """
        self.geste_formel = geste_formel
        self.interface_generee = interface_generee
        self.concepts_probleme = concepts_probleme
        self.problem_description = problem_description


class OracleTheorematique:
    """
    Oracle Théorématique (v30) - Interprétation dynamique des gestes MRD-v1.
    
    Cet oracle utilise un agent SOTA pour interpréter et mapper les gestes
    théorématiques en s'appuyant sur l'analyse théorématique complète, plutôt
    que sur un simple embedding statique.
    
    Philosophie (v30) :
    - L'échec du mapping (Oracle v15) n'est plus une erreur fatale
    - C'est le déclencheur de l'Interprétation Théorématique
    - L'agent SOTA construit le mapping en comprenant l'intention du geste
    """
    
    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Initialise l'Oracle Théorématique (v30).
        
        Args:
            llm_client: Client LLM SOTA (ex: openai/gpt-oss-120b sur Groq).
                       Si None, crée un client par défaut.
        """
        self.llm_client = llm_client or LLMClient()
        logger.info("[Oracle v30] Oracle Théorématique initialisé (agent SOTA)")
    
    def generer_mappings_theorematiques(
        self,
        contexte: ContexteDeMapping
    ) -> List[ConceptMapping]:
        """
        Phase 2.5 (v30) : Génère les mappings théorématiques pour un geste MRD-v1.
        
        Cette méthode utilise un agent SOTA pour interpréter le geste et
        construire le mapping sémantique entre les concepts du problème
        d'origine et les requirements de l'interface générée.
        
        Args:
            contexte: Le contexte de mapping contenant geste, interface, et concepts
        
        Returns:
            Liste de ConceptMapping connectant les concepts aux requirements
        """
        logger.info("[Oracle v30] Démarrage interprétation théorématique du geste")
        
        # Construire le prompt d'interprétation
        prompt = self._construire_prompt_interpretation(contexte)
        
        logger.debug(f"[Oracle v30] Prompt longueur: {len(prompt)} caractères")
        
        try:
            # Appel à l'agent SOTA avec force_json=True pour obtenir un JSON structuré
            response_str = self.llm_client.call(prompt, force_json=True, max_retries=3, retry_delay=2.0)
            
            # Parser la réponse JSON
            mappings = self._parser_mappings_json(response_str, contexte.interface_generee)
            
            if mappings:
                logger.success(f"[Oracle v30] {len(mappings)} mapping(s) théorématique(s) généré(s)")
            else:
                logger.warning("[Oracle v30] Aucun mapping généré (réponse JSON invalide ou vide)")
            
            return mappings
            
        except Exception as e:
            logger.error(f"[Oracle v30] Erreur lors de l'interprétation théorématique: {e}")
            return []
    
    def _construire_prompt_interpretation(self, contexte: ContexteDeMapping) -> str:
        """
        Construit le prompt d'interprétation théorématique pour l'agent SOTA.
        
        Ce prompt demande à l'agent de comprendre l'intention du geste et de
        construire le mapping sémantique entre concepts et requirements.
        """
        # Extraire les informations du contexte
        analyse_theorique = contexte.geste_formel.source_analyse_theorique
        payload = contexte.geste_formel.payload
        interface = contexte.interface_generee
        concepts = contexte.concepts_probleme
        
        # Formater les requirements de l'interface
        requirements_str = "\n".join([
            f"  - {req.id}: {req.description} (type: {req.type})"
            for req in interface.requirements
        ])
        
        # Formater les concepts du problème
        concepts_str = "\n".join([
            f"  - {concept_id}: {description}"
            for concept_id, description in concepts.items()
        ])
        
        prompt = f"""Vous êtes un Oracle Théorématique (v30), un interprète spécialisé dans la compréhension des gestes mathématiques innovants.

CONTEXTE DE LA MISSION:
Un Agent-Geste (MRD-v1) a produit un Lemme-Pont en réponse à une impasse mathématique. Votre tâche n'est PAS de valider ce lemme, mais de le *connecter* à l'ontologie existante en construisant le mapping sémantique.

===== GESTE PRODUIT PAR L'AGENT-GESTE =====

Type de geste: {contexte.geste_formel.type_geste.value}

ANALYSE THÉORÉMATIQUE (Source de l'invention):
{analyse_theorique[:2000]}...

PAYLOAD DU GESTE (Interface générée):
{payload[:1500]}...

===== ONTOLOGIE DE DÉPART =====

CONCEPTS DU PROBLÈME ORIGINAL:
{concepts_str}

REQUIREMENTS DE L'INTERFACE GÉNÉRÉE:
{requirements_str}

===== VOTRE TÂCHE =====

Analysez l'Analyse Théorématique et le Lemme pour déduire comment les nouveaux concepts introduits dans l'interface se connectent aux concepts d'origine du problème.

OBJECTIFS:
1. Identifier les correspondances sémantiques entre concepts d'origine et requirements de l'interface
2. Construire des mappings avec un niveau de confiance réaliste (0.0-1.0)
3. Expliquer pourquoi chaque mapping est justifié par l'analyse théorématique

FORMAT DE RÉPONSE (JSON strict):
{{
  "mappings": [
    {{
      "concept_id": "graph_G",
      "requirement_id": "req_1",
      "confidence": 0.85,
      "justification": "Bref explication basée sur l'analyse théorématique"
    }},
    ...
  ]
}}

INSTRUCTIONS CRITIQUES:
- Produisez AU MINIMUM 1 mapping (si possible, plus)
- Les confidences doivent être réalistes (0.5-1.0 pour des mappings valides)
- Chaque mapping doit être justifié par l'analyse théorématique
- Si un concept d'origine ne peut pas être mappé, ne l'incluez pas

COMMENCEZ VOTRE RÉPONSE JSON MAINTENANT.
"""
        
        return prompt
    
    def _parser_mappings_json(
        self,
        response_str: str,
        interface: Interface
    ) -> List[ConceptMapping]:
        """
        Parse la réponse JSON de l'agent SOTA et crée les ConceptMapping.
        
        Args:
            response_str: Réponse JSON brute de l'agent SOTA
            interface: Interface pour valider les requirement_id
        
        Returns:
            Liste de ConceptMapping valides
        """
        try:
            # Nettoyer la réponse (enlever markdown code blocks si présents)
            cleaned = response_str.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            # Parser JSON
            data = json.loads(cleaned)
            
            if "mappings" not in data:
                logger.warning("[Oracle v30] Réponse JSON ne contient pas de champ 'mappings'")
                return []
            
            # Créer les ConceptMapping
            mappings = []
            requirement_ids = {req.id for req in interface.requirements}
            
            for mapping_data in data["mappings"]:
                try:
                    concept_id = mapping_data.get("concept_id")
                    requirement_id = mapping_data.get("requirement_id")
                    confidence = float(mapping_data.get("confidence", 0.5))
                    
                    # Valider que le requirement existe dans l'interface
                    if requirement_id not in requirement_ids:
                        logger.warning(f"[Oracle v30] Requirement '{requirement_id}' n'existe pas dans l'interface, ignoré")
                        continue
                    
                    # Créer le mapping
                    mapping = ConceptMapping(
                        concept_id=concept_id,
                        requirement_id=requirement_id,
                        confidence=max(0.0, min(1.0, confidence))  # Clamp entre 0 et 1
                    )
                    mappings.append(mapping)
                    
                    logger.debug(f"[Oracle v30] Mapping créé: {concept_id} -> {requirement_id} (confidence: {confidence:.2f})")
                    
                except (KeyError, ValueError, TypeError) as e:
                    logger.warning(f"[Oracle v30] Mapping invalide ignoré: {e}")
                    continue
            
            return mappings
            
        except json.JSONDecodeError as e:
            logger.error(f"[Oracle v30] Échec du parsing JSON: {e}")
            logger.debug(f"[Oracle v30] Raw response (premiers 500 caractères): {response_str[:500]}")
            return []
        except Exception as e:
            logger.error(f"[Oracle v30] Erreur lors du parsing: {e}")
            return []
    
    def mapper_ora_tache(
        self,
        tache: ORATache,
        geste_formel: GesteFormel,
        problem: ProblemDescription
    ) -> ORATache:
        """
        Méthode principale : Mappe une ORATache générée par un geste MRD-v1.
        
        Cette méthode est appelée quand l'Oracle v15 échoue à mapper un geste.
        Elle utilise l'Oracle v30 pour construire le mapping théorématique.
        
        Args:
            tache: L'ORATache à mapper (déjà créée avec l'interface du geste)
            geste_formel: Le GesteFormel qui a généré cette tâche
            problem: Le problème d'origine (pour les concepts)
        
        Returns:
            L'ORATache avec les concept_mappings remplis (ou vide si échec)
        """
        logger.info(f"[Oracle v30] Mapping théorématique pour tâche '{tache.interface.interface_id}'")
        
        # Préparer le contexte
        concepts = problem.concepts or {}
        contexte = ContexteDeMapping(
            geste_formel=geste_formel,
            interface_generee=tache.interface,
            concepts_probleme=concepts,
            problem_description=problem.description
        )
        
        # Générer les mappings théorématiques
        mappings = self.generer_mappings_theorematiques(contexte)
        
        # Mettre à jour la tâche
        tache.concept_mappings = mappings
        
        if mappings:
            # Recalculer le confidence_score basé sur les mappings
            avg_confidence = sum(m.confidence for m in mappings) / len(mappings) if mappings else 0.0
            tache.confidence_score = avg_confidence
            logger.success(f"[Oracle v30] Tâche mappée avec {len(mappings)} mapping(s) (score moyen: {avg_confidence:.2f})")
        else:
            logger.error("[Oracle v30] Échec : Aucun mapping généré")
        
        return tache


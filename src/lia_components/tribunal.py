"""
Tribunal for sub-goal decomposition and proof management.

This module implements the Tribunal that decomposes an ORA task into proof
sub-goals and coordinates their processing by the Proof Workshop.
"""

import time
import sys
import re
import hashlib
from collections import deque
from typing import List, Dict, Set, Optional, Tuple, Any
from loguru import logger
from tqdm import tqdm


class MetaGesteDeclenche(Exception):
    """Escalation signal: immediately interrupts corollarial processing."""
    def __init__(self, geste_ora: 'GesteORA') -> None:
        super().__init__("Méta-geste déclenché")
        self.geste_ora = geste_ora

from ..lia_core.data_structures import (
    ORATache, SubObjectif, ProofResult, TribunalResult,
    GuaranteeNature, SubObjectifStatus,
    StatusFeedback, ActionRecursive, Diagnostic,
    RapportEchecSystemique, StatutEchecSystemique, GesteORA, TypeGesteORA,
    Interface, ResultatExecutionORA,
)
from .llm_tactics import AtelierDePreuve
from .supervisor import Superviseur
import json
from pathlib import Path
from src.lia_core.small_headers import line_gesture, line_lever
ORANGE = 208
RESET = "\033[0m"
def _bullet_orange(msg: str) -> str:
    return f"\033[38;5;{ORANGE}m⬢⬢⬢{RESET} {msg}"

# v18 (legacy per-SO) kept for backward compat but superseded by v20 below
MAX_ECHECS_RECURSIFS_PAR_SO = 10

# v20: Cumulative failure policy (task-level)
TRIBUNAL_CUMULATIVE_FAILURE_THRESHOLD = 15
REFUTATION_BUDGET_GESTURE = 5


class Tribunal:
    """Tribunal pour la décomposition et la gestion des preuves."""
    
    def __init__(self, atlas, max_budget_seconds: float = 300.0, max_retries: int = 2, 
                 atelier: Optional[AtelierDePreuve] = None, 
                 consistoire = None, mrd_module: Optional[Any] = None):
        """
        Initialise le Tribunal avec les paramètres de budget et de retry.
        
        Args:
            atlas: AtlasLoader complet pour navigation inter-interfaces
            max_budget_seconds: Budget temps maximum par problème
            max_retries: Nombre maximum de tentatives par sous-objectif
            atelier: Atelier de Preuve (si None, crée un par défaut)
            consistoire: Consistoire pour la méta-récursivité (v5) - DÉPRÉCIÉ, utiliser mrd_module
            mrd_module: Module de Re-Diagrammation Théorématique (MRD-v1) - NOUVEAU (v25)
        """
        self.atlas = atlas
        self.max_budget_seconds = max_budget_seconds
        self.max_retries = max_retries
        self.atelier = atelier or AtelierDePreuve()
        self.superviseur = Superviseur()
        
        # v25 : Migration du Consistoire vers MRD-v1
        if mrd_module is not None:
            self.mrd_module = mrd_module
            self.consistoire = None  # Désactiver le Consistoire si MRD-v1 est fourni
            logger.info("Tribunal initialisé avec MRD-v1 (v25)")
        elif consistoire is not None:
            self.mrd_module = None
            self.consistoire = consistoire  # Rétrocompatibilité v5
            logger.warning("Tribunal utilise Consistoire (v5) - Migration vers MRD-v1 recommandée (v25)")
        else:
            self.mrd_module = None
            self.consistoire = None
            logger.warning("Tribunal initialisé sans module de méta-récursivité (MRD-v1 ou Consistoire)")
        
        # Cache global du contexte de preuves à l'échelle de l'Atlas
        # Clé: "iface_id::gar_id" -> SubObjectifStatus
        self.contexte_theorique: Dict[str, SubObjectifStatus] = {}
        self._state_path = Path("logs/lia_state.json")
        # Compteur de reformulations par SO (pour éviter les boucles infinies)
        # Clé: guarantee_id -> nombre de reformulations
        self._reformulation_count: Dict[str, int] = {}
        # Flag pour signaler qu'un REMAPPER_INTERFACE est nécessaire
        self._need_remapping = False
        # v20: Compteur cumulatif d'échecs récursifs au niveau de la tâche
        self._cumulative_failure_count: int = 0
        
        # NOUVEL ÉTAT (v5): Compteur pour la faillite systémique
        self.compteur_echecs_recursifs: Dict[str, int] = {}
        self.historique_critiques: Dict[str, List[Dict[str, Any]]] = {}
        
        logger.info(
            f"Tribunal initialisé (budget max: {max_budget_seconds}s, retries max: {max_retries}, "
            f"mrd_module: {'oui' if self.mrd_module else 'non'}, "
            f"consistoire: {'oui' if self.consistoire else 'non'})"
        )

    def _analyser_impasse(self, affirmation_cible: str, historique_critiques: List[Dict[str, Any]]) -> str:
        """
        v19: Synthétiseur d'Impasse.
        Analyse N échecs pour identifier le thème commun et formuler une méta-critique.
        Utilise le client LLM du Consistoire ou MRD-v1 s'il est disponible.
        """
        try:
            # v25 : Priorité au MRD-v1, fallback au Consistoire pour rétrocompatibilité
            if self.mrd_module and hasattr(self.mrd_module, 'llm_client'):
                llm_client = self.mrd_module.llm_client
            elif self.consistoire and hasattr(self.consistoire, 'llm_client'):
                llm_client = self.consistoire.llm_client
            else:
                return "Meta-analysis unavailable (no SOTA client)."
            
            lignes = []
            for i, entry in enumerate(historique_critiques):
                try:
                    critique = entry.get('critique') if isinstance(entry, dict) else str(entry)
                except Exception:
                    critique = str(entry)
                lignes.append(f"- Attempt {i+1}: {critique}")
            critiques_str = "\n".join(lignes)
            prompt = (
                "CONTEXT: You are a meta-mathematician (Research Director).\n"
                "PROBLEM: My 'Lever' agent failed multiple times to prove the target statement:\n"
                f"\"{affirmation_cible}\"\n\n"
                "Here are the Supervisor critiques for each failed attempt:\n"
                f"{critiques_str}\n\n"
                "MISSION: Do NOT attempt the proof. Synthesize the common failure theme in ONE sentence,"
                " identifying the structural reason of the impasse (parity/confusion/missing dependency/etc.)."
            )
            meta = llm_client.call(prompt, force_json=False)
            return meta.strip() if isinstance(meta, str) and meta.strip() else "Meta-analysis produced empty output."
        except Exception as e:
            logger.error(f"[Synthétiseur v19] Échec de l'analyse d'impasse: {e}")
            return "Meta-analysis failed due to LLM error."

    def _extraire_contre_exemples(self, historique_critiques: List[Dict[str, Any]]) -> List[str]:
        """
        v25: Extrait les contre-exemples valides depuis l'historique des critiques du Levier (v4).
        
        Les contre-exemples sont extraits des diagnostics ECHOU_FATAL qui contiennent
        des mentions explicites de contre-exemples dans la critique.
        
        Cette méthode utilise un cache basé sur le hash de l'historique pour éviter
        de réextraire les mêmes contre-exemples plusieurs fois.
        
        Args:
            historique_critiques: Liste des diagnostics d'échec du Superviseur
        
        Returns:
            Liste des contre-exemples valides extraits (ex: ["K₂,₃", "P={a} dans G={a,b}"])
        """
        # Créer un hash de l'historique pour le cache
        historique_str = json.dumps(historique_critiques, sort_keys=True, default=str)
        historique_hash = hashlib.md5(historique_str.encode()).hexdigest()
        
        # Vérifier le cache (stored in instance)
        if not hasattr(self, '_cache_contre_exemples'):
            self._cache_contre_exemples: Dict[str, List[str]] = {}
        
        if historique_hash in self._cache_contre_exemples:
            logger.debug(f"[Tribunal v25] Cache hit pour extraction contre-exemples (hash: {historique_hash[:8]}...)")
            return self._cache_contre_exemples[historique_hash]
        
        # Extraction non-cachée
        logger.debug(f"[Tribunal v25] Extraction contre-exemples (hash: {historique_hash[:8]}...)")
        contre_exemples = []
        
        for entry in historique_critiques:
            if isinstance(entry, dict):
                status = entry.get('status', '')
                critique = entry.get('critique', '')
                
                # Chercher les contre-exemples dans TOUS les diagnostics (pas seulement ECHOU_FATAL)
                # Car certains contre-exemples peuvent être mentionnés dans ECHOU_RECURSIF
                if critique:
                    # Patterns pour extraire les contre-exemples
                    patterns = [
                        r'K[_\s]*(\d+)[,×]\s*(\d+)',  # K₂,₃, K_2,3, K 2×3
                        r'graphe\s+(?:[^,\.]+(?:,\s*|et\s+))*(?:K[_\s]*\d+[,×]\s*\d+|[^,\.]+isolé)',  # Graphes avec descriptions
                        r'P\s*=\s*\{[^}]+\}',  # P={a}, P={a,b}
                        r'contre[-\s]?exemple[:\s]+([^,\.]+)',  # "contre-exemple: ..."
                        r'(?:graphe|graph)\s+(?:avec|à)\s+(?:[^,\.]+(?:composante|sommet)[^,\.]+)',  # Graphes avec sommet isolé
                        r'circularité',  # Mention de circularité comme contre-exemple conceptuel
                        r'δ\(G\)\s*≥\s*\|G\|/2',  # Condition de degré minimal comme contre-exemple implicite
                    ]
                    
                    for pattern in patterns:
                        matches = re.finditer(pattern, critique, re.IGNORECASE)
                        for match in matches:
                            contre_ex = match.group(0).strip()
                            if contre_ex and contre_ex not in contre_exemples:
                                # Nettoyer et formater
                                contre_ex = re.sub(r'\s+', ' ', contre_ex)  # Normaliser espaces
                                contre_exemples.append(contre_ex)
                    
                    # Si aucun pattern ne matche mais que la critique mentionne explicitement un problème structurel
                    # Extraire des phrases clés comme "circularité", "condition non vérifiée", etc.
                    if not contre_exemples and status in ('ECHOU_FATAL', 'ECHOU_RECURSIF'):
                        # Extraire des mentions de problèmes structurels
                        structural_patterns = [
                            r'(?:circularité|circular|circularité)',
                            r'(?:condition|hypothèse|propriété)\s+(?:manquante|non vérifiée|absente)',
                            r'(?:ellipse|omission)\s+(?:logique|structurelle)',
                        ]
                        for pattern in structural_patterns:
                            if re.search(pattern, critique, re.IGNORECASE):
                                # Extraire la phrase complète contenant le pattern
                                sentences = re.split(r'[\.!?]\s+', critique)
                                for sentence in sentences:
                                    if re.search(pattern, sentence, re.IGNORECASE):
                                        contre_ex = sentence[:200].strip()  # Limiter la longueur
                                        if contre_ex and contre_ex not in contre_exemples:
                                            contre_exemples.append(contre_ex)
                                        break
                                break
        
        if not contre_exemples:
            logger.debug("[Tribunal v25] Aucun contre-exemple explicite extrait des diagnostics")
        
        # Mettre en cache
        self._cache_contre_exemples[historique_hash] = contre_exemples
        logger.debug(f"[Tribunal v25] {len(contre_exemples)} contre-exemples extraits et mis en cache")
        
        return contre_exemples
    
    def _declencher_escalade_cumulee(self, oratache: ORATache, current_iface_id: str, so_description: str, fallback_so_id: str) -> None:
        """
        v25: Déclenche l'escalade méta lorsque le coût cumulé atteint le seuil.
        
        Utilise le MRD-v1 (Module de Re-Diagrammation Théorématique) si disponible,
        sinon fallback sur le Consistoire (v5) pour rétrocompatibilité.
        """
        logger.critical(
            f"[Tribunal v25] Failure threshold reached for task (count={self._cumulative_failure_count}, threshold={self._task_failure_threshold})."
        )
        
        # Construire un historique global aplati
        global_hist: List[Dict[str, Any]] = []
        for entries in self.historique_critiques.values():
            global_hist.extend(entries)
        meta_critique_global = self._analyser_impasse(so_description, global_hist)
        logger.critical(f"[Synthétiseur v25] DIAGNOSTIC GLOBAL: {meta_critique_global}")
        
        # === v25 : Utilisation du MRD-v1 ===
        if self.mrd_module:
            logger.info("[Tribunal v25] Utilisation du MRD-v1 pour génération du geste théorique")
            
            # Vérifier le budget temps avant d'appeler le MRD-v1
            elapsed_time = time.time() - getattr(self, '_task_start_time', time.time())
            remaining_budget = self.max_budget_seconds - elapsed_time
            
            if remaining_budget < 30.0:  # Minimum 30s nécessaire pour MRD-v1 (Phase 5a + 5b)
                logger.warning(
                    f"[Tribunal v25] Budget temps insuffisant pour MRD-v1 "
                    f"(restant: {remaining_budget:.1f}s, minimum requis: 30s). "
                    f"Abandon du geste."
                )
                from ..lia_core.data_structures import TypeGesteORA, GesteORA
                raise MetaGesteDeclenche(GesteORA(
                    type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                    message_strategique=f"Budget temps insuffisant: {remaining_budget:.1f}s restant (minimum 30s requis pour MRD-v1)"
                ))
            
            logger.info(f"[Tribunal v25] Budget temps: {remaining_budget:.1f}s restant (suffisant pour MRD-v1)")
            
            # Construire l'objet ImpasseCertifiee
            start_extraction = time.time()
            contre_exemples_valides = self._extraire_contre_exemples(global_hist)
            extraction_duration = time.time() - start_extraction
            logger.info(f"[Tribunal v25] Contre-exemples extraits: {len(contre_exemples_valides)} en {extraction_duration:.2f}s - {contre_exemples_valides}")
            
            # Convertir l'historique en liste de strings (format requis par ImpasseCertifiee)
            historique_echecs_str = []
            for entry in global_hist:
                if isinstance(entry, dict):
                    critique = entry.get('critique', '')
                    status = entry.get('status', '')
                    historique_echecs_str.append(f"{status}: {critique}")
                else:
                    historique_echecs_str.append(str(entry))
            
            try:
                from ..lia_interfaces_v25 import ImpasseCertifiee, TypeGesteFormel
                from ..lia_core.data_structures import GesteORA, TypeGesteORA
                
                impasse_certifiee = ImpasseCertifiee(
                    id_tache_source=oratache.interface.interface_id,
                    diagnostic_global=meta_critique_global,
                    historique_echecs=historique_echecs_str,
                    contre_exemples_valides=contre_exemples_valides
                )
                
                # Appel du MRD-v1
                geste_formel = self.mrd_module.generer_geste_theorique(impasse_certifiee)
                
                # Gestion de l'output
                if geste_formel.type_geste == TypeGesteFormel.ABANDON_DU_GESTE:
                    logger.error(f"[Tribunal v25] MRD-v1 a abandonné le Geste: {geste_formel.source_analyse_theorique[:200]}...")
                    raise MetaGesteDeclenche(
                        GesteORA(
                            type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                            message_strategique=f"MRD-v1: {geste_formel.source_analyse_theorique[:500]}"
                        )
                    )
                
                # Convertir GesteFormel en GesteORA pour compatibilité avec l'architecture existante
                logger.success(f"[Tribunal v25] MRD-v1 a généré un geste: {geste_formel.type_geste.value}")
                geste_ora = self._convertir_geste_formel_en_geste_ora(geste_formel, oratache)
                
            except ImportError:
                logger.error("[Tribunal v25] Import de lia_interfaces_v25 échoué - fallback sur Consistoire")
                geste_ora = self._escalade_via_consistoire(oratache, fallback_so_id, meta_critique_global, global_hist)
            except Exception as e:
                logger.error(f"[Tribunal v25] Erreur lors de l'appel au MRD-v1: {e}")
                import traceback
                logger.error(traceback.format_exc())
                geste_ora = self._escalade_via_consistoire(oratache, fallback_so_id, meta_critique_global, global_hist)
        
        # === Fallback : Consistoire (v5) pour rétrocompatibilité ===
        else:
            logger.warning("[Tribunal v25] Utilisation du Consistoire (v5) - Migration vers MRD-v1 recommandée")
            geste_ora = self._escalade_via_consistoire(oratache, fallback_so_id, meta_critique_global, global_hist)
        
        # Vérifier si le geste a été abandonné
        if geste_ora.type_geste == TypeGesteORA.ABANDON_DU_GESTE:
            logger.error(f"[Tribunal v25] Geste abandonné: {geste_ora.message_strategique}")
            raise MetaGesteDeclenche(geste_ora)
        
        # Afficher le geste généré
        try:
            tqdm.write("")
            tqdm.write(line_gesture(use_color=True))
            tqdm.write("")
        except Exception:
            pass
        
        raise MetaGesteDeclenche(geste_ora)
    
    def _escalade_via_consistoire(self, oratache: ORATache, fallback_so_id: str, 
                                  meta_critique_global: str, global_hist: List[Dict[str, Any]]) -> GesteORA:
        """
        Fallback vers le Consistoire (v5) pour rétrocompatibilité.
        """
        if not self.consistoire:
            raise MetaGesteDeclenche(
                GesteORA(type_geste=TypeGesteORA.ABANDON_DU_GESTE, message_strategique="Consistoire indisponible et MRD-v1 non configuré")
            )
        
        is_gesture_task = getattr(oratache, 'gesture_level', None) is not None
        type_cert = "GESTURE_FAILURE" if is_gesture_task else "SYSTEMIC_FAILURE"
        rapport_echec = RapportEchecSystemique(
            ora_tache_id=oratache.interface.interface_id,
            problematic_so_id=fallback_so_id,
            statut_echec=StatutEchecSystemique.STERILITE_RECURSIVE,
            critique_finale=meta_critique_global,
            historique_echecs=global_hist,
            type_certificat=type_cert,
            gesture_level=getattr(oratache, 'gesture_level', None),
            gesture_id=getattr(oratache.interface, 'interface_id', None) if is_gesture_task else None,
        )
        return self.consistoire.generer_geste_theorique(rapport_echec)
    
    def _parser_payload_interface(self, payload: str) -> Optional[Interface]:
        """
        v25: Parse le payload d'un GesteFormel pour extraire/créer une Interface.
        
        Le payload peut être dans plusieurs formats :
        - Format .iface (texte structuré)
        - Format JSON (structure Interface)
        - Format diff (pour MUTATION_AXIOMATIQUE - non implémenté pour l'instant)
        
        Args:
            payload: Payload du GesteFormel
        
        Returns:
            Interface parsée, ou None si le parsing échoue
        """
        from ..lia_core.data_structures import Interface, Requirement, Guarantee, GuaranteeNature
        
        if not payload or not payload.strip():
            logger.error("[Tribunal v25] Payload vide, impossible de parser")
            return None
        
        payload = payload.strip()
        
        # Tentative 1 : Parser comme JSON
        try:
            payload_json = json.loads(payload)
            if isinstance(payload_json, dict) and 'interface_id' in payload_json:
                # Format JSON structuré
                return self._parser_interface_json(payload_json)
            elif isinstance(payload_json, dict) and 'nouvelle_interface' in payload_json:
                # Format avec nouvelle_interface imbriquée
                return self._parser_interface_json(payload_json['nouvelle_interface'])
        except json.JSONDecodeError:
            pass  # Ce n'est pas du JSON, continuer avec le parsing textuel
        
        # Tentative 2 : Parser comme format .iface (textuel)
        try:
            return self._parser_interface_text(payload)
        except Exception as e:
            logger.error(f"[Tribunal v25] Échec parsing format .iface: {e}")
        
        # Si tout échoue, logger l'échec
        logger.error(f"[Tribunal v25] Impossible de parser le payload. Format non reconnu.")
        logger.debug(f"[Tribunal v25] Payload (premiers 500 caractères): {payload[:500]}")
        return None
    
    def _parser_interface_json(self, data: Dict[str, Any]) -> Interface:
        """Parse une Interface depuis un dictionnaire JSON."""
        from ..lia_core.data_structures import Interface, Requirement, Guarantee, GuaranteeNature
        
        requirements = []
        for req_data in data.get('requirements', []):
            req = Requirement(
                id=req_data.get('id', f"req_{len(requirements)}"),
                description=req_data.get('description', ''),
                type=req_data.get('type', 'Object'),
                dependencies=req_data.get('dependencies'),
                cite=req_data.get('cite')
            )
            requirements.append(req)
        
        guarantees = []
        for gar_data in data.get('guarantees', []):
            gar = Guarantee(
                id=gar_data.get('id', f"gar_{len(guarantees)}"),
                description=gar_data.get('description', ''),
                type=gar_data.get('type', 'Lemma'),
                dependencies=gar_data.get('dependencies'),
                cite=gar_data.get('cite'),
                guarantee_nature=GuaranteeNature(gar_data.get('guarantee_nature', 'PROPOSITIONAL'))
            )
            guarantees.append(gar)
        
        return Interface(
            interface_id=data.get('interface_id', f"iface_mrd_{int(time.time())}"),
            description=data.get('description', 'Interface générée par MRD-v1'),
            requirements=requirements,
            guarantees=guarantees
        )
    
    def _parser_interface_text(self, payload: str) -> Interface:
        """
        Parse une Interface depuis un format .iface textuel.
        
        Format attendu (exemple) :
        ```
        interface iface_lemme_bridge_v1 {
            description: "Lemme pont pour connexité et hamiltonicité"
            requirements: [
                { id: "req1", description: "G est 2-connexe", type: "axiomatic" }
            ]
            guarantees: [
                { id: "gar1", description: "G est hamiltonien", type: "propositional" }
            ]
        }
        ```
        """
        from ..lia_core.data_structures import Interface, Requirement, Guarantee, GuaranteeNature
        
        # Extraire l'interface_id
        interface_id_match = re.search(r'interface\s+(\w+)', payload, re.IGNORECASE)
        interface_id = interface_id_match.group(1) if interface_id_match else f"iface_mrd_{int(time.time())}"
        
        # Extraire la description
        desc_match = re.search(r'description\s*:\s*["\']([^"\']+)["\']', payload, re.IGNORECASE)
        description = desc_match.group(1) if desc_match else "Interface générée par MRD-v1"
        
        # Extraire les requirements
        requirements = []
        req_block_match = re.search(r'requirements\s*:\s*\[(.*?)\]', payload, re.DOTALL | re.IGNORECASE)
        if req_block_match:
            req_block = req_block_match.group(1)
            # Parser chaque requirement
            req_matches = re.finditer(r'\{[^}]*id\s*:\s*["\']?(\w+)["\']?\s*,\s*description\s*:\s*["\']([^"\']+)["\']', req_block, re.IGNORECASE)
            for idx, match in enumerate(req_matches):
                req_id = match.group(1)
                req_desc = match.group(2)
                req = Requirement(
                    id=req_id,
                    description=req_desc,
                    type="Object",  # Par défaut
                    dependencies=None
                )
                requirements.append(req)
        
        # Extraire les guarantees
        guarantees = []
        gar_block_match = re.search(r'guarantees\s*:\s*\[(.*?)\]', payload, re.DOTALL | re.IGNORECASE)
        if gar_block_match:
            gar_block = gar_block_match.group(1)
            # Parser chaque guarantee
            gar_matches = re.finditer(r'\{[^}]*id\s*:\s*["\']?(\w+)["\']?\s*,\s*description\s*:\s*["\']([^"\']+)["\']', gar_block, re.IGNORECASE)
            for idx, match in enumerate(gar_matches):
                gar_id = match.group(1)
                gar_desc = match.group(2)
                gar = Guarantee(
                    id=gar_id,
                    description=gar_desc,
                    type="Lemma",  # Par défaut
                    dependencies=None,
                    guarantee_nature=GuaranteeNature.PROPOSITIONAL
                )
                guarantees.append(gar)
        
        return Interface(
            interface_id=interface_id,
            description=description,
            requirements=requirements,
            guarantees=guarantees
        )
    
    def _convertir_geste_formel_en_geste_ora(self, geste_formel: Any, oratache: ORATache) -> GesteORA:
        """
        v25: Convertit un GesteFormel (MRD-v1) en GesteORA pour compatibilité avec l'architecture existante.
        
        Cette méthode parse le payload du GesteFormel et crée les structures nécessaires
        (nouvelle interface, nouvelle ORA-Tâche) pour intégration dans l'Atlas.
        
        Implémentation complète : Parse le payload et crée l'Interface/ORATache automatiquement.
        """
        try:
            from ..lia_interfaces_v25 import TypeGesteFormel
        except ImportError:
            TypeGesteFormel = None
        
        logger.info(f"[Tribunal v25] Conversion GesteFormel ({geste_formel.type_geste.value}) → GesteORA")
        
        # Mapping des types
        type_mapping = {
            "LEMME_PONT": TypeGesteORA.LEMME_PONT,
            "MUTATION_AXIOMATIQUE": TypeGesteORA.MUTATION_AXIOMATIQUE,
            "ABANDON_DU_GESTE": TypeGesteORA.ABANDON_DU_GESTE,
        }
        
        type_geste_str = geste_formel.type_geste.value if hasattr(geste_formel.type_geste, 'value') else str(geste_formel.type_geste)
        type_geste_ora = type_mapping.get(type_geste_str, TypeGesteORA.ABANDON_DU_GESTE)
        
        # Si ABANDON_DU_GESTE, retourner directement
        if type_geste_ora == TypeGesteORA.ABANDON_DU_GESTE:
            return GesteORA(
                type_geste=type_geste_ora,
                message_strategique=f"[MRD-v1] Abandon: {geste_formel.source_analyse_theorique[:500]}"
            )
        
        # Parser le payload pour créer une Interface
        nouvelle_interface = None
        nouvelle_ora_tache = None
        
        if geste_formel.type_geste.value in ("LEMME_PONT", "MUTATION_AXIOMATIQUE"):
            logger.info("[Tribunal v25] Parsing du payload pour créer Interface/ORATache...")
            nouvelle_interface = self._parser_payload_interface(geste_formel.payload)
            
            if nouvelle_interface:
                # Ajouter l'interface à l'Atlas
                try:
                    self.atlas.add_interface(nouvelle_interface)
                    logger.success(f"[Tribunal v25] Interface '{nouvelle_interface.interface_id}' ajoutée à l'Atlas")
                except Exception as e:
                    logger.error(f"[Tribunal v25] Erreur lors de l'ajout à l'Atlas: {e}")
                    # Continuer quand même avec l'interface parsée
                
                # Créer la nouvelle ORA-Tâche
                nouvelle_ora_tache = ORATache(
                    interface=nouvelle_interface,
                    concept_mappings=oratache.concept_mappings.copy() if oratache.concept_mappings else [],
                    confidence_score=0.7  # Confiance moyenne pour un geste théorématique
                )
                logger.success(f"[Tribunal v25] ORATache créée pour '{nouvelle_interface.interface_id}'")
            else:
                logger.error("[Tribunal v25] Échec du parsing du payload - Interface non créée")
                logger.warning("[Tribunal v25] Fallback vers GesteORA minimal (payload dans message_strategique)")
        
        # Créer le GesteORA
        if nouvelle_interface and nouvelle_ora_tache:
            geste_ora = GesteORA(
                type_geste=type_geste_ora,
                message_strategique=f"[MRD-v1] {geste_formel.source_analyse_theorique[:500]}...",
                nouvelle_interface=nouvelle_interface,
                nouvelle_ora_tache=nouvelle_ora_tache,
                geste_formel_source=geste_formel  # v30: Stocker le GesteFormel pour l'Oracle Théorématique
            )
            logger.success("[Tribunal v25] Conversion réussie : Interface et ORATache créées")
        else:
            # Fallback : GesteORA minimal avec payload dans message_strategique
            geste_ora = GesteORA(
                type_geste=type_geste_ora,
                message_strategique=(
                    f"[MRD-v1] {geste_formel.source_analyse_theorique[:500]}...\n\n"
                    f"Payload (non parsé):\n{geste_formel.payload[:1000]}..."
                )
            )
            logger.warning(
                "[Tribunal v25] Conversion partielle : Le payload n'a pas pu être parsé. "
                "Le geste est transmis mais nécessitera un parsing manuel."
            )
        
        return geste_ora

    def needs_remapping(self) -> bool:
        """
        Indique si un remapping d'interface est nécessaire suite à un diagnostic REMAPPER_INTERFACE.
        
        Returns:
            True si l'Oracle doit revoir le mapping de la dernière interface traitée
        """
        return self._need_remapping
    
    def reset_remapping_flag(self):
        """Réinitialise le flag de remapping après traitement."""
        self._need_remapping = False
    
    def reset_reformulation_counters(self):
        """Réinitialise les compteurs de reformulation (utile entre cycles)."""
        self._reformulation_count.clear()
        logger.debug("Compteurs de reformulation réinitialisés")

    # === Persistance simple du contexte ===
    def load_state(self) -> Dict[str, any]:
        try:
            if self._state_path.exists():
                with open(self._state_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                ctx = data.get('contexte_theorique', {})
                # Convert to SubObjectifStatus
                self.contexte_theorique = {k: SubObjectifStatus(v) for k, v in ctx.items()}
                logger.info(f"Theoretical context loaded: {len(self.contexte_theorique)} items")
                return data
        except Exception as e:
            logger.warning(f"Chargement état tribunal impossible: {e}")
        return {}

    def save_state(self, extra: Optional[Dict[str, any]] = None) -> None:
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            state = {
                'contexte_theorique': {k: v.value for k, v in self.contexte_theorique.items()}
            }
            if extra:
                state.update(extra)
            with open(self._state_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Sauvegarde état tribunal impossible: {e}")
    
    def execute_ora_tache(self, oratache: ORATache, budget: Optional[float] = None) -> ResultatExecutionORA:
        """
        Exécute une ORA-Tâche avec gestion de la méta-récursivité (v5).
        
        This method handles the meta-loop: if the Consistoire provides a new Gesture,
        it replaces the current task and returns it.
        
        Args:
            oratache: ORA-Tâche à exécuter
            budget: Budget temps pour cette tâche (si None, utilise max_budget_seconds)
            
        Returns:
            True si l'ORA-Tâche a réussi, False sinon
        """
        if budget is None:
            budget = self.max_budget_seconds
        
        max_iterations_meta = 3  # Limite de méta-itérations pour éviter les boucles infinies
        iteration = 0
        current_tache = oratache
        
        while iteration < max_iterations_meta:
            iteration += 1
            
            # Réinitialiser les flags de méta-geste
            self._meta_geste_declenche = False
            self._geste_ora_en_attente = None
            
            # Réinitialiser les compteurs d'échecs pour cette nouvelle tentative
            if iteration > 1:
                logger.info(f"[Tribunal v5] Méta-itération {iteration}: traitement de la nouvelle ORA-Tâche")
                self.compteur_echecs_recursifs.clear()
                self.historique_critiques.clear()
            
            # Traiter l'ORA-Tâche
            logger.info(f"[Tribunal v5] Début du traitement de l'ORA-Tâche (itération {iteration}/{max_iterations_meta})")
            try:
                result = self.traiter_ora_tache(current_tache)
                logger.info(f"[Tribunal v5] Traitement terminé. Succès: {result.overall_success}")
            except MetaGesteDeclenche as mg:
                geste_ora = mg.geste_ora
                logger.success(f"[Tribunal v9] Méta-geste intercepté: {geste_ora.type_geste}")
                # Mettre à jour l'Atlas si fourni
                if geste_ora.nouvelle_interface:
                    try:
                        self.atlas.add_interface(geste_ora.nouvelle_interface)
                    except Exception:
                        try:
                            self.atlas.interfaces[geste_ora.nouvelle_interface.interface_id] = geste_ora.nouvelle_interface
                        except Exception:
                            pass
                    logger.info(f"[Atlas] Interface {geste_ora.nouvelle_interface.interface_id} added.")
                return ResultatExecutionORA(
                    succes_final=False,
                    message=f"ARO Gesture {geste_ora.type_geste} generated and transmitted",
                    geste_genere=geste_ora,
                )
            except Exception as e:
                logger.error(f"[Tribunal v5] Error during processing: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return ResultatExecutionORA(succes_final=False, message=f"Execution error: {e}")
            
            # Vérifier si un méta-geste a été déclenché
            if hasattr(self, '_meta_geste_declenche') and self._meta_geste_declenche:
                if hasattr(self, '_geste_ora_en_attente') and self._geste_ora_en_attente:
                    geste_ora = self._geste_ora_en_attente
                    # Transmission directe à la boucle principale via contrat v7
                    logger.success(f"[Tribunal v7] ARO Gesture received: {geste_ora.type_geste}")
                    # Mettre à jour l'Atlas si une interface est fournie
                    if geste_ora.nouvelle_interface:
                        try:
                            self.atlas.add_interface(geste_ora.nouvelle_interface)  # si disponible
                        except Exception:
                            # fallback si atlas n'a pas add_interface mais expose .interfaces
                            try:
                                self.atlas.interfaces[geste_ora.nouvelle_interface.interface_id] = geste_ora.nouvelle_interface
                            except Exception:
                                pass
                        logger.info(f"[Atlas] Interface {geste_ora.nouvelle_interface.interface_id} added.")
                    return ResultatExecutionORA(
                        succes_final=False,
                        message=f"ARO Gesture {geste_ora.type_geste} generated and transmitted",
                        geste_genere=geste_ora,
                    )
                else:
                    logger.warning("[Tribunal v7] Meta-gesture triggered but no ARO gesture available")
                    return ResultatExecutionORA(succes_final=False, message="Meta-gesture without available artefact")
            
            # Si succès global, retourner True
            if result.overall_success:
                return ResultatExecutionORA(succes_final=True, message="ORA-Tâche validée.")
            
            # Si échec et pas de méta-geste, retourner False
            return ResultatExecutionORA(succes_final=False, message="Échec sans méta-geste")
        
        logger.error(f"[Tribunal v5] Limite de méta-itérations atteinte ({max_iterations_meta})")
        return ResultatExecutionORA(succes_final=False, message="Limite de méta-itérations atteinte")
    
    def _create_all_sub_objectifs(self, interface: Interface) -> List[SubObjectif]:
        """
        Crée tous les sous-objectifs pour une interface.
        Alias pour _decomposer_en_sous_objectifs pour compatibilité avec le briefing.
        
        Args:
            interface: Interface pour laquelle créer les sous-objectifs
            
        Returns:
            List of created sub-goals
        """
        # Créer une ORA-Tâche temporaire pour utiliser _decomposer_en_sous_objectifs
        temp_ora = ORATache(
            interface=interface,
            concept_mappings=[],
            confidence_score=0.0
        )
        return self._decomposer_en_sous_objectifs(temp_ora)
    
    def _handle_geste_ora(self, geste: GesteORA, oratache_originale: ORATache) -> Optional[ORATache]:
        """
        Met à jour l'architecture en fonction du Geste ARO du Consistoire.
        
        Args:
            geste: Geste ARO fourni par le Consistoire
            oratache_originale: ORA-Tâche originale (pour préserver les mappings)
            
        Returns:
            Nouvelle ORA-Tâche à exécuter, ou None si le geste a été abandonné
        """
        if geste.type_geste == TypeGesteORA.ABANDON_DU_GESTE:
            logger.warning(f"[Consistoire] Geste abandonné. Raison: {geste.message_strategique}")
            return None
        
        if geste.nouvelle_interface:
            logger.success(f"[Consistoire] ARO Gesture: Created interface '{geste.nouvelle_interface.interface_id}'")
            # L'interface a déjà été ajoutée à l'Atlas par le Consistoire
            logger.info(f"[Atlas] L'Atlas contient maintenant {len(self.atlas.interfaces)} interfaces.")
        
        if geste.nouvelle_ora_tache:
            logger.success(f"[Consistoire] ARO Gesture: Injecting new ARO-Task '{geste.nouvelle_ora_tache.interface.interface_id}'")
            
            # Utiliser la nouvelle ORA-Tâche fournie par le Consistoire
            # Essayer de préserver les mappings originaux si possible
            if oratache_originale.concept_mappings and not geste.nouvelle_ora_tache.concept_mappings:
                # Si la nouvelle tâche n'a pas de mappings, utiliser ceux de l'originale
                # (cela dépendra de la compatibilité, mais c'est une heuristique)
                logger.info("[Tribunal v5] Preserving original mappings for the new ARO-Task")
                geste.nouvelle_ora_tache.concept_mappings = oratache_originale.concept_mappings
            
            return geste.nouvelle_ora_tache
        
        # Si on a seulement une nouvelle interface mais pas de nouvelle ORA-Tâche,
        # créer une ORA-Tâche à partir de la nouvelle interface
        if geste.nouvelle_interface:
            logger.info(f"[Tribunal v5] Creating an ARO-Task from the new interface")
            nouvelle_ora = ORATache(
                interface=geste.nouvelle_interface,
                concept_mappings=oratache_originale.concept_mappings.copy() if oratache_originale.concept_mappings else [],
                confidence_score=0.7  # Confiance moyenne pour un geste théorématique
            )
            return nouvelle_ora
        
        return None
    
    def traiter_ora_tache(self, oratache: ORATache) -> TribunalResult:
        """
        Processes an ARO task in two distinct phases to resolve dependency paralysis.
        
        Phase 3a: Instanciation Axiomatique (validation des mappings Oracle)
        Phase 3b: Preuve Propositionnelle (appels LLM pour les théorèmes)
        
        Cette méthode peut déclencher un méta-geste (v5) si un échec systémique est détecté.
        
        Args:
            oratache: ARO task to process
            
        Returns:
            Résultat global du traitement
        """
        tqdm.write(f"\n[Tribunal] Processing interface {oratache.interface.interface_id}")
        
        # Réinitialiser les compteurs pour ce nouveau traitement
        self.reset_remapping_flag()
        # Note: On ne reset pas les compteurs de reformulation car ils sont utiles dans le même cycle
        
        # Réinitialiser les flags de méta-geste
        self._meta_geste_declenche = False
        self._geste_ora_en_attente = None
        
        start_time = time.time()
        
        # v20: reset cumulative counter at task start
        self._cumulative_failure_count = 0
        # v22: compute dynamic threshold per task (initial vs gesture levels)
        if getattr(oratache, 'gesture_level', None) is None:
            self._task_failure_threshold = TRIBUNAL_CUMULATIVE_FAILURE_THRESHOLD
        else:
            self._task_failure_threshold = REFUTATION_BUDGET_GESTURE
        logger.info(f"[Tribunal v22] Task failure threshold set to {self._task_failure_threshold} (gesture_level={getattr(oratache, 'gesture_level', None)})")
        # Création de tous les sous-objectifs
        all_subobjectifs = self._decomposer_en_sous_objectifs(oratache)
        tqdm.write(f"[Tribunal] Created {len(all_subobjectifs)} sub-goals")
        
        # === PHASE 3a : INSTANCIATION AXIOMATIQUE ===
        tqdm.write(_bullet_orange("PHASE 3a: AXIOMATIC INSTANTIATION"))
        
        # Séparer Axiomes et Propositions
        axiomatic_sos = {}
        propositional_sos = {}
        
        for so in all_subobjectifs:
            guarantee = self._get_guarantee_by_id(oratache.interface, so.guarantee_id)
            if guarantee.guarantee_nature == GuaranteeNature.AXIOMATIC:
                axiomatic_sos[so.guarantee_id] = so
            else:
                propositional_sos[so.guarantee_id] = so
        
        tqdm.write(f"Axiomatic: {len(axiomatic_sos)}, Propositional: {len(propositional_sos)}")
        
        # Traiter les Axiomes (SANS LLM)
        axiomatic_success = self._traiter_axiomes(oratache, axiomatic_sos)
        
        if not axiomatic_success:
            tqdm.write("Critical failure: Axiomatic instantiation impossible")
            return self._create_failed_result(oratache, all_subobjectifs, start_time, "Échec instanciation axiomatique")
        
        tqdm.write("Phase 3a successful: All axioms instantiated")
        
        # === PHASE 3b : PREUVE PROPOSITIONNELLE ===
        # En-tête compact LEVER au début des tests de propositions
        try:
            tqdm.write("")
            tqdm.write(line_lever(use_color=True))
            tqdm.write("")
        except Exception:
            pass
        tqdm.write(_bullet_orange("PHASE 3b: PROPOSITIONAL PROOF"))
        
        # Traiter les Propositions (AVEC LLM)
        propositional_results = self._traiter_propositions(oratache, propositional_sos, axiomatic_sos)
        tqdm.write(f"Propositional processing done: {len(propositional_results)} results")
        
        # Calcul des métriques finales
        total_time_spent = time.time() - start_time
        all_results = list(axiomatic_sos.values()) + propositional_results
        success_count = sum(1 for so in all_results if so.status == SubObjectifStatus.SUCCEEDED)
        success_rate = success_count / len(all_results) if all_results else 0.0
        
        # Détermination du succès global
        overall_success = self._determiner_succes_global_v3(all_results, axiomatic_sos, propositional_sos)
        
        logger.info(f"Traitement terminé: {success_count}/{len(all_results)} succès, "
                   f"taux: {success_rate:.2%}, temps: {total_time_spent:.2f}s")
        
        return TribunalResult(
            oratache=oratache,
            subobjectifs=all_subobjectifs,
            proof_results=[],  # Les résultats sont maintenant dans les SubObjectif
            overall_success=overall_success,
            total_time_spent=total_time_spent,
            success_rate=success_rate
        )
    
    def _decomposer_en_sous_objectifs(self, oratache: ORATache) -> List[SubObjectif]:
        """
        Decomposes an ARO task into proof sub-goals.
        
        Args:
            oratache: ARO task to decompose
            
        Returns:
            Liste des sous-objectifs créés
        """
        interface = oratache.interface
        subobjectifs = []
        
        # Calcul du budget par guarantee (proportionnel à la complexité)
        total_complexity = self._calculer_complexite_totale(interface)
        budget_per_unit = self.max_budget_seconds / total_complexity if total_complexity > 0 else 10.0
        
        logger.debug(f"Budget par unité de complexité: {budget_per_unit:.2f}s")
        
        for guarantee in interface.guarantees:
            # Calcul de la complexité de cette guarantee
            complexity = self._calculer_complexite_guarantee(guarantee)
            budget_seconds = max(5.0, complexity * budget_per_unit)  # Minimum 5 secondes
            
            # Détermination de la priorité
            priority = self._determiner_priorite(guarantee)
            
            # Création du sous-objectif
            subobjectif = SubObjectif(
                guarantee_id=guarantee.id,
                description=guarantee.description,
                budget_seconds=budget_seconds,
                dependencies=guarantee.dependencies or [],
                priority=priority,
                guarantee_nature=guarantee.guarantee_nature
            )
            
            subobjectifs.append(subobjectif)
            logger.debug(f"Sous-objectif créé: {guarantee.id} (budget: {budget_seconds:.1f}s, "
                        f"priorité: {priority}, complexité: {complexity})")
        
        # Tri par priorité (1 = plus haute priorité)
        subobjectifs.sort(key=lambda x: x.priority)
        
        return subobjectifs
    
    def _get_guarantee_by_id(self, interface, guarantee_id: str):
        """Récupère une guarantee par son ID."""
        for guarantee in interface.guarantees:
            if guarantee.id == guarantee_id:
                return guarantee
        raise ValueError(f"Guarantee non trouvée: {guarantee_id}")
    
    def _traiter_axiomes(self, oratache: ORATache, axiomatic_sos: Dict[str, SubObjectif]) -> bool:
        """
        Phase 3a: Traite les axiomes en validant les mappings Oracle.
        
        Args:
            oratache: ARO task containing mappings
            axiomatic_sos: Dictionnaire des sous-objectifs axiomatiques
            
        Returns:
            True si tous les axiomes sont instanciés avec succès
        """
        # Logs minimisés pour ne pas masquer les barres
        
        # Créer un mapping des guarantee_id vers les mappings Oracle
        # CORRECTION: L'Oracle mappe vers les requirements, pas les guarantees
        oracle_mappings = {mapping.requirement_id: mapping for mapping in oratache.concept_mappings}
        logger.debug(f"Mappings Oracle disponibles: {list(oracle_mappings.keys())}")
        
        all_success = True
        
        for guarantee_id, so in axiomatic_sos.items():
            logger.debug(f"Traitement de l'axiome {guarantee_id}...")
            
            # CORRECTION: Pour les axiomes, on accepte s'il y a un mapping vers n'importe quel requirement
            # car les axiomes définissent les objets de base requis par l'interface
            mapping_trouve = len(oracle_mappings) > 0  # Au moins un mapping Oracle
            
            if mapping_trouve:
                # Utiliser le premier mapping disponible comme preuve d'instanciation
                first_mapping = list(oracle_mappings.values())[0]
                so.status = SubObjectifStatus.SUCCEEDED
                so.resultat = f"Instancié par mapping Oracle: {first_mapping.concept_id} -> {first_mapping.requirement_id} (confiance: {first_mapping.confidence:.3f})"
                logger.success(f"  [AXIOME] {guarantee_id}: Instancié")
            else:
                # Si l'Oracle n'a fourni aucun mapping, l'interface est inutilisable
                so.status = SubObjectifStatus.FAILED
                so.resultat = "Échec de l'instanciation: Aucun mapping Oracle fourni"
                logger.error(f"  [AXIOME] {guarantee_id}: Aucun mapping Oracle")
                all_success = False
        
        logger.info(f"Résultat instanciation axiomatique: {'SUCCÈS' if all_success else 'ÉCHEC'}")
        return all_success
    
    def _creer_so_correctif(self, so_original: SubObjectif, diagnostic: Diagnostic, 
                           oratache: ORATache) -> Optional[SubObjectif]:
        """
        Crée un Sous-Objectif correctif basé sur la critique du Superviseur.
        
        Args:
            so_original: Le SO qui a échoué
            diagnostic: Le Diagnostic du Superviseur contenant la critique
            oratache: The ARO task used to access the interface
            
        Returns:
            Un nouveau SubObjectif reformulé, ou None si la reformulation n'est pas possible
        """
        guarantee_id = so_original.guarantee_id
        
        # Extraire l'ID de base (sans suffixe _reform si présent)
        guarantee_base_id = guarantee_id.split("_reform")[0]
        
        # Trouver la guarantee originale dans l'interface
        guarantee = None
        for g in oratache.interface.guarantees:
            if g.id == guarantee_base_id:
                guarantee = g
                break
        
        if not guarantee:
            logger.error(f"Guarantee {guarantee_id} non trouvée pour reformulation")
            return None
        
        # Extraire les indices de la critique pour reformuler
        critique = diagnostic.critique
        description_base = guarantee.description
        
        # Reformulation: améliorer la description avec les indices de la critique
        # On préfixe la critique pour guider l'Atelier
        # Mise en valeur orange de la section "Correction suggérée"
        correction_header = f"\033[38;5;208m[Correction suggérée par l'audit: {critique[:300]}]\033[0m"
        description_corrective = (
            f"{description_base}\n\n"
            f"{correction_header}\n"
            f"Note: La preuve précédente avait des faiblesses. Veillez à exploiter toutes les dépendances mentionnées."
        )
        
        # Créer le nouveau SO avec budget légèrement augmenté (plus de temps pour corriger)
        reform_count = self._reformulation_count.get(guarantee_base_id, 0) + 1
        so_correctif = SubObjectif(
            guarantee_id=guarantee_base_id + f"_reform{reform_count}",  # ID unique avec numéro
            description=description_corrective,
            budget_seconds=so_original.budget_seconds * 1.2,  # 20% de budget supplémentaire
            dependencies=so_original.dependencies.copy(),
            priority=so_original.priority + 1,  # Priorité légèrement augmentée
            status=SubObjectifStatus.PENDING,
            guarantee_nature=so_original.guarantee_nature,
        )
        
        logger.info(
            f"🔄 SO correctif créé pour {guarantee_base_id} "
            f"(réformulation #{reform_count}): "
            f"{description_corrective[:100]}..."
        )
        
        return so_correctif
    
    def _traiter_propositions(self, oratache: ORATache, propositional_sos: Dict[str, SubObjectif], 
                           axiomatic_sos: Dict[str, SubObjectif]) -> List[SubObjectif]:
        """
        Phase 3b: Traite les propositions en utilisant le LLM.
        
        Args:
            oratache: Original ARO task
            propositional_sos: Dictionnaire des sous-objectifs propositionnels
            axiomatic_sos: Dictionnaire des sous-objectifs axiomatiques (déjà instanciés)
            
        Returns:
            Liste des sous-objectifs propositionnels traités
        """
        # Créer la liste des sous-objectifs à traiter (file dynamique)
        pending_sos = deque(propositional_sos.values())
        
        # Trier par priorité
        pending_sos = deque(sorted(pending_sos, key=lambda so: so.priority))
        
        successful_guarantees = set()
        
        # Ajouter tous les axiomes comme "satisfaits"
        for so in axiomatic_sos.values():
            if so.status == SubObjectifStatus.SUCCEEDED:
                successful_guarantees.add(so.guarantee_id)
        
        current_iface_id = oratache.interface.interface_id
        
        # Initialiser la barre de progression
        initial_count = len(propositional_sos)
        processed_count = 0
        successful_count = 0
        failed_count = 0
        
        progress_bar = tqdm(
            total=initial_count,
            desc="Sous-objectifs propositionnels",
            unit="SO",
            position=1,
            leave=True,
            file=sys.stdout,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] Succes:{postfix[0]} Echecs:{postfix[1]}',
            postfix=[0, 0],
            dynamic_ncols=True
        )
        
        while pending_sos:
            # Trouver le premier sous-objectif dont les dépendances sont satisfaites
            next_so = None
            for _ in range(len(pending_sos)):
                so = pending_sos.popleft()
                if self._deps_satisfaites_panoptique(oratache, so, successful_guarantees, current_iface_id, pending_sos):
                    next_so = so
                    break
                else:
                    # Remet en fin de file si dépendances non satisfaites
                    pending_sos.append(so)
            
            if next_so is None:
                # Aucun sous-objectif ne peut être traité
                tqdm.write("⚠️  No sub-goal can be processed (unsatisfied dependencies)")
                # Marquer tous les restants comme échoués
                while pending_sos:
                    so = pending_sos.popleft()
                    so.status = SubObjectifStatus.FAILED
                    so.resultat = "Dépendances non satisfaites"
                    failed_count += 1
                    processed_count += 1
                    progress_bar.update(1)
                    progress_bar.postfix[1] = failed_count
                break
            
            progress_bar.set_description(f"SO: {next_so.guarantee_id[:40]}")
            # Ne pas utiliser logger.info ici pour ne pas perturber la barre
            # tqdm.write sera utilisé pour les messages importants
            
            # Nouvelle chaîne: produire PreuveTentative puis auditer
            try:
                # v14 Axe 1: utiliser la génération structurée de PreuveTentative (avec affirmation_cible)
                preuve = self.atelier.tenter_preuve(next_so)
                diagnostic = self.superviseur.auditer(preuve)
                if diagnostic.status == StatusFeedback.VALIDE:
                    next_so.status = SubObjectifStatus.SUCCEEDED
                    next_so.resultat = f"[VALIDE] {diagnostic.critique}"
                    successful_guarantees.add(next_so.guarantee_id)
                    gid = self._global_id(current_iface_id, next_so.guarantee_id)
                    self.contexte_theorique[gid] = SubObjectifStatus.SUCCEEDED
                    successful_count += 1
                    processed_count += 1
                    progress_bar.update(1)
                    progress_bar.postfix[0] = successful_count
                    progress_bar.postfix[1] = failed_count
                    # tqdm.write supprime automatiquement la barre avant d'écrire
                elif diagnostic.status in (StatusFeedback.ECHOU_FATAL, StatusFeedback.ECHOU_RECURSIF):
                    # Harmoniser tout échec en mode récursif avec cumul global
                    base_id = next_so.guarantee_id.split("_reform")[0]
                    so_global_id = self._global_id(current_iface_id, base_id)

                    self.compteur_echecs_recursifs.setdefault(so_global_id, 0)
                    self.compteur_echecs_recursifs[so_global_id] += 1

                    self.historique_critiques.setdefault(so_global_id, [])
                    self.historique_critiques[so_global_id].append(diagnostic.to_dict())

                    nature = "FATAL" if diagnostic.status == StatusFeedback.ECHOU_FATAL else "RÉCURSIF"
                    logger.warning(
                        f"[Audit v4] Échec {nature} SO {so_global_id}: {diagnostic.critique} "
                        f"(Tentative {self.compteur_echecs_recursifs[so_global_id]})"
                    )

                    self._cumulative_failure_count += 1
                    logger.info(
                        f"[Tribunal v22] Cumulative failures: {self._cumulative_failure_count}/{self._task_failure_threshold}"
                    )

                    if self._cumulative_failure_count >= self._task_failure_threshold:
                        fallback_so = self._global_id(current_iface_id, next_so.guarantee_id)
                        self._declencher_escalade_cumulee(oratache, current_iface_id, next_so.description, fallback_so)

                    if diagnostic.action_suggeree == ActionRecursive.REMAPPER_INTERFACE:
                        self._need_remapping = True
                        next_so.status = SubObjectifStatus.FAILED
                        next_so.resultat = f"[REMAPPER_INTERFACE] {diagnostic.critique}"
                        failed_count += 1
                        logger.warning(
                            f"🔄 REMAPPER_INTERFACE: Signalé pour {next_so.guarantee_id}. "
                            f"L'Oracle doit revoir le mapping pour l'interface {oratache.interface.interface_id}"
                        )
                        processed_count += 1
                        progress_bar.update(1)
                        progress_bar.postfix[0] = successful_count
                        progress_bar.postfix[1] = failed_count
                        continue

                    if diagnostic.action_suggeree == ActionRecursive.REFORMULER_SO:
                        reform_count = self._reformulation_count.get(base_id, 0)
                        self._reformulation_count[base_id] = reform_count + 1
                        so_correctif = self._creer_so_correctif(next_so, diagnostic, oratache)
                        if so_correctif:
                            pending_sos.appendleft(so_correctif)
                            if processed_count < progress_bar.total:
                                progress_bar.total = max(progress_bar.total, initial_count + reform_count + 1)
                            next_so.status = SubObjectifStatus.PENDING
                            next_so.resultat = f"[EN REFORMULATION {reform_count + 1}] {diagnostic.critique}"
                            continue
                        else:
                            logger.error(f"Impossible de créer SO correctif pour {next_so.guarantee_id}")
                            next_so.status = SubObjectifStatus.FAILED
                            next_so.resultat = f"[ÉCHEC - CRÉATION REFORMULATION] {diagnostic.critique}"
                            failed_count += 1
                            processed_count += 1
                            progress_bar.update(1)
                            progress_bar.postfix[0] = successful_count
                            progress_bar.postfix[1] = failed_count
                            continue

                    # Cas générique : réessayer le même SO
                    next_so.status = SubObjectifStatus.PENDING
                    next_so.resultat = f"[RETRY] {diagnostic.critique}"
                    pending_sos.appendleft(next_so)
                    continue
                else:
                    # Statut inconnu, traiter comme échec
                    next_so.status = SubObjectifStatus.FAILED
                    next_so.resultat = f"[STATUT INCONNU] {diagnostic.critique}"
                    failed_count += 1
                    logger.error(f"❓ Statut diagnostic inconnu pour {next_so.guarantee_id}: {diagnostic.status}")
                    processed_count += 1
                    progress_bar.update(1)
                    progress_bar.postfix[0] = successful_count
                    progress_bar.postfix[1] = failed_count
            except MetaGesteDeclenche:
                # Laisser l'escalade méta interrompre immédiatement le flux (géré au niveau supérieur)
                raise
            except Exception as e:
                next_so.status = SubObjectifStatus.FAILED
                next_so.resultat = f"Erreur chaîne d'audit: {e}"
                failed_count += 1
                logger.error(f"Erreur pendant l'audit: {e}")
                processed_count += 1
                progress_bar.update(1)
                progress_bar.postfix[0] = successful_count
                progress_bar.postfix[1] = failed_count
        
        progress_bar.close()
        
        return list(propositional_sos.values())
    
    def _dependencies_satisfied_v3(self, subobjectif: SubObjectif, successful_guarantees: Set[str]) -> bool:
        """
        Vérifie si toutes les dépendances d'un sous-objectif sont satisfaites.
        
        Args:
            subobjectif: Sous-objectif à vérifier
            successful_guarantees: Set des guarantees déjà prouvées
            
        Returns:
            True si toutes les dépendances sont satisfaites
        """
        logger.debug(f"Vérification dépendances pour {subobjectif.guarantee_id}: {subobjectif.dependencies}")
        
        if not subobjectif.dependencies:
            logger.debug(f"Aucune dépendance pour {subobjectif.guarantee_id}")
            return True
        
        for dep_id in subobjectif.dependencies:
            if dep_id not in successful_guarantees:
                logger.debug(f"Dépendance {dep_id} non satisfaite pour {subobjectif.guarantee_id}")
                return False
        
        logger.debug(f"Toutes les dépendances satisfaites pour {subobjectif.guarantee_id}")
        return True
    
    def _create_failed_result(self, oratache: ORATache, subobjectifs: List[SubObjectif], 
                            start_time: float, error_message: str) -> TribunalResult:
        """Crée un résultat d'échec."""
        total_time_spent = time.time() - start_time
        
        return TribunalResult(
            oratache=oratache,
            subobjectifs=subobjectifs,
            proof_results=[],
            overall_success=False,
            total_time_spent=total_time_spent,
            success_rate=0.0
        )
    
    def _determiner_succes_global_v3(self, all_results: List[SubObjectif], 
                                   axiomatic_sos: Dict[str, SubObjectif], 
                                   propositional_sos: Dict[str, SubObjectif]) -> bool:
        """
        Détermine si le traitement global est un succès (version refonte v3).
        
        Args:
            all_results: Tous les sous-objectifs traités
            axiomatic_sos: Sous-objectifs axiomatiques
            propositional_sos: Sous-objectifs propositionnels
            
        Returns:
            True si le traitement global est considéré comme un succès
        """
        if not all_results:
            return False
        
        # Critère 1: Tous les axiomes doivent réussir (critique)
        axiomatic_success_count = sum(1 for so in axiomatic_sos.values() 
                                    if so.status == SubObjectifStatus.SUCCEEDED)
        if axiomatic_success_count < len(axiomatic_sos):
            logger.warning("Échec: Tous les axiomes n'ont pas été instanciés")
            return False
        
        # Critère 2: Au moins 30% des propositions doivent réussir (seuil réaliste)
        propositional_success_count = sum(1 for so in propositional_sos.values() 
                                        if so.status == SubObjectifStatus.SUCCEEDED)
        if len(propositional_sos) > 0:
            propositional_success_rate = propositional_success_count / len(propositional_sos)
            if propositional_success_rate < 0.3:
                logger.warning(f"Échec: Taux de succès propositionnel trop faible ({propositional_success_rate:.2%})")
                return False
        
        logger.success("Succès global: Axiomes instanciés + Propositions prouvées")
        return True
    
    def _calculer_complexite_totale(self, interface) -> float:
        """
        Calcule la complexité totale d'une interface.
        
        Args:
            interface: Interface dont calculer la complexité
            
        Returns:
            Complexité totale
        """
        total_complexity = 0.0
        
        for guarantee in interface.guarantees:
            complexity = self._calculer_complexite_guarantee(guarantee)
            total_complexity += complexity
        
        return total_complexity
    
    def _calculer_complexite_guarantee(self, guarantee) -> float:
        """
        Calcule la complexité d'une guarantee basée sur son type et ses dépendances.
        
        Args:
            guarantee: Guarantee dont calculer la complexité
            
        Returns:
            Complexité de la guarantee
        """
        # Complexité de base selon le type
        type_complexity = {
            "Definition": 1.0,
            "Lemma": 2.0,
            "Theorem": 3.0,
            "Corollary": 2.5,
            "Conjecture": 4.0,
            "Method": 2.5,
            "Methodology": 3.0,
            "Technique": 2.0,
            "Algorithm": 3.5,
            "ProblemClass": 2.0,
            "Application": 2.5,
            "Principle": 3.0,
            "Duality": 2.5,
            "Object": 1.0,
            "Set": 1.0,
            "Function": 2.0,
            "Relation": 1.5,
            "Axiom": 1.0,
            "Framework": 2.0,
            "Metric": 1.5,
            "Property": 1.5
        }
        
        base_complexity = type_complexity.get(guarantee.type, 2.0)
        
        # Ajout de complexité pour les dépendances
        dependency_bonus = len(guarantee.dependencies or []) * 0.5
        
        # Ajout de complexité pour la longueur de la description
        description_length = len(guarantee.description)
        length_bonus = min(2.0, description_length / 100.0)
        
        return base_complexity + dependency_bonus + length_bonus
    
    def _determiner_priorite(self, guarantee) -> int:
        """
        Détermine la priorité d'une guarantee.
        
        Args:
            guarantee: Guarantee dont déterminer la priorité
            
        Returns:
            Priorité (1 = plus haute)
        """
        # Priorité basée sur le type
        priority_map = {
            "Definition": 1,  # Les définitions sont prioritaires
            "Axiom": 1,
            "Object": 1,
            "Set": 1,
            "Property": 2,
            "Relation": 2,
            "Function": 2,
            "Metric": 2,
            "Lemma": 3,
            "Method": 3,
            "Technique": 3,
            "Theorem": 4,
            "Corollary": 4,
            "Methodology": 4,
            "Algorithm": 4,
            "Application": 5,
            "ProblemClass": 5,
            "Principle": 5,
            "Duality": 5,
            "Framework": 5,
            "Conjecture": 6  # Les conjectures sont moins prioritaires
        }
        
        return priority_map.get(guarantee.type, 3)

    # === Nouvelles méthodes Panoptiques ===
    def _global_id(self, interface_id: str, guarantee_id: str) -> str:
        return f"{interface_id}::{guarantee_id}"

    def _parse_dep(self, dep_id: str, current_interface_id: str) -> Tuple[str, str]:
        if "::" in dep_id:
            parts = dep_id.split("::", 1)
            return parts[0], parts[1]
        return current_interface_id, dep_id

    def _get_guarantee(self, interface_id: str, guarantee_id: str) -> Optional[Any]:
        """Retourne None si l'interface ou la guarantee n'existe pas (résilient)."""
        try:
            iface = self.atlas.get_interface_by_id(interface_id)
        except Exception:
            return None
        if not iface or not getattr(iface, 'guarantees', None):
            return None
        for gar in iface.guarantees:
            if gar.id == guarantee_id:
                return gar
        return None

    def _deps_satisfaites_panoptique(
        self,
        oratache: ORATache,
        subobjectif: SubObjectif,
        successful_guarantees: Set[str],
        current_interface_id: str,
        pending_sos: deque,
    ) -> bool:
        """Vérifie et résout les dépendances à l'échelle de l'Atlas.

        Peut injecter des SO externes pour des garanties propositionnelles non encore prouvées.
        """
        deps = subobjectif.dependencies or []
        if not deps:
            return True

        for dep_id in deps:
            iface_dep, gar_dep = self._parse_dep(dep_id, current_interface_id)
            gid = self._global_id(iface_dep, gar_dep)

            # 1) Cache global
            if gid in self.contexte_theorique:
                if self.contexte_theorique[gid] == SubObjectifStatus.SUCCEEDED:
                    continue
                else:
                    logger.debug(f"Dépendance {gid} connue comme échouée")
                    return False

            # 2) Succès local dans l'interface courante
            if iface_dep == current_interface_id and gar_dep in successful_guarantees:
                continue

            # 3) Interroger l'Atlas
            guarantee = self._get_guarantee(iface_dep, gar_dep)
            if guarantee is None:
                logger.error(f"[Tribunal v10] Dépendance INTROUVABLE: {gid}. Atlas incomplet ou référence morte.")
                return False
            if guarantee.guarantee_nature == GuaranteeNature.AXIOMATIC:
                # Critère minimal: présence d'au moins un mapping Oracle
                if oratache.concept_mappings:
                    self.contexte_theorique[gid] = SubObjectifStatus.SUCCEEDED
                    logger.debug(f"Axiome {gid} instancié via mappings Oracle -> cache=SUCCEEDED")
                    continue
                else:
                    logger.debug(f"Axiome {gid} non instancié (aucun mapping)")
                    return False
            else:
                # Propositionnelle: injecter un SO externe prioritaire si pas déjà en file
                injected = SubObjectif(
                    guarantee_id=gar_dep,
                    description=guarantee.description,
                    budget_seconds=min(max(5.0, subobjectif.budget_seconds * 0.6), 30.0),
                    dependencies=guarantee.dependencies or [],
                    priority=1,
                    guarantee_nature=guarantee.guarantee_nature,
                )
                # Prévenir doublons grossiers: n'ajouter que si pas déjà présent avec même id
                if not any(s.guarantee_id == injected.guarantee_id for s in pending_sos):
                    pending_sos.appendleft(injected)
                    logger.info(f"Injection SO externe pour dépendance {gid}")
                # Dépendance pas encore satisfaite
                return False

        return True
    
    def _traiter_sous_objectifs(self, subobjectifs: List[SubObjectif]) -> List[ProofResult]:
        """
        Traite tous les sous-objectifs en les envoyant à l'Atelier de Preuve.
        
        Args:
            subobjectifs: Liste des sous-objectifs à traiter
            
        Returns:
            Liste des résultats de preuve
        """
        proof_results = []
        successful_guarantees = set()
        
        for subobjectif in subobjectifs:
            logger.info(f"Traitement du sous-objectif {subobjectif.guarantee_id} "
                       f"(priorité: {subobjectif.priority}, budget: {subobjectif.budget_seconds:.1f}s)")
            
            # Vérification des dépendances
            if not self._dependencies_satisfied(subobjectif, successful_guarantees):
                logger.warning(f"Dépendances non satisfaites pour {subobjectif.guarantee_id}, "
                             f"passage au suivant")
                proof_results.append(ProofResult(
                    guarantee_id=subobjectif.guarantee_id,
                    success=False,
                    proof_text="Dépendances non satisfaites",
                    time_spent=0.0,
                    error_message="Dépendances manquantes"
                ))
                continue
            
            # Tentative de preuve avec retry
            result = self._tenter_preuve_avec_retry(subobjectif)
            proof_results.append(result)
            
            if result.success:
                successful_guarantees.add(subobjectif.guarantee_id)
                logger.info(f"Succès pour {subobjectif.guarantee_id}")
            else:
                logger.warning(f"Échec pour {subobjectif.guarantee_id}: {result.error_message}")
        
        return proof_results
    
    def _dependencies_satisfied(self, subobjectif: SubObjectif, successful_guarantees: Set[str]) -> bool:
        """
        Vérifie si toutes les dépendances d'un sous-objectif sont satisfaites.
        
        Args:
            subobjectif: Sous-objectif à vérifier
            successful_guarantees: Set des guarantees déjà prouvées
            
        Returns:
            True si toutes les dépendances sont satisfaites
        """
        if not subobjectif.dependencies:
            return True
        
        for dep_id in subobjectif.dependencies:
            if dep_id not in successful_guarantees:
                return False
        
        return True
    
    def _tenter_preuve_avec_retry(self, subobjectif: SubObjectif) -> ProofResult:
        """
        Tente de prouver un sous-objectif avec retry en cas d'échec.
        
        Args:
            subobjectif: Sous-objectif à prouver
            
        Returns:
            Résultat de la tentative de preuve
        """
        best_result = None
        
        for attempt in range(self.max_retries):
            logger.debug(f"Tentative {attempt + 1}/{self.max_retries} pour {subobjectif.guarantee_id}")
            
            try:
                result = self.atelier.attempt_proof(subobjectif)
                
                if result.success:
                    logger.debug(f"Succès à la tentative {attempt + 1}")
                    return result
                
                # Garder le meilleur résultat même en cas d'échec
                if best_result is None or result.time_spent > best_result.time_spent:
                    best_result = result
                
            except Exception as e:
                logger.error(f"Erreur lors de la tentative {attempt + 1}: {e}")
                if best_result is None:
                    best_result = ProofResult(
                        guarantee_id=subobjectif.guarantee_id,
                        success=False,
                        proof_text=f"Erreur: {e}",
                        time_spent=0.0,
                        error_message=str(e)
                    )
        
        logger.warning(f"Toutes les tentatives ont échoué pour {subobjectif.guarantee_id}")
        return best_result
    
    def _determiner_succes_global(self, proof_results: List[ProofResult], 
                                 subobjectifs: List[SubObjectif]) -> bool:
        """
        Détermine si le traitement global est un succès.
        
        Args:
            proof_results: Résultats des preuves
            subobjectifs: Sous-objectifs traités
            
        Returns:
            True si le traitement global est considéré comme un succès
        """
        if not proof_results:
            return False
        
        # Critères de succès:
        # 1. Au moins 50% des preuves doivent réussir
        success_count = sum(1 for result in proof_results if result.success)
        success_rate = success_count / len(proof_results)
        
        if success_rate < 0.5:
            return False
        
        # 2. Toutes les preuves de priorité 1 (définitions, axiomes) doivent réussir
        critical_subobjectifs = [so for so in subobjectifs if so.priority == 1]
        critical_results = [pr for pr in proof_results 
                          if pr.guarantee_id in [so.guarantee_id for so in critical_subobjectifs]]
        
        if critical_results:
            critical_success_rate = sum(1 for r in critical_results if r.success) / len(critical_results)
            if critical_success_rate < 1.0:  # Tous les critiques doivent réussir
                return False
        
        return True
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Retourne des statistiques sur le Tribunal.
        
        Returns:
            Dictionnaire contenant les statistiques
        """
        return {
            'max_budget_seconds': self.max_budget_seconds,
            'max_retries': self.max_retries,
            'atelier_available': self.atelier is not None
        }

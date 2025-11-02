"""
Reflective Supervisor (v4) - Three-agent adversarial audit process.

Steps:
  - Coherence agent (logical critique)
  - Falsification agent (counterexample)
  - Synthesis agent (JSON Diagnostic)
"""

import os
import json
import re
import time
from typing import Optional, Dict, Any
from loguru import logger
from openai import OpenAI
from dotenv import load_dotenv

from ..lia_core.data_structures import (
    PreuveTentative,
    Diagnostic,
    StatusFeedback,
    ActionRecursive,
)


load_dotenv()

# Configuration Groq Cloud (unifié pour tous les composants LIA)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1"
# v22: allocation asymétrique — modèle Levier dédié
GROQ_MODEL_NAME = os.getenv("LEVER_GROQ_MODEL", os.getenv("GROQ_MODEL", "meta-llama/llama-4-maverick-17b-128e-instruct"))


class Superviseur:
    """Adversarial audit pipeline to evaluate a PreuveTentative."""

    def __init__(self, model_name: str = GROQ_MODEL_NAME, base_url: str = GROQ_ENDPOINT):
        if not GROQ_API_KEY:
            logger.error("Missing Groq API key for Supervisor.")
            raise RuntimeError("Missing GROQ_API_KEY for Supervisor. Define it in your .env")

        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key=GROQ_API_KEY)
        
        # Métriques d'instrumentation
        self.metrics = {
            "total_audits": 0,
            "audits_successful": 0,
            "audits_failed": 0,
            "json_extraction_success": 0,
            "json_extraction_failures": 0,
            "coherence_agent_calls": 0,
            "falsification_agent_calls": 0,
            "synthesis_agent_calls": 0,
            "synthesis_retry_attempts": [],  # Liste des nombres de tentatives par synthèse
            "average_response_time_ms": 0.0,
            "status_counts": {
                "VALIDE": 0,
                "ECHOU_FATAL": 0,
                "ECHOU_RECURSIF": 0,
            }
        }

    def _extract_json_from_response(self, raw: str) -> Optional[Dict[str, Any]]:
        """
        Extract a JSON object from a raw response using robust strategies.
        
        Strategies (in priority order):
        1. Extract between <json>...</json>
        2. Extract between ```json ... ```
        3. Detect a valid JSON object via brace counting (handles JSON strings)
        4. Directly parse if the entire string is valid JSON
        
        Note: Uses json.loads() to validate syntax and handle escaped braces.
        """
        if not raw or not raw.strip():
            return None
        
        raw = raw.strip()
        
        # Stratégie 1: <json>...</json> (extraction greedy pour capturer JSON multi-lignes)
        json_match = re.search(r'<json>\s*(\{.*\})\s*</json>', raw, re.DOTALL)
        if json_match:
            try:
                candidate = json_match.group(1).strip()
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
        
        # Stratégie 2: ```json...``` (extraction greedy)
        json_match = re.search(r'```json\s*(\{.*\})\s*```', raw, re.DOTALL)
        if json_match:
            try:
                candidate = json_match.group(1).strip()
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
        
        # Stratégie 3: Recherche du premier { ... } avec comptage d'accolades
        # Note: json.loads() valide automatiquement la syntaxe JSON (échappements, etc.)
        brace_start = raw.find('{')
        if brace_start >= 0:
            brace_count = 0
            in_string = False
            escape_next = False
            
            for i in range(brace_start, len(raw)):
                char = raw[i]
                
                if escape_next:
                    escape_next = False
                    continue
                
                if char == '\\':
                    escape_next = True
                    continue
                
                if char == '"' and not escape_next:
                    in_string = not in_string
                    continue
                
                if not in_string:
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            candidate = raw[brace_start:i+1]
                            try:
                                parsed = json.loads(candidate)
                                if isinstance(parsed, dict):  # S'assurer que c'est un objet, pas un array
                                    return parsed
                            except json.JSONDecodeError:
                                break
        
        # Stratégie 4: La chaîne entière est-elle JSON ?
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        
        return None

    def _call_llm_with_json_retry(self, system: str, user: str, temperature: float, max_completion_tokens: int, 
                                   max_attempts: int = 5) -> Optional[Dict[str, Any]]:
        """
        Appelle le LLM avec retry pour garantir un JSON valide.
        
        À chaque échec, le prompt est renforcé avec des instructions plus explicites.
        """
        for attempt in range(max_attempts):
            try:
                # Renforcer le prompt pour les tentatives suivantes
                enhanced_system = system
                enhanced_user = user
                
                if attempt > 0:
                    enhanced_user += (
                        f"\n\n⚠️ ERREUR CRITIQUE (tentative {attempt+1}/{max_attempts}): "
                        "Votre réponse précédente n'était pas un JSON valide ou était vide. "
                        "Vous DEVEZ répondre UNIQUEMENT avec un objet JSON valide, sans texte avant ou après. "
                        "Format exigé: {\"status\":\"...\",\"critique\":\"...\",\"action_suggeree\":\"...\"}"
                    )
                
                # Tenter avec response_format dès la première tentative (plus robuste)
                use_json_format = True  # Toujours utiliser response_format pour Groq
                try:
                    kwargs = {
                        "model": self.model_name,
                        "messages": [
                            {"role": "system", "content": enhanced_system},
                            {"role": "user", "content": enhanced_user}
                        ],
                        "temperature": temperature,
                        "top_p": 0.1,
                        "max_completion_tokens": max_completion_tokens,  # Groq
                        "response_format": {"type": "json_object"}  # Toujours forcer le JSON
                    }
                    
                    response = self.client.chat.completions.create(**kwargs)
                except Exception as format_error:
                    # Si response_format n'est pas supporté, retry sans
                    logger.debug(f"[Audit] response_format unsupported, retrying without it: {format_error}")
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": enhanced_system},
                            {"role": "user", "content": enhanced_user}
                        ],
                        temperature=temperature,
                        max_completion_tokens=max_completion_tokens,  # Groq
                    )
                
                if not response or not response.choices or len(response.choices) == 0:
                    logger.warning(f"[Audit] Empty LLM response (attempt {attempt+1}/{max_attempts})")
                    time.sleep(0.5 * (attempt + 1))  # Backoff exponentiel
                    continue
                
                raw_content = (response.choices[0].message.content or "").strip()
                
                if not raw_content:
                    logger.warning(f"[Audit] Empty content (attempt {attempt+1}/{max_attempts})")
                    time.sleep(0.5 * (attempt + 1))
                    continue
                
                # FILTRER les balises de raisonnement qui consomment des tokens (critique pour Groq)
                # Supprimer <think>...</think>, <reasoning>...</reasoning>, <think>...</think>, etc.
                raw_content = re.sub(r'<(think|reasoning|redacted_reasoning|analysis|rationale|thought)>.*?</\1>', '', raw_content, flags=re.DOTALL | re.IGNORECASE)
                # Supprimer aussi les balises orphelines si présentes
                raw_content = re.sub(r'</?(think|reasoning|redacted_reasoning|analysis|rationale|thought)>', '', raw_content, flags=re.IGNORECASE)
                
                # Nettoyer le JSON si nécessaire (enlever markdown code blocks même avec response_format)
                if raw_content.startswith("```json"):
                    raw_content = raw_content[7:]
                elif raw_content.startswith("```"):
                    raw_content = raw_content[3:]
                if raw_content.endswith("```"):
                    raw_content = raw_content[:-3]
                raw_content = raw_content.strip()
                
                # Extraire JSON (avec fallback sur extraction si parsing direct échoue)
                try:
                    # Essayer d'abord un parsing direct (devrait fonctionner avec response_format)
                    json_obj = json.loads(raw_content)
                except json.JSONDecodeError:
                    # Fallback: utiliser l'extraction robuste
                    json_obj = self._extract_json_from_response(raw_content)
                
                if json_obj is None:
                    logger.warning(
                        f"[Audit] Invalid JSON (attempt {attempt+1}/{max_attempts}). "
                        f"Raw content: {raw_content[:200]}..."
                    )
                    time.sleep(0.5 * (attempt + 1))
                    continue
                
                # Validation complète du schéma Diagnostic
                required_fields = ["status", "critique", "action_suggeree"]
                missing_fields = [field for field in required_fields if field not in json_obj]
                if missing_fields:
                    logger.warning(
                        f"[Audit] Incomplete JSON - missing fields: {missing_fields} "
                        f"(attempt {attempt+1}/{max_attempts})"
                    )
                    time.sleep(0.5 * (attempt + 1))
                    continue
                
                # Validation des types
                if not isinstance(json_obj.get("status"), str):
                    logger.warning(f"[Audit] Field 'status' must be a string (attempt {attempt+1}/{max_attempts})")
                    time.sleep(0.5 * (attempt + 1))
                    continue
                
                if not isinstance(json_obj.get("critique"), str):
                    logger.warning(f"[Audit] Field 'critique' must be a string (attempt {attempt+1}/{max_attempts})")
                    time.sleep(0.5 * (attempt + 1))
                    continue
                
                logger.debug(f"[Audit] JSON extracted and validated at attempt {attempt+1}")
                # Métriques
                self.metrics["json_extraction_success"] += 1
                self.metrics["synthesis_retry_attempts"].append(attempt + 1)
                return json_obj
                
            except json.JSONDecodeError as e:
                logger.warning(f"[Audit] JSON parsing error (attempt {attempt+1}/{max_attempts}): {e}")
                time.sleep(0.5 * (attempt + 1))
                continue
            except Exception as e:
                logger.error(f"[Audit] LLM error (attempt {attempt+1}/{max_attempts}): {e}")
                time.sleep(1.0 * (attempt + 1))
                continue
        
        logger.error(f"[Audit] Failed after {max_attempts} attempts to obtain a valid JSON")
        # Métriques
        self.metrics["json_extraction_failures"] += 1
        self.metrics["synthesis_retry_attempts"].append(max_attempts)  # Échec total = max_attempts
        return None
    
    def _diagnostic_degrade(self, preuve: PreuveTentative, critique_coherence: str, contre_exemple: Optional[str]) -> Diagnostic:
        """
        Mode dégradé déterministe : produit un Diagnostic sans LLM basé sur des heuristiques.
        
        Utilisé quand le LLM échoue totalement. Cette méthode analyse la PreuveTentative
        et les résultats des agents cohérence/falsification (qui ont pu réussir) pour
        générer un Diagnostic raisonnable sans dépendance LLM.
        
        Args:
            preuve: PreuveTentative à analyser
            critique_coherence: Critique de l'agent de cohérence (peut être générique si échoué)
            contre_exemple: Contre-exemple de l'agent de falsification (None si aucun)
            
        Returns:
            Diagnostic déterministe basé sur des règles simples
        """
        logger.warning("[Audit] Activation of deterministic degraded mode (LLM unavailable)")
        
        # Règle 1: Si un contre-exemple existe et n'est pas "AUCUN", c'est fatal
        if contre_exemple and contre_exemple.strip().upper() != "AUCUN":
            logger.info("[Audit] Degraded mode: Counterexample detected -> ECHOU_FATAL")
            return Diagnostic(
                status=StatusFeedback.ECHOU_FATAL,
                critique=f"Degraded mode: Counterexample detected by falsification agent: {contre_exemple[:200]}",
                action_suggeree=ActionRecursive.ABANDONNER_SO,
            )
        
        # Règle 2: Analyse heuristique de la critique de cohérence
        critique_lower = critique_coherence.lower()
        keywords_fatal = ["circulaire", "contradiction", "incohérence logique", "impossible", "absurde"]
        keywords_recursif = ["étape manquante", "argument incomplet", "ellipse", "imprécis", "flou"]
        
        if any(kw in critique_lower for kw in keywords_fatal):
            logger.info("[Audit] Degraded mode: Fatal keywords detected -> ECHOU_FATAL")
            return Diagnostic(
                status=StatusFeedback.ECHOU_FATAL,
                critique=f"Degraded mode: Logical issue detected in coherence critique: {critique_coherence[:200]}",
                action_suggeree=ActionRecursive.ABANDONNER_SO,
            )
        
        if any(kw in critique_lower for kw in keywords_recursif):
            logger.info("[Audit] Degraded mode: Recursive keywords detected -> ECHOU_RECURSIF")
            return Diagnostic(
                status=StatusFeedback.ECHOU_RECURSIF,
                critique=f"Degraded mode: Repairable weakness detected: {critique_coherence[:200]}",
                action_suggeree=ActionRecursive.REFORMULER_SO,
            )
        
        # Règle 3: Analyse structurelle de la PreuveTentative
        # Vérifier si la preuve est trop vide ou incomplète
        if not preuve.etapes_cles or len(preuve.etapes_cles) == 0:
            logger.info("[Audit] Degraded mode: No proof steps -> ECHOU_RECURSIF")
            return Diagnostic(
                status=StatusFeedback.ECHOU_RECURSIF,
                critique="Degraded mode: The proof contains no key steps. Reformulation required.",
                action_suggeree=ActionRecursive.REFORMULER_SO,
            )
        
        if len(preuve.etapes_cles) == 1 and len(preuve.etapes_cles[0]) < 20:
            logger.info("[Audit] Degraded mode: Proof too short -> ECHOU_RECURSIF")
            return Diagnostic(
                status=StatusFeedback.ECHOU_RECURSIF,
                critique="Degraded mode: The proof is too short (single minimal step). Reformulation required.",
                action_suggeree=ActionRecursive.REFORMULER_SO,
            )
        
        # Règle 4: Si la conclusion est vide, problème
        if not preuve.conclusion or not preuve.conclusion.strip():
            logger.info("[Audit] Mode dégradé: Conclusion vide -> ECHOU_RECURSIF")
            return Diagnostic(
                status=StatusFeedback.ECHOU_RECURSIF,
                critique="Mode dégradé: La conclusion de la preuve est vide. Reformulation nécessaire.",
                action_suggeree=ActionRecursive.REFORMULER_SO,
            )
        
        # Règle 5: Par défaut, si la preuve a une structure raisonnable, on l'accepte prudemment
        # comme ECHOU_RECURSIF (par prudence) plutôt que VALIDE (on manque de confiance)
        logger.info("[Audit] Degraded mode: Reasonable structure but incomplete validation -> ECHOU_RECURSIF (conservative)")
        return Diagnostic(
            status=StatusFeedback.ECHOU_RECURSIF,
            critique="Mode dégradé: La preuve a une structure apparemment correcte mais n'a pas pu être validée par le LLM. Reformulation suggérée pour validation complète.",
            action_suggeree=ActionRecursive.REFORMULER_SO,
        )

    # ==== Étape 4a : Agent de cohérence interne ====
    def _agent_coherence(self, preuve: PreuveTentative) -> str:
        system = (
            "Vous êtes un logicien pointilleux. Analysez la cohérence d'un raisonnement. "
            "Signalez l'inférence la plus faible, les ellipses, et tout risque de circularité."
        )
        user = (
            "Analyse de cohérence demandée.\n"
            f"Affirmation cible: {preuve.affirmation_cible}\n"
            f"Étapes clés: {json.dumps(preuve.etapes_cles, ensure_ascii=False)}\n"
            f"Dépendances invoquées: {json.dumps(preuve.dependances_invoquees, ensure_ascii=False)}\n"
            f"Conclusion: {preuve.conclusion}\n\n"
            "Consigne: En 5 phrases maximum, identifiez la faiblesse principale."
        )
        try:
            r = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.2,
                max_completion_tokens=400,  # Groq
            )
            if not r or not r.choices or len(r.choices) == 0 or not r.choices[0].message:
                logger.warning("[Audit] Réponse LLM vide pour cohérence, fallback critique générique")
                return "Impossible d'analyser la cohérence (réponse LLM vide)"
            critique = (r.choices[0].message.content or "").strip()
        except Exception as e:
            logger.error(f"[Audit] Erreur agent cohérence: {e}")
            return f"Erreur analyse cohérence: {e}"
        logger.debug(f"[Audit] Critique cohérence: {critique[:200]}...")
        return critique

    # ==== Étape 4b : Agent de falsification (avocat du diable) ====
    def _agent_falsification(self, preuve: PreuveTentative) -> Optional[str]:
        system = (
            "Vous êtes un mathématicien hostile. Tâche: proposer un contre-exemple minimal. "
            "Respectez les dépendances invoquées, mais visez à invalider la conclusion."
        )
        user = (
            "Générez un contre-exemple si plausible. Sinon répondez STRICTEMENT par 'AUCUN'.\n"
            f"Affirmation: {preuve.affirmation_cible}\n"
            f"Étapes clés: {json.dumps(preuve.etapes_cles, ensure_ascii=False)}\n"
            f"Dépendances: {json.dumps(preuve.dependances_invoquees, ensure_ascii=False)}\n"
            f"Conclusion: {preuve.conclusion}"
        )
        try:
            r = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.6,
                max_completion_tokens=500,  # Groq
            )
            if not r or not r.choices or len(r.choices) == 0 or not r.choices[0].message:
                logger.debug("[Audit] Réponse LLM vide pour falsification, retour AUCUN")
                return None
            text = (r.choices[0].message.content or "").strip()
        except Exception as e:
            logger.error(f"[Audit] Erreur agent falsification: {e}")
            return None
        logger.debug(f"[Audit] Falsification retour: {text[:200]}...")
        if text.upper() == "AUCUN":
            return None
        return text

    # ==== Étape 4c : Agent de synthèse (Diagnostic JSON) ====
    def _agent_synthese(self, preuve: PreuveTentative, critique_coherence: str, contre_exemple: Optional[str]) -> Diagnostic:
        system = (
            "Vous êtes un directeur de recherche mathématique. Votre UNIQUE tâche est de produire un objet JSON "
            "avec exactement trois champs: \"status\", \"critique\", \"action_suggeree\". "
            "\n\n"
            "Valeurs possibles pour \"status\":\n"
            "- \"VALIDE\": La preuve est correcte et complète.\n"
            "- \"ECHOU_FATAL\": La preuve contient une contradiction ou un contre-exemple valide. Elle est irrécupérable.\n"
            "- \"ECHOU_RECURSIF\": La preuve a une faiblesse réparable (étape manquante, argument incomplet). Elle peut être améliorée.\n"
            "\n"
            "Valeurs possibles pour \"action_suggeree\":\n"
            "- \"AUCUNE\": Aucune action nécessaire.\n"
            "- \"ABANDONNER_SO\": Abandonner ce sous-objectif (échec fatal).\n"
            "- \"REFORMULER_SO\": Reformuler le sous-objectif avec plus de précision.\n"
            "- \"REMAPPER_INTERFACE\": Le mapping interface est incorrect, retourner à l'Oracle.\n"
            "\n"
            "IMPORTANT: Répondez UNIQUEMENT avec l'objet JSON, sans texte avant ou après, sans explication, sans prose."
        )
        
        # Sérialisation correcte Pydantic v2
        preuve_json = json.dumps(preuve.model_dump(), ensure_ascii=False)
        user = (
            "PRODUISEZ UN OBJET JSON STRICT avec les champs: {\"status\":\"...\",\"critique\":\"...\",\"action_suggeree\":\"...\"}\n\n"
            f"PreuveTentative:\n{preuve_json}\n\n"
            f"CritiqueCohérence:\n{json.dumps(critique_coherence, ensure_ascii=False)}\n\n"
            f"ContreExemple:\n{json.dumps(contre_exemple, ensure_ascii=False)}\n\n"
            "Règles de décision (APPLIQUEZ STRICTEMENT):\n"
            "1. Si ContreExemple est fourni et plausible -> status=\"ECHOU_FATAL\", action_suggeree=\"ABANDONNER_SO\"\n"
            "2. Si CritiqueCohérence mentionne 'circulaire', 'contradiction', 'incohérence logique' -> status=\"ECHOU_FATAL\", action_suggeree=\"ABANDONNER_SO\"\n"
            "3. Si CritiqueCohérence signale une faiblesse réparable (étape manquante, argument incomplet) ET ContreExemple est null -> status=\"ECHOU_RECURSIF\", action_suggeree=\"REFORMULER_SO\"\n"
            "4. Sinon -> status=\"VALIDE\", action_suggeree=\"AUCUNE\"\n\n"
            "RÉPONDEZ UNIQUEMENT PAR L'OBJET JSON, RIEN D'AUTRE."
        )
        
        json_obj = self._call_llm_with_json_retry(
            system=system,
            user=user,
            temperature=0.0,
            max_completion_tokens=600,  # Groq - Augmenté de 300 à 600 pour garantir assez d'espace
            max_attempts=5
        )
        
        if json_obj is None:
            logger.error("[Audit] Échec critique: Impossible d'obtenir un JSON valide après 5 tentatives.")
            logger.warning("[Audit] Basculement vers le mode dégradé déterministe")
            # Mode dégradé: utiliser les résultats des agents cohérence/falsification déjà exécutés
            return self._diagnostic_degrade(preuve, critique_coherence, contre_exemple)
        
        # Validation et construction du Diagnostic
        try:
            status_str = json_obj.get("status", "ECHOU_RECURSIF")
            action_str = json_obj.get("action_suggeree", "AUCUNE")
            critique_str = json_obj.get("critique", "Aucune critique fournie.")
            
            # Normalisation des valeurs
            try:
                status = StatusFeedback(status_str)
            except ValueError:
                logger.warning(f"[Audit] Statut invalide '{status_str}', fallback ECHOU_RECURSIF")
                status = StatusFeedback.ECHOU_RECURSIF
            
            try:
                action = ActionRecursive(action_str)
            except ValueError:
                logger.warning(f"[Audit] Action invalide '{action_str}', fallback AUCUNE")
                action = ActionRecursive.AUCUNE
            
            # Construction et validation Pydantic stricte
            diagnostic = Diagnostic(
                status=status,
                critique=str(critique_str),
                action_suggeree=action,
            )
            
            # Validation Pydantic explicite (vérifie les contraintes, types, etc.)
            try:
                diagnostic_validated = Diagnostic.model_validate(diagnostic.model_dump())
                logger.debug(f"[Audit] Diagnostic validé avec succès par Pydantic")
                return diagnostic_validated
            except Exception as validation_error:
                logger.error(f"[Audit] Erreur validation Pydantic: {validation_error}")
                # Fallback: retourner le diagnostic non validé plutôt que d'échouer
                return diagnostic
        except Exception as e:
            logger.error(f"[Audit] Erreur lors de la construction du Diagnostic: {e}")
            return Diagnostic(
                status=StatusFeedback.ECHOU_FATAL,
                critique=f"Erreur lors de la construction du Diagnostic: {e}",
                action_suggeree=ActionRecursive.ABANDONNER_SO,
            )

    # ==== API publique ====
    def auditer(self, preuve: PreuveTentative) -> Diagnostic:
        """Exécute la chaîne d'audit et retourne un Diagnostic."""
        import time as time_module
        start_time = time_module.time()
        
        self.metrics["total_audits"] += 1
        
        try:
            # --- v14: Data Contract guard ---
            try:
                affirmation = getattr(preuve, 'affirmation_cible', None)
                if not affirmation or not isinstance(affirmation, str) or not affirmation.strip():
                    raise ValueError("'affirmation_cible' is missing or empty")
            except (AttributeError, ValueError) as e:
                logger.error(f"[Audit v14] Data Contract failure: {e}")
                logger.error(f"Invalid proof payload: {preuve}")
                return Diagnostic(
                    status=StatusFeedback.ECHOU_FATAL,
                    critique=f"Data Contract failure Atelier/Supervisor: {e}",
                    action_suggeree=ActionRecursive.ABANDONNER_SO,
                )
            # --- end guard ---
            logger.debug(f"[Audit] Début audit pour: {preuve.affirmation_cible[:100]}...")
            
            self.metrics["coherence_agent_calls"] += 1
            critique = self._agent_coherence(preuve)
            logger.debug(f"[Audit] Cohérence terminée")
            
            self.metrics["falsification_agent_calls"] += 1
            contre = self._agent_falsification(preuve)
            logger.debug(f"[Audit] Falsification terminée")
            
            self.metrics["synthesis_agent_calls"] += 1
            diagnostic = self._agent_synthese(preuve, critique, contre)
            
            # Métriques de statut
            status_key = diagnostic.status.value if hasattr(diagnostic.status, 'value') else str(diagnostic.status)
            if status_key in self.metrics["status_counts"]:
                self.metrics["status_counts"][status_key] += 1
            
            elapsed_ms = (time_module.time() - start_time) * 1000
            # Mise à jour de la moyenne du temps de réponse (moyenne mobile simple)
            if self.metrics["total_audits"] == 1:
                self.metrics["average_response_time_ms"] = elapsed_ms
            else:
                self.metrics["average_response_time_ms"] = (
                    self.metrics["average_response_time_ms"] * 0.9 + elapsed_ms * 0.1
                )
            
            logger.info(
                f"[Audit] Diagnostic: status={diagnostic.status}, action={diagnostic.action_suggeree}, "
                f"temps={elapsed_ms:.1f}ms"
            )
            
            self.metrics["audits_successful"] += 1
            return diagnostic
        except Exception as e:
            logger.error(f"[Audit] Erreur fatale dans auditer: {e}")
            self.metrics["audits_failed"] += 1
            return Diagnostic(
                status=StatusFeedback.ECHOU_RECURSIF,
                critique=f"Erreur système dans l'audit: {e}",
                action_suggeree=ActionRecursive.REFORMULER_SO,
            )
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Retourne les métriques d'instrumentation du Superviseur.
        
        Returns:
            Dictionnaire avec les métriques suivantes:
            - total_audits: Nombre total d'audits effectués
            - audits_successful: Nombre d'audits réussis (pas d'exception)
            - audits_failed: Nombre d'audits échoués (exception)
            - json_extraction_success: Nombre de succès d'extraction JSON
            - json_extraction_failures: Nombre d'échecs d'extraction JSON
            - coherence_agent_calls: Nombre d'appels à l'agent de cohérence
            - falsification_agent_calls: Nombre d'appels à l'agent de falsification
            - synthesis_agent_calls: Nombre d'appels à l'agent de synthèse
            - synthesis_avg_retries: Nombre moyen de tentatives pour la synthèse
            - average_response_time_ms: Temps moyen de réponse en millisecondes
            - status_counts: Compteur par statut (VALIDE, ECHOU_FATAL, ECHOU_RECURSIF)
        """
        avg_retries = 0.0
        if self.metrics["synthesis_retry_attempts"]:
            avg_retries = sum(self.metrics["synthesis_retry_attempts"]) / len(self.metrics["synthesis_retry_attempts"])
        
        return {
            **self.metrics,
            "synthesis_avg_retries": avg_retries,
            "json_extraction_success_rate": (
                self.metrics["json_extraction_success"] / max(1, 
                    self.metrics["json_extraction_success"] + self.metrics["json_extraction_failures"]
                )
            ),
            "audit_success_rate": (
                self.metrics["audits_successful"] / max(1, self.metrics["total_audits"])
            ),
        }



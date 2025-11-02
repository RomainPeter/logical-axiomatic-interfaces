"""
Consistoire (v5) - ARO Agent (Axiomatique Refactoring Operation).

The Consistoire activates when the Tribunal detects a systemic failure
and proposes a new theorematical Gesture (paradigm modification).
"""

import json
import os
from typing import Optional, Dict, Any, List
from loguru import logger
from openai import OpenAI
try:
    # Azure OpenAI client (if installed in this environment)
    from openai import AzureOpenAI  # type: ignore
except Exception:  # pragma: no cover
    AzureOpenAI = None  # type: ignore
try:
    # Azure AI Foundry Projects SDK (preferred for Foundry projects)
    from azure.identity import DefaultAzureCredential  # type: ignore
    from azure.ai.projects import AIProjectClient  # type: ignore
except Exception:  # pragma: no cover
    DefaultAzureCredential = None  # type: ignore
    AIProjectClient = None  # type: ignore
from dotenv import load_dotenv

from ..lia_core.data_structures import (
    RapportEchecSystemique, 
    GesteORA, 
    TypeGesteORA,
    Interface,
    ORATache,
    Guarantee,
    Requirement,
    ConceptMapping,
    GuaranteeNature
)
from ..lia_core.atlas import AtlasLoader

load_dotenv()

# Configuration Groq Cloud pour le Consistoire (v5)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1"
# v22: modèles différenciés pour les gestes (si Foundry indisponible)
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "meta-llama/llama-4-maverick-17b-128e-instruct")
GESTURE_GROQ_MODEL_L1 = os.getenv("GESTURE_GROQ_MODEL_L1", GROQ_MODEL_NAME)
GESTURE_GROQ_MODEL_L2 = os.getenv("GESTURE_GROQ_MODEL_L2", "meta-llama/llama-4-maverick-17b-128e-instruct")

# Configuration Azure OpenAI (option SOTA pour le Geste)
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")

# Configuration Azure AI Foundry (Projects)
FOUNDRY_ENDPOINT = os.getenv("AZURE_FOUNDRY_ENDPOINT")
FOUNDRY_DEPLOYMENT = os.getenv("AZURE_FOUNDRY_DEPLOYMENT")
FOUNDRY_API_KEY = os.getenv("AZURE_FOUNDRY_API_KEY")  # Optional: API key for Foundry (if supported)


class LLMClient:
    """
    LLM client wrapping Groq Cloud calls.
    Used by the Consistoire for theorematical gestures.
    """
    
    def __init__(self, api_key: Optional[str] = None, endpoint: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize the LLM client for the Consistoire.
        Priority: Azure AI Foundry (Projects) > Azure OpenAI > Groq.
        """
        # 1) Prefer Azure AI Foundry (Projects) if configured
        self.provider = None
        if FOUNDRY_ENDPOINT and FOUNDRY_DEPLOYMENT:
            # Option 1a: Try API key authentication (if provided)
            if FOUNDRY_API_KEY:
                foundry_endpoint = FOUNDRY_ENDPOINT.rstrip("/")
                # Detect Azure OpenAI endpoint (ends with .openai.azure.com)
                if ".openai.azure.com" in foundry_endpoint and AzureOpenAI is not None:
                    try:
                        self.provider = "foundry"
                        self.foundry_deployment = FOUNDRY_DEPLOYMENT
                        api_version = os.getenv("OPENAI_API_VERSION", AZURE_API_VERSION)
                        self.foundry_client = AzureOpenAI(
                            azure_endpoint=foundry_endpoint,
                            api_key=FOUNDRY_API_KEY,
                            api_version=api_version,
                            timeout=120.0,
                        )
                        logger.info(f"Consistoire LLM client (Azure OpenAI via API key) initialized with deployment: {FOUNDRY_DEPLOYMENT}")
                        return
                    except Exception as e:
                        logger.warning(f"Azure OpenAI API key authentication failed: {e}")
                        # Fall through to try DefaultAzureCredential
                elif OpenAI is not None:
                    # Azure AI Foundry Projects endpoint
                    try:
                        self.provider = "foundry"
                        self.foundry_deployment = FOUNDRY_DEPLOYMENT
                        # Convert endpoint to base URL format (/openai/v1/)
                        # If endpoint contains /models/chat/completions, extract base URL
                        base_url = foundry_endpoint
                        if "/models/" in base_url or "/chat/" in base_url:
                            # Extract base: remove everything after domain + /openai/v1/
                            if "/openai/v1/" in base_url:
                                base_url = base_url.split("/openai/v1/")[0] + "/openai/v1/"
                            elif "/openai/" in base_url:
                                base_url = base_url.split("/openai/")[0] + "/openai/v1/"
                            else:
                                # Extract domain and add /openai/v1/
                                try:
                                    parts = base_url.split("://", 1)
                                    if len(parts) == 2:
                                        domain = parts[1].split("/")[0]
                                        base_url = f"{parts[0]}://{domain}/openai/v1/"
                                except:
                                    pass
                        elif not base_url.endswith("/openai/v1/"):
                            # If endpoint is just domain, add /openai/v1/
                            if not base_url.endswith("/"):
                                base_url = base_url + "/"
                            if not base_url.endswith("/openai/v1/"):
                                base_url = base_url.rstrip("/") + "/openai/v1/"
                        
                        # Ensure it ends with /
                        if not base_url.endswith("/"):
                            base_url = base_url + "/"
                        
                        # Use standard OpenAI client (not AzureOpenAI) for Foundry Projects
                        # Azure Foundry requires 'api-key' header, override default Authorization
                        self.foundry_client = OpenAI(
                            base_url=base_url,
                            api_key=FOUNDRY_API_KEY,
                            default_headers={"api-key": FOUNDRY_API_KEY},
                            timeout=120.0,
                        )
                        logger.info(f"Consistoire LLM client (Azure AI Foundry via API key) initialized with deployment: {FOUNDRY_DEPLOYMENT}")
                        return
                    except Exception as e:
                        logger.warning(f"Azure AI Foundry API key authentication failed: {e}")
                        # Fall through to try DefaultAzureCredential
            # Option 1b: Try DefaultAzureCredential (if SDK available)
            if AIProjectClient is not None and DefaultAzureCredential is not None:
                try:
                    self.provider = "foundry"
                    self.foundry_deployment = FOUNDRY_DEPLOYMENT
                    # Azure AI Foundry Projects requires api_version (via env var)
                    if not os.getenv("OPENAI_API_VERSION"):
                        os.environ["OPENAI_API_VERSION"] = AZURE_API_VERSION
                    credential = DefaultAzureCredential()
                    project_client = AIProjectClient(endpoint=FOUNDRY_ENDPOINT, credential=credential)
                    # Get OpenAI-compatible client from the project client
                    self.foundry_client = project_client.get_openai_client()
                    logger.info(f"Consistoire LLM client (Azure AI Foundry via DefaultAzureCredential) initialized with deployment: {FOUNDRY_DEPLOYMENT}")
                    return
                except Exception as e:
                    error_msg = str(e)
                    logger.warning(f"Azure AI Foundry authentication failed (DefaultAzureCredential): {error_msg}")
                    logger.info("Tip: Set AZURE_FOUNDRY_API_KEY in .env to use API key authentication, or use Azure OpenAI with AZURE_OPENAI_* variables.")
                    # Fall through to Azure OpenAI
        # 2) Fallback to Azure OpenAI if credentials are present
        if AZURE_ENDPOINT and AZURE_API_KEY and AZURE_DEPLOYMENT and AzureOpenAI is not None:
            try:
                self.provider = "azure"
                self.azure_deployment = AZURE_DEPLOYMENT
                self.client = AzureOpenAI(
                    azure_endpoint=AZURE_ENDPOINT,
                    api_key=AZURE_API_KEY,
                    api_version=AZURE_API_VERSION,
                    timeout=120.0,
                )
                logger.info("Consistoire LLM client (Azure OpenAI) initialized")
                return
            except Exception as e:
                logger.error(f"Error initializing Azure OpenAI client: {e}")
                # Fall through to Groq
        # 3) Fallback to Groq
        self.provider = "groq"
        self.api_key = api_key or GROQ_API_KEY
        self.endpoint = endpoint or GROQ_ENDPOINT
        # v22: default to L1 model; L2 will be chosen dynamically if level escalates
        self.model_l1 = GESTURE_GROQ_MODEL_L1
        self.model_l2 = GESTURE_GROQ_MODEL_L2
        self.model = model or self.model_l1
        if not self.api_key:
            raise RuntimeError("Missing GROQ_API_KEY for Consistoire. Define it in your .env")
        try:
            self.client = OpenAI(
                base_url=self.endpoint,
                api_key=self.api_key,
                timeout=120.0,
            )
            logger.info(f"Consistoire LLM client (Groq) initialized: {self.model}")
        except Exception as e:
            logger.error(f"Error initializing Consistoire LLM client (Groq): {e}")
            raise RuntimeError(f"Failed to initialize Groq LLM client: {e}")
    
    def call(self, prompt: str, force_json: bool = False, max_retries: int = 3, retry_delay: float = 1.0) -> str:
        """
        Appelle le LLM avec un prompt, avec retry automatique et backoff exponentiel.
        
        Args:
            prompt: Prompt à envoyer au LLM
            force_json: Si True, force le format JSON dans la réponse
            max_retries: Nombre maximum de tentatives (défaut: 3)
            retry_delay: Délai initial entre retries en secondes (défaut: 1.0), doublé à chaque retry
            
        Returns:
            Réponse textuelle du LLM
            
        Raises:
            Exception: Si toutes les tentatives échouent
        """
        import time
        
        messages = [
            {"role": "system", "content": "You are a Research Director in pure mathematics."},
            {"role": "user", "content": prompt}
        ]

        last_exception = None
        delay = retry_delay
        
        for attempt in range(max_retries):
            try:
                if self.provider == "foundry":
                    # Azure AI Foundry unified interface (deployment name)
                    kwargs = {
                        "model": self.foundry_deployment,
                        "messages": messages,
                    }
                    # o4 models require max_completion_tokens instead of max_tokens
                    # and don't support temperature parameter
                    if "o4" in self.foundry_deployment.lower():
                        kwargs["max_completion_tokens"] = 2000
                    else:
                        kwargs["max_tokens"] = 2000
                        kwargs["temperature"] = 0.3
                    if force_json:
                        kwargs["response_format"] = {"type": "json_object"}
                        if "JSON" not in prompt.upper():
                            messages[-1]["content"] += "\n\nIMPORTANT: Respond ONLY with a valid JSON object. No text before or after."
                    response = self.foundry_client.chat.completions.create(**kwargs)
                    
                    # Vérifier que la réponse n'est pas vide
                    if not response or not response.choices or len(response.choices) == 0:
                        logger.warning(f"[LLMClient] Réponse vide (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Réponse LLM vide après tous les retries")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    content = (response.choices[0].message.content or "").strip()
                    
                    # Si le contenu est vide après nettoyage, c'est une erreur récupérable
                    if not content:
                        logger.warning(f"[LLMClient] Contenu vide après nettoyage (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Contenu LLM vide après tous les retries")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    if force_json:
                        content = self._clean_json_response(content)
                    
                    # Vérifier à nouveau après nettoyage JSON
                    if not content and force_json:
                        logger.warning(f"[LLMClient] Contenu vide après nettoyage JSON (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Contenu LLM vide après nettoyage JSON")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    # Succès : logger si retry a été nécessaire
                    if attempt > 0:
                        logger.info(f"[LLMClient] Succès après {attempt + 1} tentatives")
                    
                    return content
                elif self.provider == "azure":
                    # Azure uses deployment name instead of model
                    kwargs = {
                        "model": self.azure_deployment,
                        "messages": messages,
                        "temperature": 0.3,
                        # Azure uses max_tokens
                        "max_tokens": 2000,
                    }
                    if force_json:
                        # Azure supports response_format as well in recent API versions
                        kwargs["response_format"] = {"type": "json_object"}
                        if "JSON" not in prompt.upper():
                            messages[-1]["content"] += "\n\nIMPORTANT: Respond ONLY with a valid JSON object. No text before or after."
                    response = self.client.chat.completions.create(**kwargs)
                    
                    # Vérifier que la réponse n'est pas vide
                    if not response or not response.choices or len(response.choices) == 0:
                        logger.warning(f"[LLMClient] Réponse vide (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Réponse LLM vide après tous les retries")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    content = (response.choices[0].message.content or "").strip()
                    
                    # Si le contenu est vide après nettoyage, c'est une erreur récupérable
                    if not content:
                        logger.warning(f"[LLMClient] Contenu vide après nettoyage (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Contenu LLM vide après tous les retries")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    if force_json:
                        content = self._clean_json_response(content)
                    
                    # Vérifier à nouveau après nettoyage JSON
                    if not content and force_json:
                        logger.warning(f"[LLMClient] Contenu vide après nettoyage JSON (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Contenu LLM vide après nettoyage JSON")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    # Succès : logger si retry a été nécessaire
                    if attempt > 0:
                        logger.info(f"[LLMClient] Succès après {attempt + 1} tentatives")
                    
                    return content
                else:
                    params = {
                        # v22: select L2 if the prompt explicitly requests higher-level gesture generation
                        "model": (self.model_l2 if ("LEVEL 2" in prompt.upper() or "GESTURE LEVEL 2" in prompt.upper()) else self.model_l1),
                        "messages": messages,
                        "temperature": 0.3,
                        "max_completion_tokens": 2000,
                    }
                    if force_json:
                        params["response_format"] = {"type": "json_object"}
                        if "JSON" not in prompt.upper():
                            messages[-1]["content"] += "\n\nIMPORTANT: Respond ONLY with a valid JSON object. No text before or after."
                    response = self.client.chat.completions.create(**params)
                    
                    # Vérifier que la réponse n'est pas vide
                    if not response or not response.choices or len(response.choices) == 0:
                        logger.warning(f"[LLMClient] Réponse vide (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Réponse LLM vide après tous les retries")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    content = (response.choices[0].message.content or "").strip()
                    
                    # Si le contenu est vide après nettoyage, c'est une erreur récupérable
                    if not content:
                        logger.warning(f"[LLMClient] Contenu vide après nettoyage (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Contenu LLM vide après tous les retries")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    if force_json:
                        content = self._clean_json_response(content)
                    
                    # Vérifier à nouveau après nettoyage JSON
                    if not content and force_json:
                        logger.warning(f"[LLMClient] Contenu vide après nettoyage JSON (tentative {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("Contenu LLM vide après nettoyage JSON")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    
                    # Succès : logger si retry a été nécessaire
                    if attempt > 0:
                        logger.info(f"[LLMClient] Succès après {attempt + 1} tentatives")
                    
                    return content
                    
            except Exception as e:
                last_exception = e
                error_str = str(e).lower()
                
                # Déterminer si l'erreur est récupérable
                is_recoverable = (
                    "timeout" in error_str or
                    "connection" in error_str or
                    "rate limit" in error_str or
                    "429" in error_str or
                    "503" in error_str or
                    "502" in error_str
                )
                
                if not is_recoverable or attempt == max_retries - 1:
                    # Erreur non-récupérable ou dernière tentative
                    logger.error(f"[LLMClient] Erreur LLM (tentative {attempt + 1}/{max_retries}): {e}")
                    if attempt == max_retries - 1:
                        logger.error(f"[LLMClient] Toutes les tentatives ont échoué")
                    raise
                
                # Retry avec backoff exponentiel
                logger.warning(f"[LLMClient] Erreur récupérable (tentative {attempt + 1}/{max_retries}): {e}")
                logger.info(f"[LLMClient] Retry dans {delay:.1f}s...")
                time.sleep(delay)
                delay *= 2  # Backoff exponentiel
        
        # Ne devrait jamais arriver ici (toutes les exceptions sont levées)
        raise last_exception or RuntimeError("Toutes les tentatives ont échoué")
    
    def _clean_json_response(self, content: str) -> str:
        """
        Nettoie la réponse pour extraire le JSON.
        Groq peut parfois retourner du JSON avec des marqueurs markdown.
        """
        content = content.strip()
        
        # Enlever les markdown code blocks (si présents malgré response_format)
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        
        if content.endswith("```"):
            content = content[:-3]
        
        # Enlever les espaces et nouvelles lignes superflues
        content = content.strip()
        
        return content


class Consistoire:
    """
    ARO Agent (Axiomatique Refactoring Operation).
    Activates on systemic Tribunal failure to propose a new Gesture (Theorematical).
    """
    
    def __init__(self, atlas: AtlasLoader, llm_client: Optional[LLMClient] = None):
        """
        Initialize Consistoire.
        
        Args:
            atlas: AtlasLoader (must be a shared mutable reference)
            llm_client: SOTA LLM client (creates default if None)
        """
        self.atlas = atlas  # Référence partagée à l'Atlas
        self.llm_client = llm_client or LLMClient()
        self.geste_counter = 0
        
        logger.info("Consistoire initialized (ORA Agent - v5)")
    
    def generer_geste_theorique(self, echec: RapportEchecSystemique) -> GesteORA:
        """
        Le cœur du Geste. Analyse un échec systémique et propose 
        une modification du paradigme (Atlas).
        
        Args:
            echec: Rapport d'échec systémique du Tribunal
            
        Returns:
            GesteORA proposant une modification du paradigme
        """
        logger.info(f"[Consistoire] Theorematical Gesture required. Analyzing failure: {echec.problematic_so_id}")
        
        # 1. Construire le Méta-Prompt (incluant type_certificat/level)
        prompt = self._build_meta_prompt(echec)
        
        # 2. Appeler le LLM (SOTA requis)
        try:
            # Utiliser un mode JSON contraint est CRITIQUE ici
            # v22: Indice dans le prompt pour Groq (sélection L2 si échec de geste)
            if getattr(echec, 'type_certificat', 'SYSTEMIC_FAILURE') == 'GESTURE_FAILURE':
                prompt = "[GESTURE LEVEL 2]\n" + prompt
            else:
                prompt = "[GESTURE LEVEL 1]\n" + prompt
            response_str = self.llm_client.call(prompt, force_json=True)
            response_data = json.loads(response_str)
            
            # 3. Parser la réponse et construire le Geste
            return self._parse_geste_llm(response_data, echec)
            
        except json.JSONDecodeError as e:
            logger.error(f"[Consistoire] Failed parsing Gesture JSON: {e}")
            logger.error(f"Raw response: {response_str[:500]}")
            return GesteORA(
                type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                message_strategique=f"Échec du parsing JSON de la réponse LLM: {e}"
            )
        except Exception as e:
            logger.error(f"[Consistoire] Critical failure in LLM Gesture: {e}")
            return GesteORA(
                type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                message_strategique=f"Échec de la génération du Geste (Erreur LLM): {e}"
            )
    
    def _build_meta_prompt(self, echec: RapportEchecSystemique) -> str:
        """
        Construit le prompt pour le LLM SOTA qui agira en tant que 
        Directeur de Recherche.
        """
        # Récupérer l'interface et la garantie problématiques
        # Format: "iface_id::gar_id"
        parts = echec.problematic_so_id.split("::")
        if len(parts) == 2:
            interface_id, guarantee_id = parts
        else:
            # Fallback: essayer de trouver l'interface depuis l'ORA-Tâche
            interface_id = echec.ora_tache_id
            guarantee_id = echec.problematic_so_id
        
        interface_problematique = None
        garantie_problematique = None
        
        try:
            interfaces_dict = self.atlas.interfaces
            interface_problematique = interfaces_dict.get(interface_id)
            
            if interface_problematique:
                for g in interface_problematique.guarantees:
                    if g.id == guarantee_id:
                        garantie_problematique = g
                        break
        except Exception as e:
            logger.warning(f"[Consistoire] Unable to load interface {interface_id}: {e}")
        
        garantie_desc = garantie_problematique.description if garantie_problematique else "Description non disponible"
        interface_desc = interface_problematique.description if interface_problematique else "Description non disponible"
        
        # JSON example block kept separate to avoid f-string brace conflicts
        json_block = """{
  "type_geste": "MUTATION_AXIOMATIQUE" | "LEMME_PONT" | "ABANDON_DU_GESTE",
  "message_strategique": "Justification of your choice.",
  "payload": {
    "description": "Description of the new guarantee or lemma.",
    "nouvelle_interface": {
      "interface_id": "new_unique_id",
      "description": "Description of the new interface",
      "requirements": [{"id": "...", "description": "...", "type": "..."}],
      "guarantees": [{"id": "...", "description": "...", "type": "...", "guarantee_nature": "AXIOMATIC"|"PROPOSITIONAL"}]
    },
    "nouvelle_garantie": {
      "id": "...",
      "description": "...",
      "type": "...",
      "guarantee_nature": "AXIOMATIC"|"PROPOSITIONAL"
    }
  }
}"""

        # v19: The echec.critique_finale now carries the meta-critique (impasse synthesis)
        meta_critique = echec.critique_finale
        last_critique = (
            echec.historique_echecs[-1].get("critique")
            if isinstance(echec.historique_echecs, list) and echec.historique_echecs
            and isinstance(echec.historique_echecs[-1], dict)
            else "N/A"
        )

        prompt = f"""
CONTEXT: You are a Research Director in pure mathematics.
PROBLEM: The "Tribunal" has failed multiple times to prove a Sub-Goal.
This is a SYSTEMIC FAILURE. The corollarial approach is sterile.

INFORMATION:

- TASK (initial Gesture): {echec.ora_tache_id}
- PROBLEMATIC SO: {echec.problematic_so_id}
- INTERFACE: {interface_id}
- SO DESCRIPTION: "{garantie_desc}"
- INTERFACE DESCRIPTION: "{interface_desc}"

CERTIFICATE TYPE: {getattr(echec, 'type_certificat', 'SYSTEMIC_FAILURE')}
GESTURE LEVEL (if any): {getattr(echec, 'gesture_level', None)}
GESTURE ID (if any): {getattr(echec, 'gesture_id', None)}

META-CRITIQUE (v19):
"{meta_critique}"

LAST RAW CRITIQUE (Supervisor, for reference):
"{last_critique}"

FAILURE HISTORY (raw JSON excerpts):
{json.dumps(echec.historique_echecs, indent=2, ensure_ascii=False)}

 MISSION (Theorematical Gesture):

Using the meta-critique above, propose an ORA GESTURE (Axiomatic Refactoring Operation)
that directly resolves the identified impasse (e.g., a bridging lemma or a weakened guarantee).
Do not produce another proof attempt. Propose a paradigm modification.

If CERTIFICATE TYPE is GESTURE_FAILURE or GESTURE LEVEL is 1 or above, you MUST ESCALATE:
- Prefer more radical mutation than a simple lemma; adjust assumptions or framework if needed.
- Ensure the new interface has mappable axioms for the current problem context.

GESTURE OPTIONS:

1. "MUTATION_AXIOMATIQUE": Propose a weakened version of the problematic guarantee.
   (e.g., replace "equal" by "isomorphic").
   In this case, create a new interface based on the problematic one but with the modified guarantee.

2. "LEMME_PONT": Propose a new intermediate interface (lemma)
   whose proof would resolve the contradiction.
   This new interface must serve as a bridge towards resolving the problem.

3. "ABANDON_DU_GESTE": Declare that the initial Gesture is irrecoverable.

RESPONSE FORMAT (STRICT JSON):

{json_block}

Respond ONLY with a valid JSON, no extra text.
"""
        return prompt.strip()
    
    def _parse_geste_llm(self, response_data: Dict[str, Any], echec: RapportEchecSystemique) -> GesteORA:
        """
        Parse la réponse JSON du LLM et crée les objets LIA concrets.
        """
        self.geste_counter += 1
        geste_id = f"gora_{self.geste_counter:03d}"
        
        try:
            type_geste = TypeGesteORA(response_data["type_geste"])
        except ValueError:
            logger.error(f"Type de geste invalide: {response_data.get('type_geste')}")
            return GesteORA(
                type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                message_strategique=f"Type de geste invalide: {response_data.get('type_geste')}"
            )
        
        message = response_data.get("message_strategique", "Aucune justification fournie")
        payload = response_data.get("payload", {})
        
        if type_geste == TypeGesteORA.ABANDON_DU_GESTE:
            return GesteORA(
                type_geste=type_geste, 
                message_strategique=message
            )
        
        nouvelle_interface = None
        nouvelle_ora_tache = None
        
        if type_geste == TypeGesteORA.MUTATION_AXIOMATIQUE:
            # Logique pour cloner l'interface existante et remplacer 
            # la garantie problématique par la 'nouvelle_garantie' du payload
            try:
                # Extraire les IDs de l'échec
                parts = echec.problematic_so_id.split("::")
                if len(parts) == 2:
                    interface_id, guarantee_id = parts
                else:
                    logger.error(f"Format problematic_so_id invalide: {echec.problematic_so_id}")
                    return GesteORA(
                        type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                        message_strategique="Format d'ID invalide pour MUTATION_AXIOMATIQUE"
                    )
                
                # Charger l'interface originale
                interfaces_dict = self.atlas.interfaces
                interface_originale = interfaces_dict.get(interface_id)
                
                if not interface_originale:
                    logger.error(f"Interface originale non trouvée: {interface_id}")
                    return GesteORA(
                        type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                        message_strategique=f"Interface originale non trouvée: {interface_id}"
                    )
                
                # Cloner l'interface avec la nouvelle garantie
                nouvelle_garantie_data = payload.get("nouvelle_garantie", {})
                if not nouvelle_garantie_data:
                    logger.error("Pas de nouvelle_garantie dans le payload pour MUTATION_AXIOMATIQUE")
                    return GesteORA(
                        type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                        message_strategique="Nouvelle garantie manquante dans le payload"
                    )
                
                # Parser la nouvelle garantie
                nouvelle_garantie = Guarantee(
                    id=nouvelle_garantie_data.get("id", f"{guarantee_id}_mutated"),
                    description=nouvelle_garantie_data.get("description", "Garantie mutée"),
                    type=nouvelle_garantie_data.get("type", "Lemma"),
                    dependencies=nouvelle_garantie_data.get("dependencies"),
                    cite=nouvelle_garantie_data.get("cite"),
                    guarantee_nature=GuaranteeNature(nouvelle_garantie_data.get("guarantee_nature", "PROPOSITIONAL"))
                )
                
                # Cloner les guarantees en remplaçant celle problématique
                nouvelles_guarantees = []
                for g in interface_originale.guarantees:
                    if g.id == guarantee_id:
                        nouvelles_guarantees.append(nouvelle_garantie)
                    else:
                        nouvelles_guarantees.append(g)
                
                # Créer la nouvelle interface
                nouvelle_interface_id = f"{interface_id}_mutated_{geste_id}"
                nouvelle_interface = Interface(
                    interface_id=nouvelle_interface_id,
                    description=f"[MUTATION] {interface_originale.description} - Mutée suite à l'échec de {guarantee_id}",
                    requirements=interface_originale.requirements.copy(),
                    guarantees=nouvelles_guarantees
                )
                
            except Exception as e:
                logger.error(f"Erreur lors de la création de l'interface mutée: {e}")
                return GesteORA(
                    type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                    message_strategique=f"Erreur lors de la mutation: {e}"
                )
        
        elif type_geste == TypeGesteORA.LEMME_PONT:
            # Créer une nouvelle interface basée sur 'nouvelle_interface' du payload
            try:
                new_iface_data = payload.get("nouvelle_interface", {})
                if not new_iface_data:
                    logger.error("Pas de nouvelle_interface dans le payload pour LEMME_PONT")
                    return GesteORA(
                        type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                        message_strategique="Nouvelle interface manquante dans le payload"
                    )
                
                # Parser les requirements
                requirements = []
                for req_data in new_iface_data.get("requirements", []):
                    req = Requirement(
                        id=req_data.get("id", f"req_{len(requirements)}"),
                        description=req_data.get("description", ""),
                        type=req_data.get("type", "Object"),
                        dependencies=req_data.get("dependencies"),
                        cite=req_data.get("cite")
                    )
                    requirements.append(req)
                
                # Parser les guarantees
                guarantees = []
                for gar_data in new_iface_data.get("guarantees", []):
                    gar = Guarantee(
                        id=gar_data.get("id", f"gar_{len(guarantees)}"),
                        description=gar_data.get("description", ""),
                        type=gar_data.get("type", "Lemma"),
                        dependencies=gar_data.get("dependencies"),
                        cite=gar_data.get("cite"),
                        guarantee_nature=GuaranteeNature(gar_data.get("guarantee_nature", "PROPOSITIONAL"))
                    )
                    guarantees.append(gar)
                
                # Créer la nouvelle interface
                new_iface_id = new_iface_data.get("interface_id", f"iface_lemme_pont_{geste_id}")
                nouvelle_interface = Interface(
                    interface_id=new_iface_id,
                    description=new_iface_data.get("description", f"Lemme pont créé par le Consistoire (geste {geste_id})"),
                    requirements=requirements,
                    guarantees=guarantees
                )
                
            except Exception as e:
                logger.error(f"Erreur lors de la création du lemme pont: {e}")
                return GesteORA(
                    type_geste=TypeGesteORA.ABANDON_DU_GESTE,
                    message_strategique=f"Erreur lors de la création du lemme pont: {e}"
                )
        
        if nouvelle_interface:
            # Ajouter l'interface à l'Atlas
            self.atlas.add_interface(nouvelle_interface)
            
            # Créer la nouvelle ORA-Tâche qui utilise cette interface
            # Extraire l'ID du problème depuis l'ORA-Tâche originale
            problem_id = echec.ora_tache_id.split('_')[-1] if '_' in echec.ora_tache_id else "unknown"
            
            # Créer une ORA-Tâche minimale (les mappings devront être refaits par l'Oracle)
            nouvelle_ora_tache = ORATache(
                interface=nouvelle_interface,
                concept_mappings=[],  # Le mapping devra être refait par l'Oracle
                confidence_score=0.7  # Confiance moyenne pour un geste théorématique
            )
        
        return GesteORA(
            type_geste=type_geste,
            message_strategique=message,
            nouvelle_interface=nouvelle_interface,
            nouvelle_ora_tache=nouvelle_ora_tache
        )


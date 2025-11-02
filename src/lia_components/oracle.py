"""
Oracle for semantic matching and concept extraction.

This module implements the Oracle that uses semantic embeddings
and an LLM to find the best Atlas interfaces for a given problem.
"""

import os
import json
from typing import List, Dict, Optional, Set, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from loguru import logger

from ..lia_core.data_structures import (
    Interface, ProblemDescription, ORATache, ConceptMapping
)
from ..lia_core.atlas import AtlasLoader

# Chargement des variables d'environnement
load_dotenv()

# Configuration Groq Cloud (unifié pour tous les composants LIA)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1"
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "meta-llama/llama-4-maverick-17b-128e-instruct")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class Oracle:
    """Oracle for semantic matching and concept extraction."""
    
    def __init__(self, atlas_path: str = "Atlas.json", embedding_model: str = EMBEDDING_MODEL_NAME):
        """
        Initialize the Oracle with the Atlas and the embedding model.
        
        Args:
            atlas_path: Path to the Atlas.json file
            embedding_model: Name of the embedding model to use
        """
        self.atlas_path = atlas_path
        self.embedding_model_name = embedding_model
        
        # Chargement de l'Atlas
        logger.info(f"Loading Atlas from {atlas_path}")
        self.atlas_loader = AtlasLoader(atlas_path)
        self.interfaces = self.atlas_loader.load_atlas()
        
        # Initialisation du modèle d'embeddings
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Initialisation du client LLM pour l'extraction de concepts
        if not GROQ_API_KEY:
            logger.warning("Groq API key not found. LLM-based concept extraction will be disabled.")
            self.llm_client = None
        else:
            try:
                self.llm_client = OpenAI(
                    base_url=GROQ_ENDPOINT,
                    api_key=GROQ_API_KEY,
                )
                logger.info(f"Groq LLM client initialized for model {GROQ_MODEL_NAME}")
            except Exception as e:
                logger.error(f"Error initializing Groq client: {e}")
                self.llm_client = None
        
        # Précalcul des embeddings des interfaces
        self._precompute_embeddings()
    
    def _precompute_embeddings(self):
        """Precompute embeddings for all interfaces for fast matching."""
        logger.info("Precomputing interface embeddings...")
        
        self.interface_embeddings = []
        self.interface_texts = []
        
        for interface in self.interfaces:
            # Création d'un texte représentatif de l'interface
            interface_text = self._create_interface_text(interface)
            self.interface_texts.append(interface_text)
            
            # Calcul de l'embedding
            embedding = self.embedding_model.encode(interface_text)
            self.interface_embeddings.append(embedding)
        
        # Conversion en numpy array pour les calculs de similarité
        self.interface_embeddings = np.array(self.interface_embeddings)
        
        logger.info(f"Precomputed embeddings for {len(self.interfaces)} interfaces")
    
    def _create_interface_text(self, interface: Interface) -> str:
        """
        Create a representative text for an interface for embedding.
        
        Args:
            interface: Interface to convert to text
            
        Returns:
            Representative text of the interface
        """
        text_parts = [
            f"Interface: {interface.interface_id}",
            f"Description: {interface.description}"
        ]
        
        # Ajout des requirements
        for req in interface.requirements:
            text_parts.append(f"Requirement {req.id}: {req.description}")
        
        # Ajout des guarantees
        for gar in interface.guarantees:
            text_parts.append(f"Guarantee {gar.id}: {gar.description}")
        
        return " ".join(text_parts)
    
    def extract_concepts_with_llm(self, problem_description: str) -> Dict[str, str]:
        """
        Use the LLM to extract key concepts from a problem description.
        
        Args:
            problem_description: Textual description of the problem
            
        Returns:
            Dict of extracted concepts (id -> description)
        """
        if not self.llm_client:
            logger.warning("LLM client unavailable, using basic concept extraction.")
            # Fallback très simple
            return {"concept_fallback": problem_description[:100]}
        
        prompt = f"""Extract the main mathematical concepts (objects, properties, relations) from the following problem description. Return a JSON dictionary where keys are short identifiers (e.g., 'seq_def', 'domain_N') and values are brief descriptions of these concepts.

Description:
"{problem_description}"

Concepts JSON:"""
        
        try:
            response = self.llm_client.chat.completions.create(
                model=GROQ_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "Tu es un assistant expert en mathématiques extrayant des concepts clés."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,  # Faible température pour une sortie plus déterministe
                max_completion_tokens=500,  # Groq
                response_format={"type": "json_object"}  # Groq supporte json_object
            )
            
            content = response.choices[0].message.content
            logger.debug(f"LLM response for concept extraction: {content}")
            
            # Essayer de parser le JSON (peut nécessiter un nettoyage si response_format échoue)
            try:
                concepts = json.loads(content)
            except json.JSONDecodeError:
                # Si le parsing JSON échoue, essayer de nettoyer le contenu
                content_clean = content.strip()
                if content_clean.startswith('```json'):
                    content_clean = content_clean[7:]
                if content_clean.endswith('```'):
                    content_clean = content_clean[:-3]
                concepts = json.loads(content_clean)
            
            if isinstance(concepts, dict):
                logger.info(f"Concepts extracted by LLM: {list(concepts.keys())}")
                return concepts
            else:
                logger.error("LLM response for concepts was not a valid JSON object.")
                return {"concept_error": "Format LLM invalide"}
        
        except Exception as e:
            logger.error(f"Error during LLM call for concept extraction: {e}")
            return {"concept_error": str(e)}
    
    def _find_best_interface(self, problem_text: str, top_k: int = 5) -> List[Tuple[Interface, float]]:
        """
        Find the best interfaces for a given problem.
        
        Args:
            problem_text: Problem text
            top_k: Number of interfaces to return
            
        Returns:
            List of tuples (interface, similarity_score)
        """
        # Calcul de l'embedding du problème
        problem_embedding = self.embedding_model.encode(problem_text)
        problem_embedding = problem_embedding.reshape(1, -1)
        
        # Calcul des similarités cosinus
        similarities = cosine_similarity(problem_embedding, self.interface_embeddings)[0]
        
        # Tri par similarité décroissante
        sorted_indices = np.argsort(similarities)[::-1]
        
        # Retour des top_k meilleures interfaces
        results = []
        for i in range(min(top_k, len(sorted_indices))):
            idx = sorted_indices[i]
            interface = self.interfaces[idx]
            score = similarities[idx]
            results.append((interface, score))
        
        return results
    
    def _attempt_mapping(self, problem_concepts: Dict[str, str], interface: Interface) -> List[ConceptMapping]:
        """
        Attempt to map problem concepts to the interface requirements.
        
        Args:
            problem_concepts: Extracted problem concepts
            interface: Candidate interface
            
        Returns:
            List of found mappings
        """
        mappings = []
        
        for concept_id, concept_desc in problem_concepts.items():
            best_match = None
            best_score = 0.0
            
            # Recherche du meilleur requirement pour ce concept
            for req in interface.requirements:
                # Semantic similarity between concept and requirement
                concept_embedding = self.embedding_model.encode(concept_desc)
                req_embedding = self.embedding_model.encode(req.description)
                
                similarity = cosine_similarity(
                    concept_embedding.reshape(1, -1),
                    req_embedding.reshape(1, -1)
                )[0][0]
                
                if similarity > best_score:
                    best_score = similarity
                    best_match = req
            
            # If a mapping is found with sufficient confidence
            if best_match and best_score > 0.3:  # Confidence threshold
                mapping = ConceptMapping(
                    concept_id=concept_id,
                    requirement_id=best_match.id,
                    confidence=best_score
                )
                mappings.append(mapping)
                logger.debug(f"Mapping found: {concept_id} -> {best_match.id} (confidence: {best_score:.3f})")
        
        return mappings
    
    def generer_ora_tache(self, problem: ProblemDescription, failed_task_ids: Set[str] = None) -> Optional[ORATache]:
        """
        Generate the next relevant ARO task.
        
        Args:
            problem: Description of the problem to solve
            failed_task_ids: IDs of previously failed tasks (to avoid repetition)
            
        Returns:
            Generated ARO task or None if no suitable interface is found
        """
        if failed_task_ids is None:
            failed_task_ids = set()
        
        logger.info(f"Generating an ARO task for problem: {problem.problem_id}")
        
        # Si les concepts ne sont pas déjà fournis, les extraire
        if not problem.concepts and self.llm_client:
            logger.info(f"Extracting concepts for {problem.problem_id} via LLM...")
            problem.concepts = self.extract_concepts_with_llm(problem.description)
        
        # Recherche des meilleures interfaces
        best_interfaces = self._find_best_interface(problem.description, top_k=10)
        
        logger.info(f"Found {len(best_interfaces)} candidate interfaces")
        
        # Tentative de mapping pour chaque interface candidate
        for interface, similarity_score in best_interfaces:
            # Éviter les interfaces déjà échouées
            if interface.interface_id in failed_task_ids:
                logger.debug(f"Interface {interface.interface_id} ignored (already failed)")
                continue
            
            # Tentative de mapping des concepts
            if problem.concepts:
                mappings = self._attempt_mapping(problem.concepts, interface)
                
                if mappings:  # At least one mapping was found
                    # Compute global confidence
                    avg_confidence = sum(m.confidence for m in mappings) / len(mappings)
                    global_confidence = (similarity_score + avg_confidence) / 2
                    
                    logger.info(f"ARO task generated with interface {interface.interface_id} (confidence: {global_confidence:.3f})")
                    
                    return ORATache(
                        interface=interface,
                        concept_mappings=mappings,
                        confidence_score=global_confidence
                    )
            else:
                # If no concepts provided, rely only on semantic similarity
                if similarity_score > 0.5:  # Similarity threshold
                    logger.info(f"ARO task generated with interface {interface.interface_id} (similarity: {similarity_score:.3f})")
                    
                    return ORATache(
                        interface=interface,
                        concept_mappings=[],  # Pas de mappings spécifiques
                        confidence_score=similarity_score
                    )
        
        logger.warning(f"No suitable ARO task found for problem {problem.problem_id}")
        return None
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Return Oracle statistics.
        """
        return {
            'total_interfaces': len(self.interfaces),
            'embedding_model': self.embedding_model_name,
            'llm_client_available': self.llm_client is not None,
            'llm_model': GROQ_MODEL_NAME if self.llm_client else None,
            'atlas_path': self.atlas_path
        }

    # === v15: Phase 2.5 – generate mappings for an existing ARO Task ===
    def generate_mappings_for_task(self, tache: ORATache, problem: ProblemDescription) -> ORATache:
        """
        Phase 2.5: Generate concept-to-requirement mappings for an ARO-Task
        that already specifies its interface (typically coming from a Gesture).
        """
        try:
            iface = tache.interface
            logger.info(f"[Oracle v15] Generating mappings for ARO-Task on interface {iface.interface_id}...")
        except Exception:
            logger.error("[Oracle v15] Invalid ARO-Task: missing interface")
            return tache

        if not problem or not isinstance(problem, ProblemDescription):
            logger.error("[Oracle v15] Missing or invalid ProblemDescription for Phase 2.5")
            return tache

        # Ensure concepts are available (fallback minimal if none)
        if not problem.concepts:
            logger.warning("[Oracle v15] No concepts provided; attempting minimal fallback concepts")
            problem.concepts = {"concept_fallback": problem.description[:100]}

        mappings = self._attempt_mapping(problem.concepts, iface)
        tache.concept_mappings = mappings

        if not mappings:
            logger.error("[Oracle v15] Mapping failed for the provided ARO-Task (no requirements matched)")
        else:
            logger.info(f"[Oracle v15] Generated {len(mappings)} concept mapping(s) for the ARO-Task")

        return tache

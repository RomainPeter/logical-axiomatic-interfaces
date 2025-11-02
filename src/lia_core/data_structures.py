"""
Data structures for LIA (Logic-Informed Assistant).

This module defines the Pydantic classes used across LIA to represent
mathematical interfaces, problems, and results.
"""

from typing import Dict, List, Optional, Set, Any, Union
from pydantic import BaseModel, Field
from enum import Enum
from typing import Literal


# Les types sont maintenant des strings simples pour plus de flexibilité


class GuaranteeNature(str, Enum):
    """Logical nature of a guarantee."""
    AXIOMATIC = "AXIOMATIC"       # Definition, axiom, requirement (e.g., "X must be a graph")
    PROPOSITIONAL = "PROPOSITIONAL" # Proposition, theorem (e.g., "Graph X must be Hamiltonian")


class SubObjectifStatus(str, Enum):
    """Status of a sub-goal."""
    PENDING = "PENDING"           # Pending
    IN_PROGRESS = "IN_PROGRESS"   # In progress
    SUCCEEDED = "SUCCEEDED"       # Succeeded
    FAILED = "FAILED"             # Failed
    SKIPPED = "SKIPPED"           # Skipped (unsatisfied dependencies)


class Requirement(BaseModel):
    """A requirement in a mathematical interface."""
    id: str = Field(..., description="Unique requirement identifier")
    description: str = Field(..., description="Textual description of the requirement")
    type: str = Field(..., description="Requirement type")
    dependencies: Optional[List[str]] = Field(default=None, description="IDs of requirements this one depends on")
    cite: Optional[str] = Field(default=None, description="Bibliographic reference")


class Guarantee(BaseModel):
    """A guarantee in a mathematical interface."""
    id: str = Field(..., description="Unique guarantee identifier")
    description: str = Field(..., description="Textual description of the guarantee")
    type: str = Field(..., description="Guarantee type")
    dependencies: Optional[List[str]] = Field(default=None, description="IDs of guarantees this one depends on")
    cite: Optional[str] = Field(default=None, description="Bibliographic reference")
    # NOUVEAU CHAMP FONDAMENTAL
    guarantee_nature: GuaranteeNature = Field(default=GuaranteeNature.PROPOSITIONAL, description="Logical nature of the guarantee")


class Interface(BaseModel):
    """A mathematical interface in the Atlas."""
    interface_id: str = Field(..., description="Unique interface ID")
    description: str = Field(..., description="General description of the interface")
    requirements: List[Requirement] = Field(..., description="List of requirements")
    guarantees: List[Guarantee] = Field(..., description="List of guarantees")


class ProblemDescription(BaseModel):
    """Description of a mathematical problem to solve."""
    problem_id: str = Field(..., description="Unique problem ID")
    description: str = Field(..., description="Text description of the problem")
    concepts: Optional[Dict[str, str]] = Field(default=None, description="Extracted mathematical concepts (id -> description)")


class ConceptMapping(BaseModel):
    """Mapping from a problem concept to an interface requirement."""
    concept_id: str = Field(..., description="ID of the concept in the problem")
    requirement_id: str = Field(..., description="ID of the requirement in the interface")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Mapping confidence (0-1)")


class ORATache(BaseModel):
    """Oracle Matching Task (ORA) - selected interface with concept mappings."""
    interface: Interface = Field(..., description="Selected interface")
    concept_mappings: List[ConceptMapping] = Field(..., description="Mappings from concepts to requirements")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Global confidence score")
    # v22: gesture metadata (optional)
    gesture_level: Optional[int] = Field(default=None, description="Gesture level (None for initial task, 1 for L1, 2 for L2, ...)")
    gesture_parent_id: Optional[str] = Field(default=None, description="Parent gesture/task identifier if any")


class SubObjectif(BaseModel):
    """Proof sub-goal with time budget."""
    guarantee_id: str = Field(..., description="ID of the guarantee to prove")
    description: str = Field(..., description="Description of what must be proven")
    budget_seconds: float = Field(..., gt=0.0, description="Time budget in seconds")
    dependencies: List[str] = Field(default_factory=list, description="IDs of guarantees this one depends on")
    priority: int = Field(default=1, description="Priority (1=highest)")
    # NOUVEAUX CHAMPS POUR LA REFONTE
    status: SubObjectifStatus = Field(default=SubObjectifStatus.PENDING, description="Sub-goal status")
    resultat: Optional[str] = Field(default=None, description="Execution result")
    guarantee_nature: GuaranteeNature = Field(default=GuaranteeNature.PROPOSITIONAL, description="Logical nature of the guarantee")


class ProofResult(BaseModel):
    """Result of a proof attempt."""
    guarantee_id: str = Field(..., description="ID of the related guarantee")
    success: bool = Field(..., description="True if the proof succeeded")
    proof_text: str = Field(..., description="Proof text or failure explanation")
    time_spent: float = Field(..., ge=0.0, description="Time spent in seconds")
    error_message: Optional[str] = Field(default=None, description="Error message if applicable")


class TribunalResult(BaseModel):
    """Overall result of the Tribunal after processing all sub-goals."""
    oratache: ORATache = Field(..., description="Original ORA task")
    subobjectifs: List[SubObjectif] = Field(..., description="Created sub-goals")
    proof_results: List[ProofResult] = Field(..., description="Proof results")
    overall_success: bool = Field(..., description="True if all critical sub-goals succeeded")
    total_time_spent: float = Field(..., ge=0.0, description="Total time spent")
    success_rate: float = Field(..., ge=0.0, le=1.0, description="Success rate (0-1)")


class LIAConfig(BaseModel):
    """General LIA configuration."""
    max_budget_seconds: float = Field(default=300.0, description="Max time budget per problem")
    min_confidence_threshold: float = Field(default=0.3, description="Minimum confidence threshold for mappings")
    max_retries: int = Field(default=2, description="Maximum attempts per sub-goal")
    llm_model_name: str = Field(default="MAI-DS-R1", description="LLM model name")
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2", description="Embedding model name")


# ==== Structures pour l'Audit Réflexif (v4) ====

class PreuveTentative(BaseModel):
    """
    Structured object produced by the Proof Workshop.
    Not a "proof", it's an artefact to be audited.
    """
    affirmation_cible: str = Field(..., description="Target Sub-Goal (SO) to prove")
    etapes_cles: List[str] = Field(default_factory=list, description="Stepwise deductive reasoning")
    dependances_invoquees: List[str] = Field(default_factory=list, description="Guarantees/lemmas used")
    conclusion: str = Field(..., description="Conclusion of the argument")


class StatusFeedback(str, Enum):
    VALIDE = "VALIDE"
    ECHOU_FATAL = "ECHOU_FATAL"
    ECHOU_RECURSIF = "ECHOU_RECURSIF"


class ActionRecursive(str, Enum):
    AUCUNE = "AUCUNE"
    ABANDONNER_SO = "ABANDONNER_SO"
    REFORMULER_SO = "REFORMULER_SO"
    REMAPPER_INTERFACE = "REMAPPER_INTERFACE"


class Diagnostic(BaseModel):
    """Supervisor-Auditor output."""
    status: StatusFeedback = Field(...)
    critique: str = Field(..., description="Text explanation of the decision")
    action_suggeree: ActionRecursive = Field(default=ActionRecursive.AUCUNE)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert Diagnostic into a dictionary for history logging."""
        return {
            "status": self.status.value,
            "critique": self.critique,
            "action_suggeree": self.action_suggeree.value
        }


# ==== Structures pour la Méta-Récursivité (v5) ====

class StatutEchecSystemique(str, Enum):
    """
    Signals failure not of a Sub-Goal, but of the Gesture (ORA Task)
    that underpins it.
    """
    AUCUN = "AUCUN"
    CONTRADICTION_IRREDUCTIBLE = "CONTRADICTION_IRREDUCTIBLE"
    STERILITE_RECURSIVE = "STERILITE_RECURSIVE"


class RapportEchecSystemique(BaseModel):
    """
    Communication object sent by the Tribunal to the Consistoire
    when the lower recursive loop (v4) fails.
    """
    ora_tache_id: str = Field(..., description="ID of the failed ORA Task")
    problematic_so_id: str = Field(..., description="ID of the problematic Sub-Goal")
    statut_echec: StatutEchecSystemique = Field(..., description="Type of systemic failure")
    critique_finale: str = Field(..., description="Meta-critique (v19+) summarizing the impasse")
    historique_echecs: List[Dict[str, Any]] = Field(default_factory=list, description="Logs of failed attempts for this Sub-Goal")
    # v22: certificate typing (systemic vs gesture failure) and hierarchy info
    type_certificat: Literal["SYSTEMIC_FAILURE", "GESTURE_FAILURE"] = Field(default="SYSTEMIC_FAILURE")
    gesture_level: Optional[int] = Field(default=None, description="Gesture level in case of gesture failure")
    gesture_id: Optional[str] = Field(default=None, description="Gesture identifier in case of gesture failure")


class TypeGesteORA(str, Enum):
    """
    Defines the nature of the theorematical Gesture proposed by the Consistoire.
    """
    MUTATION_AXIOMATIQUE = "MUTATION_AXIOMATIQUE"  # Creates a mutated interface
    LEMME_PONT = "LEMME_PONT"                      # Creates a bridging interface (lemma)
    ABANDON_DU_GESTE = "ABANDON_DU_GESTE"          # Initial Gesture is irrecoverable


class GesteORA(BaseModel):
    """
    Return directive from the Consistoire to the Tribunal.
    Contains new paradigm elements.
    """
    type_geste: TypeGesteORA = Field(..., description="Type of ORA Gesture proposed")
    nouvelle_interface: Optional[Interface] = Field(default=None, description="Created Interface object")
    nouvelle_ora_tache: Optional[ORATache] = Field(default=None, description="ORA Task instruction to execute")
    message_strategique: str = Field(..., description="Justification for the proposed Gesture")
    # v22: gesture level (1, 2, ...)
    level: Optional[int] = Field(default=None, description="Gesture level in the escalation hierarchy")
    # v30: GesteFormel source (pour Oracle Théorématique)
    geste_formel_source: Optional[Any] = Field(default=None, description="Source GesteFormel (MRD-v1) pour traçabilité et mapping théorématique")


class ResultatExecutionORA(BaseModel):
    """
    Transmission contract for the execution result of an ARO Task.
    Used by the Tribunal to inform the main loop and transmit any ARO Gesture.
    """
    succes_final: bool = Field(..., description="True if the ARO Task was fully validated")
    message: str = Field(..., description="Explanatory message for the result")
    geste_genere: Optional[GesteORA] = Field(default=None, description="ARO Gesture generated by the Consistoire if escalated")
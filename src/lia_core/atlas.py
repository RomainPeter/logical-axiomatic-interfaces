"""
Chargement et validation de l'Atlas des interfaces mathématiques.

Ce module charge le fichier Atlas.json et valide sa structure
pour créer une liste d'objets Interface utilisables par LIA.
"""

import json
import os
from typing import List, Dict, Any
from pathlib import Path
from loguru import logger

from .data_structures import Interface, Requirement, Guarantee, GuaranteeNature


class AtlasLoader:
    """Chargeur et validateur de l'Atlas des interfaces mathématiques."""
    
    def __init__(self, atlas_path: str = "Atlas.json"):
        """
        Initialise le chargeur avec le chemin vers le fichier Atlas.
        
        Args:
            atlas_path: Chemin vers le fichier Atlas.json
        """
        self.atlas_path = Path(atlas_path)
        self._interfaces: List[Interface] = []
        self._loaded = False
    
    def load_atlas(self) -> List[Interface]:
        """
        Charge et valide l'Atlas depuis le fichier JSON.
        
        Returns:
            Liste des interfaces chargées et validées
            
        Raises:
            FileNotFoundError: Si le fichier Atlas n'existe pas
            ValueError: Si la structure JSON est invalide
        """
        if self._loaded:
            return self._interfaces
        
        logger.info(f"Chargement de l'Atlas depuis {self.atlas_path}")
        
        if not self.atlas_path.exists():
            raise FileNotFoundError(f"Fichier Atlas non trouvé: {self.atlas_path}")
        
        try:
            with open(self.atlas_path, 'r', encoding='utf-8') as f:
                atlas_data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Erreur de parsing JSON dans {self.atlas_path}: {e}")
        
        if not isinstance(atlas_data, list):
            raise ValueError(f"L'Atlas doit être un tableau JSON, reçu: {type(atlas_data)}")
        
        logger.info(f"Chargement de {len(atlas_data)} interfaces depuis l'Atlas")
        
        self._interfaces = []
        for i, interface_data in enumerate(atlas_data):
            try:
                interface = self._parse_interface(interface_data)
                self._interfaces.append(interface)
                logger.debug(f"Interface {i+1}/{len(atlas_data)}: {interface.interface_id}")
            except Exception as e:
                logger.error(f"Erreur lors du parsing de l'interface {i+1}: {e}")
                logger.error(f"Données problématiques: {interface_data}")
                raise ValueError(f"Interface {i+1} invalide: {e}")
        
        self._loaded = True
        logger.info(f"Atlas chargé avec succès: {len(self._interfaces)} interfaces")
        
        return self._interfaces
    
    def _parse_interface(self, data: Dict[str, Any]) -> Interface:
        """
        Parse une interface depuis les données JSON.
        
        Args:
            data: Dictionnaire contenant les données de l'interface
            
        Returns:
            Objet Interface validé
        """
        # Validation des champs obligatoires
        required_fields = ['interface_id', 'description', 'requirements', 'guarantees']
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Champ obligatoire manquant: {field}")
        
        # Parse des requirements
        requirements = []
        for req_data in data['requirements']:
            requirement = self._parse_requirement(req_data)
            requirements.append(requirement)
        
        # Parse des guarantees
        guarantees = []
        for gar_data in data['guarantees']:
            guarantee = self._parse_guarantee(gar_data)
            guarantees.append(guarantee)
        
        return Interface(
            interface_id=data['interface_id'],
            description=data['description'],
            requirements=requirements,
            guarantees=guarantees
        )
    
    def _parse_requirement(self, data: Dict[str, Any]) -> Requirement:
        """
        Parse un requirement depuis les données JSON.
        
        Args:
            data: Dictionnaire contenant les données du requirement
            
        Returns:
            Objet Requirement validé
        """
        # Validation des champs obligatoires
        required_fields = ['id', 'description', 'type']
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Champ obligatoire manquant dans requirement: {field}")
        
        # Validation du type
        req_type = data['type']
        
        return Requirement(
            id=data['id'],
            description=data['description'],
            type=req_type,
            dependencies=data.get('dependencies'),
            cite=data.get('cite')
        )
    
    def _parse_guarantee(self, data: Dict[str, Any]) -> Guarantee:
        """
        Parse une guarantee depuis les données JSON.
        
        Args:
            data: Dictionnaire contenant les données de la guarantee
            
        Returns:
            Objet Guarantee validé
        """
        # Validation des champs obligatoires
        required_fields = ['id', 'description', 'type']
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Champ obligatoire manquant dans guarantee: {field}")
        
        # Validation du type
        gar_type = data['type']
        
        # Validation de la nature (nouveau champ)
        guarantee_nature = GuaranteeNature.PROPOSITIONAL  # Valeur par défaut
        if 'guarantee_nature' in data:
            try:
                guarantee_nature = GuaranteeNature(data['guarantee_nature'])
            except ValueError:
                logger.warning(f"Nature de guarantee invalide: {data['guarantee_nature']}, utilisation de PROPOSITIONAL")
        
        return Guarantee(
            id=data['id'],
            description=data['description'],
            type=gar_type,
            dependencies=data.get('dependencies'),
            cite=data.get('cite'),
            guarantee_nature=guarantee_nature
        )
    
    def get_interface_by_id(self, interface_id: str) -> Interface:
        """
        Récupère une interface par son ID.
        
        Args:
            interface_id: ID de l'interface recherchée
            
        Returns:
            Interface correspondante
            
        Raises:
            ValueError: Si l'interface n'est pas trouvée
        """
        if not self._loaded:
            self.load_atlas()
        
        for interface in self._interfaces:
            if interface.interface_id == interface_id:
                return interface
        
        raise ValueError(f"Interface non trouvée: {interface_id}")
    
    def get_interfaces_by_type(self, guarantee_type: str) -> List[Interface]:
        """
        Récupère toutes les interfaces contenant au moins une guarantee du type spécifié.
        
        Args:
            guarantee_type: Type de guarantee recherché
            
        Returns:
            Liste des interfaces correspondantes
        """
        if not self._loaded:
            self.load_atlas()
        
        matching_interfaces = []
        for interface in self._interfaces:
            for guarantee in interface.guarantees:
                if guarantee.type == guarantee_type:
                    matching_interfaces.append(interface)
                    break
        
        return matching_interfaces
    
    def get_all_interfaces(self) -> List[Interface]:
        """
        Retourne toutes les interfaces chargées.
        
        Returns:
            Liste de toutes les interfaces
        """
        if not self._loaded:
            self.load_atlas()
        
        return self._interfaces.copy()
    
    def add_interface(self, interface: Interface) -> None:
        """
        Ajoute dynamiquement une interface à l'Atlas (pour v5 - Consistoire).
        
        Args:
            interface: Interface à ajouter
        """
        # Vérifier si l'interface existe déjà
        for existing_iface in self._interfaces:
            if existing_iface.interface_id == interface.interface_id:
                logger.warning(f"Interface {interface.interface_id} existe déjà, remplacement...")
                self._interfaces.remove(existing_iface)
                break
        
        self._interfaces.append(interface)
        logger.info(f"Interface {interface.interface_id} ajoutée dynamiquement à l'Atlas")
    
    @property
    def interfaces(self) -> Dict[str, Interface]:
        """
        Retourne un dictionnaire des interfaces indexées par leur ID.
        Utilisé pour la compatibilité avec le Consistoire.
        
        Returns:
            Dictionnaire interface_id -> Interface
        """
        if not self._loaded:
            self.load_atlas()
        
        return {iface.interface_id: iface for iface in self._interfaces}
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Retourne des statistiques sur l'Atlas chargé.
        
        Returns:
            Dictionnaire contenant les statistiques
        """
        if not self._loaded:
            self.load_atlas()
        
        total_interfaces = len(self._interfaces)
        total_requirements = sum(len(iface.requirements) for iface in self._interfaces)
        total_guarantees = sum(len(iface.guarantees) for iface in self._interfaces)
        
        # Comptage par type de guarantee
        guarantee_type_counts = {}
        for interface in self._interfaces:
            for guarantee in interface.guarantees:
                guarantee_type_counts[guarantee.type] = guarantee_type_counts.get(guarantee.type, 0) + 1
        
        return {
            'total_interfaces': total_interfaces,
            'total_requirements': total_requirements,
            'total_guarantees': total_guarantees,
            'guarantee_type_counts': guarantee_type_counts,
            'atlas_path': str(self.atlas_path)
        }

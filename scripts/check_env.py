"""Vérifie les variables d'environnement Azure Foundry"""
import os
from dotenv import load_dotenv

load_dotenv()

endpoint = os.getenv("AZURE_FOUNDRY_ENDPOINT")
deployment = os.getenv("AZURE_FOUNDRY_DEPLOYMENT")
api_key = os.getenv("AZURE_FOUNDRY_API_KEY")

print("Variables d'environnement Azure Foundry:")
print(f"AZURE_FOUNDRY_ENDPOINT: {endpoint}")
print(f"AZURE_FOUNDRY_DEPLOYMENT: {deployment}")
if api_key:
    print(f"AZURE_FOUNDRY_API_KEY: {api_key[:10]}...{api_key[-4:] if len(api_key) > 14 else '****'} (length: {len(api_key)})")
else:
    print("AZURE_FOUNDRY_API_KEY: (non défini)")

print("\nInstructions:")
print("1. Vérifiez que l'endpoint est bien celui du DÉPLOIEMENT MAI-DS-R1")
print("2. Vérifiez que la clé API est bien celle du DÉPLOIEMENT (pas du projet)")
print("3. Dans le portail Azure, allez sur:")
print("   Azure AI Foundry > Votre Projet > Déploiements + point de terminaison > MAI-DS-R1")
print("   Copiez l'endpoint et la clé API depuis cette page spécifique")


# Audit des Failles - Architecture v25

## Date : 2025-10-31
## Scope : Analyse des logs et codebase pour identifier les vulnérabilités

---

## 1. Failles Identifiées par Analyse des Logs

### 1.1. Problèmes Historiques (Résolus ou Hors Scope)

**Source** : `logs/lia_error.log`

- **Erreurs de parsing d'interfaces** (oct 28) : Types invalides dans Atlas.json (ex: `Set<Vertex>`) - Résolu
- **Erreurs Pydantic** (oct 29) : `model_dump_json()` avec `ensure_ascii` - Probablement résolu dans versions récentes
- **Mappings manquants** : Erreurs répétées de "Mapping manquant" pour garanties axiomatiques - Symptôme d'un problème plus profond

### 1.2. Failles Actuelles Potentielles

#### A. Parsing Payload Partiel (Critique - RÉSOLU dans CORRECTIONS_APORIE_V26.md)

**Témoignage** : Log du 31 oct 20:47:44
```
[Tribunal v25] Conversion GesteFormel → GesteORA: Implémentation partielle. 
Le payload n'est pas encore parsé pour créer une Interface/ORATache automatique.
```

**Statut** : ✅ CORRIGÉ dans `tribunal.py` avec `_parser_payload_interface()`

#### B. Absence de Validation Post-Parsing

**Problème** : Après parsing du payload, aucune validation que l'Interface créée est :
- Valide structurellement (requirements/guarantees non vides)
- Cohérente avec l'Atlas existant (pas de conflits d'IDs)
- Utilisable par la Phase 4 (réfutation)

**Impact** : Risque d'injection d'interfaces invalides dans l'Atlas

**Localisation** : `src/lia_components/tribunal.py:_convertir_geste_formel_en_geste_ora()`

#### C. Gestion d'Erreurs LLM Incomplète

**Problème** : Si l'appel LLM échoue (timeout, réseau, quota), les exceptions sont catchées mais :
- Pas de retry automatique avec backoff
- Pas de fallback vers un modèle alternatif
- Pas de distinction entre erreurs récupérables et non-récupérables

**Localisation** :
- `src/lia_components/mrd_v1_implement.py:_phase_5a_analyse_diagrammatique()`
- `src/lia_components/mrd_v1_implement.py:_phase_5b_formalisation_geste()`

#### D. Race Conditions Potentielles

**Problème** : Si plusieurs gestes sont générés simultanément (multi-threading futur), l'ajout à l'Atlas n'est pas thread-safe :
```python
self.atlas.add_interface(nouvelle_interface)  # Pas de lock
```

**Impact** : Corruption possible de l'Atlas en cas de parallélisation

**Localisation** : `src/lia_components/tribunal.py:_convertir_geste_formel_en_geste_ora()`

#### E. Validation Phase 5a Trop Permissive

**Problème** : Le seuil de 50 caractères est trop bas. Une analyse de 51 caractères peut être acceptée alors qu'elle est inutile.

**Exemple** : "L'ellipse logique est X. Diagramme: Y. Fécondité: Z." = Accepté mais probablement inutile

**Localisation** : `src/lia_components/mrd_v1_implement.py:generer_geste_theorique()`

#### F. Extraction de Contre-Exemples Fragile

**Problème** : `_extraire_contre_exemples()` utilise des regex patterns qui peuvent :
- Manquer des contre-exemples non-standard
- Extraire des faux positifs
- Échouer silencieusement (pas de validation)

**Localisation** : `src/lia_components/tribunal.py:_extraire_contre_exemples()`

---

## 2. Failles Potentielles par Analyse du Code

### 2.1. Performance

#### A. Pas de Caching

**Problème** :
- Les prompts sont reconstruits à chaque appel (même contenu)
- L'Atlas est rechargé à chaque fois (pas de cache de chargement)
- Les extractions de contre-exemples sont refaites même si l'historique est identique

**Impact** : Latence inutile, consommation de tokens LLM

#### B. Appels LLM Séquentiels

**Problème** : Phase 5a et Phase 5b sont appelées séquentiellement. Si elles étaient indépendantes, on pourrait paralléliser (mais elles ne le sont pas - Phase 5b dépend de 5a).

**Note** : Ce n'est pas vraiment une faille, mais une limitation d'architecture.

### 2.2. Robustesse

#### A. Pas de Timeout Explicite

**Problème** : Les appels LLM n'ont pas de timeout explicite. Si l'API est lente, l'application peut bloquer indéfiniment.

**Localisation** : `src/lia_components/consistoire.py:LLMClient.call()`

#### B. Gestion d'Erreurs Incohérente

**Problème** : Certaines méthodes lèvent des exceptions, d'autres retournent `ABANDON_DU_GESTE`. Pas de stratégie unifiée.

**Exemples** :
- `_phase_5a_analyse_diagrammatique()` : Lève `RuntimeError` si LLM échoue
- `generer_geste_theorique()` : Retourne `ABANDON_DU_GESTE` si Phase 5a échoue

#### C. Pas de Validation de Budget Temps

**Problème** : Le Tribunal ne vérifie pas si le budget temps est dépassé avant d'appeler le MRD-v1. Un appel LLM lent peut dépasser le budget.

**Localisation** : `src/lia_components/tribunal.py:_declencher_escalade_cumulee()`

### 2.3. Tests

#### A. Pas de Tests Unitaires pour Parsing

**Problème** : Les méthodes de parsing (`_parser_payload_interface`, `_parser_interface_json`, `_parser_interface_text`) ne sont pas testées unitairement.

**Risque** : Régressions silencieuses lors de modifications

#### B. Harnais de Validation Limité

**Problème** : `validate_mrd_v1.py` teste seulement un cas (l'impasse historique). Pas de tests de :
- Payloads malformés
- Formats non-standard
- Erreurs LLM simulées

---

## 3. Failles Potentielles par Scénarios d'Échec

### 3.1. Scénario : LLM SOTA Indisponible

**Test** : Que se passe-t-il si `o4-mini` est down ?

**Comportement Actuel** :
1. `LLMClient.call()` échoue → Exception levée
2. `_phase_5a_analyse_diagrammatique()` catch → Lève `RuntimeError`
3. `generer_geste_theorique()` catch → Retourne `ABANDON_DU_GESTE`
4. Tribunal reçoit `ABANDON_DU_GESTE` → Fallback vers Consistoire si disponible

**Verdict** : ✅ Gestion correcte, mais pas de retry automatique

### 3.2. Scénario : Payload Invalide

**Test** : Que se passe-t-il si le payload est `"invalid payload"` ?

**Comportement Actuel** :
1. `_parser_payload_interface()` essaie JSON → Échoue
2. Essaie format .iface → Échoue (regex ne matche pas)
3. Retourne `None`
4. `_convertir_geste_formel_en_geste_ora()` crée GesteORA minimal avec payload dans `message_strategique`

**Verdict** : ⚠️ Gestion partielle - Le geste est transmis mais non utilisable

### 3.3. Scénario : Atlas Complet (Pas de Mémoire)

**Test** : Que se passe-t-il si l'Atlas a déjà 10000 interfaces ?

**Comportement Actuel** : `atlas.add_interface()` ajoute sans vérifier de limite

**Verdict** : ⚠️ Pas de protection contre la saturation mémoire

### 3.4. Scénario : Phase 5a Vide Mais > 50 Caractères

**Test** : Que se passe-t-il si Phase 5a retourne "A" * 51 ?

**Comportement Actuel** :
1. Validation passe (> 50 caractères)
2. Phase 5b est appelée avec analyse inutile
3. Probable échec de Phase 5b ou geste inutile généré

**Verdict** : ⚠️ Validation insuffisante

---

## 4. Résumé des Failles Critiques à Corriger

### Priorité 1 (Bloquant)
1. ❌ Validation post-parsing d'Interface
2. ❌ Timeout explicite pour appels LLM
3. ❌ Tests unitaires pour parsing

### Priorité 2 (Important)
4. ⚠️ Amélioration validation Phase 5a (seuil + qualité)
5. ⚠️ Retry automatique avec backoff pour LLM
6. ⚠️ Thread-safety pour `add_interface()` si parallélisation future

### Priorité 3 (Amélioration)
7. 💡 Caching des prompts et extractions
8. 💡 Validation budget temps avant MRD-v1
9. 💡 Extension du harnais de validation

---

## 5. Plan d'Action Recommandé

### Phase 1 : Robustesse (Priorité 1)
- Ajouter validation post-parsing Interface
- Implémenter timeouts explicites LLM
- Créer tests unitaires parsing

### Phase 2 : Optimisation (Priorité 2)
- Améliorer validation Phase 5a
- Implémenter retry avec backoff
- Préparer thread-safety

### Phase 3 : Performance (Priorité 3)
- Implémenter caching
- Ajouter instrumentation performance
- Étendre harnais validation


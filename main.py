"""
Main entry point for LIA (Logic-Informed Assistant) - Graph Theory testbed.

This script exercises the full LIA loop on a concrete mathematical problem
with preloaded concepts to bypass LLM extraction variability.
"""

import sys
import os
import time
from typing import Optional, Set, Any
from loguru import logger
from pathlib import Path
import json
from tqdm import tqdm

# Configuration de l'encodage UTF-8 pour Windows
if sys.platform == 'win32':
    # Forcer l'encodage UTF-8 pour stdout et stderr
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    # Définir la variable d'environnement
    os.environ['PYTHONIOENCODING'] = 'utf-8'


def print_lai_header_iso(use_color: bool = True, depth: int = 5) -> None:
    BOLD  = "\033[1m"
    RESET = "\033[0m"
    def col256(n: int) -> str:
        return f"\033[38;5;{n}m"

    # Palette chaude claire → sombre
    warm = [220, 214, 208, 202, 196]

    # Lettres "LAI" (face frontale)
    L = [
        "██      ",
        "██      ",
        "██      ",
        "██      ",
        "██      ",
        "████████",
    ]
    A = [
        "   ████   ",
        "  ██  ██  ",
        " ██    ██ ",
        " ████████ ",
        " ██    ██ ",
        " ██    ██ ",
    ]
    I = [
        " ██████ ",
        "   ██   ",
        "   ██   ",
        "   ██   ",
        "   ██   ",
        " ██████ ",
    ]

    base = [L[i] + "  " + A[i] + "  " + I[i] for i in range(len(L))]
    h = len(base)
    w = max(len(row) for row in base)

    depth = max(1, int(depth))
    canvas_h = h + (depth - 1)
    canvas_w = w + 2 * (depth - 1)
    canvas = [[" " for _ in range(canvas_w)] for _ in range(canvas_h)]

    shade_levels = ["░", "▒", "▓"]
    DIM = "\033[2m"
    def shade_for(d: int) -> str:
        if depth == 1:
            return "█"
        r = d / (depth - 1)
        return shade_levels[0] if r < 0.34 else (shade_levels[1] if r < 0.67 else shade_levels[2])

    def paint(r: int, c: int, ch: str) -> None:
        if 0 <= r < canvas_h and 0 <= c < canvas_w:
            canvas[r][c] = ch

    # Fond → avant pour recouvrement
    for d in range(depth):
        row_off = d
        col_off = 2 * (depth - 1 - d)
        sh = shade_for(d)
        # Arrière-plan: faible saturation (DIM + pas de couleur) ; Avant: couleur chaude forte
        if d < depth - 1:
            color_prefix = DIM if use_color else ""
            color_suffix = RESET if use_color else ""
            glyph = sh
        else:
            color_idx = warm[-1]
            color_prefix = (BOLD + col256(color_idx)) if use_color else ""
            color_suffix = RESET if use_color else ""
            glyph = "█"
        for r, line in enumerate(base):
            for c, ch in enumerate(line):
                if ch != " ":
                    paint(r + row_off, c + col_off, f"{color_prefix}{glyph}{color_suffix}")

    # Activer ANSI sous Windows
    if sys.platform == 'win32':
        try:
            os.system("")
        except Exception:
            pass

    # Imprimer lettres
    for ln in ["".join(row) for row in canvas]:
        print(ln)

    # Sous-titres centrés
    width = canvas_w
    def center_line(txt: str, color_code: int) -> None:
        pad = max(0, (width - len(txt)) // 2)
        prefix = (BOLD + col256(color_code)) if use_color else ""
        suffix = RESET if use_color else ""
        print(" " * pad + prefix + txt + suffix)

    center_line("Logical Axiomatic Interfaces", 214)
    center_line("A mathematical discovery engine.", 208)

    # Frise Tetris stylisée
    def render_segments(segments):
        parts = []
        for cc, seg in segments:
            if cc is None or not use_color:
                parts.append(seg)
            else:
                parts.append(BOLD + col256(cc) + seg + RESET)
        return "".join(parts)

    row1_segments = [
        (None, " " * 3),
        (208, "⬢⬢"), (None, " "),
        (214, "⬢⬢⬢"), (None, " " * 3),
        (196, "⬢⬢"), (None, "  "),
        (201, "⬢"),
    ]
    row2_segments = [
        (None, " " * 5),
        (220, "⬢⬢⬢"), (None, " "),
        (205, "⬢⬢"), (None, "  "),
        (208, "⬢⬢⬢"),
    ]

    def visible_len(segments) -> int:
        return sum(len(seg) for _, seg in segments)
    r1_len, r2_len = visible_len(row1_segments), visible_len(row2_segments)
    pad1 = max(0, (width - r1_len) // 2)
    pad2 = max(0, (width - r2_len) // 2)
    print(" " * pad1 + render_segments(row1_segments))
    print(" " * pad2 + render_segments(row2_segments))
    print()

from src.lia_core.data_structures import ProblemDescription, LIAConfig
from src.lia_components.oracle import Oracle
from src.lia_components.tribunal import Tribunal
from src.lia_components.consistoire import Consistoire, LLMClient
from src.lia_core.small_headers import line_gesture, line_lever


def setup_logging():
    """Configure the logging system."""
    logger.remove()  # Supprime la configuration par défaut
    
    # Teinte brune pour INFO (au lieu de vert)
    try:
        logger.level("INFO", color="<fg #A0522D>")  # brown-ish
    except Exception:
        pass

    # Console sink — INFO level to avoid hiding progress bars
    logger.add(
        sys.stdout,
        format="\033[38;5;130m{time:YYYY-MM-DD HH:mm:ss}\033[0m | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO",  # Réduit à INFO pour laisser les barres visibles
        colorize=True
    )
    
    # Configuration pour les fichiers de log
    logger.add(
        "logs/lia_debug.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days"
    )
    
    logger.add(
        "logs/lia_error.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="ERROR",
        rotation="10 MB",
        retention="30 days"
    )


def bullet_orange(msg: str) -> str:
    """Orange ⬢⬢⬢ prefix for section titles."""
    return f"\033[38;5;208m⬢⬢⬢\033[0m {msg}"


def create_graph_theory_problem() -> ProblemDescription:
    """
    Create the ProblemDescription for a graph theory problem,
    aligned with available LIA interfaces.
    """
    problem_id = "graph_connectivity_problem_v1"
    
    # Description sémantiquement dense, conçue pour
    # correspondre aux interfaces de théorie des graphes disponibles
    description = """
    Graph connectivity problem.
    Let G be a graph with n vertices and minimum degree δ(G) ≥ 3.
    We want to prove that G contains a cycle of length at least δ(G)+1.
    The problem involves analyzing graph structure,
    connectivity properties, paths and cycles,
    and the relation between minimum degree and cycle length.
    Key concepts: graph, vertices, edges, minimum degree, cycles,
    connectivity, paths, Dirac's theorem.
    """
    
    # Pré-chargement des concepts pour contourner l'échec d'extraction LLM
    # et tester directement le mapping de l'Oracle
    concepts = {
        "graph_G": "A graph G with n vertices, candidate for the Graph object required by graph-theory interfaces.",
        "min_degree_delta": "Minimum degree δ(G) ≥ 3, a property of graph G.",
        "cycle_length": "Length of cycles in the graph, a property to analyze.",
        "connectivity_property": "Connectivity property of graph G.",
        "dirac_theorem_hint": "Semantic hint for Dirac's theorem and cycles."
    }
    
    return ProblemDescription(
        problem_id=problem_id,
        description=description,
        concepts=concepts
    )


def initialize_components(config: LIAConfig) -> tuple[Oracle, Tribunal, Optional[Any], Optional[Any]]:
    """
    Initialize LIA core components (v25 with MRD-v1).
    
    v25 : Migration du Consistoire (v5) vers le Module de Re-Diagrammation Théorématique (MRD-v1).
    Le MRD-v1 implémente la Voie 2 (L'Enrichissement du Geste) pour éviter les tautologies.
    """
    logger.info("Initializing LIA components (v25 - MRD-v1 Integration)...")
    
    try:
        # Initialize Oracle (v15)
        logger.info("Initializing Oracle (v15)...")
        oracle = Oracle(atlas_path="Atlas.json", embedding_model=config.embedding_model_name)
        logger.info("Oracle (v15) initialized successfully")
        
        # Initialize Oracle Théorématique (v30) - pour interprétation des gestes MRD-v1
        oracle_theorematique = None
        try:
            logger.info("Initializing Oracle Théorématique (v30)...")
            from src.lia_components.oracle_theorematique import OracleTheorematique
            from src.lia_components.consistoire import LLMClient
            
            llm_sota_v30 = LLMClient()  # Agent SOTA pour l'Oracle v30
            oracle_theorematique = OracleTheorematique(llm_client=llm_sota_v30)
            logger.info("Oracle Théorématique (v30) initialized successfully")
            logger.info("✓ Architecture v30 active : Mapping Théorématique pour gestes MRD-v1")
        except ImportError as e:
            logger.warning(f"Oracle v30 unavailable: {e}")
        except Exception as e:
            logger.warning(f"Failed to initialize Oracle v30: {e}")
        
        # Initialize MRD-v1 (Module de Re-Diagrammation Théorématique)
        logger.info("Initializing MRD-v1 (Module de Re-Diagrammation Théorématique)...")
        mrd_module = None
        try:
            from src.lia_components.mrd_v1_implement import MRD_v1_Implement
            from src.lia_components.consistoire import LLMClient
            
            llm_sota = LLMClient()  # Agent SOTA (meta-llama/llama-4-maverick-17b-128e-instruct) - uses environment variables by default
            mrd_module = MRD_v1_Implement(llm_client=llm_sota)
            logger.info("MRD-v1 initialized successfully")
            logger.info("✓ Architecture v25 active : Geste Scindé (Phase 5a → Phase 5b)")
        except ImportError as e:
            logger.error(f"Failed to import MRD-v1 modules: {e}")
            logger.warning("Falling back to Consistoire (v5) - not recommended")
            mrd_module = None
        except Exception as e:
            logger.error(f"Failed to initialize MRD-v1: {e}")
            logger.warning("Falling back to Consistoire (v5) - not recommended")
            mrd_module = None
        
        # Fallback : Initialize Consistoire (v5) si MRD-v1 n'est pas disponible
        consistoire = None
        if mrd_module is None:
            logger.warning("MRD-v1 unavailable, attempting fallback to Consistoire (v5)...")
            try:
                from src.lia_components.consistoire import Consistoire, LLMClient as LLMClientConsistoire
                llm_sota_fallback = LLMClientConsistoire()
                consistoire = Consistoire(atlas=oracle.atlas_loader, llm_client=llm_sota_fallback)
                logger.warning("Consistoire (v5) initialized as fallback - Migration vers MRD-v1 recommandée")
            except Exception as e:
                logger.error(f"Failed to initialize Consistoire fallback: {e}")
                logger.error("Meta-recursion disabled - no MRD-v1 and no Consistoire available")
        
        # Initialize Tribunal with MRD-v1 (v25) or Consistoire fallback (v5)
        if mrd_module is not None:
            logger.info("Initializing Tribunal (v25 - with MRD-v1)...")
            tribunal = Tribunal(
                atlas=oracle.atlas_loader,
                max_budget_seconds=config.max_budget_seconds,
                max_retries=config.max_retries,
                mrd_module=mrd_module  # Injection du MRD-v1 (v25)
            )
            logger.info("Tribunal initialized successfully with MRD-v1 (v25)")
        else:
            logger.warning("Initializing Tribunal (v5 - with Consistoire fallback)...")
            tribunal = Tribunal(
                atlas=oracle.atlas_loader,
                max_budget_seconds=config.max_budget_seconds,
                max_retries=config.max_retries,
                consistoire=consistoire  # Fallback : Injection du Consistoire (v5)
            )
            logger.warning("Tribunal initialized with Consistoire (v5) - NOT RECOMMENDED")
        
        return oracle, tribunal, mrd_module, oracle_theorematique
        
    except Exception as e:
        logger.error(f"Error initializing components: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise RuntimeError(f"Initialization failed: {e}")


def run_collatz_test(oracle: Oracle, tribunal: Tribunal, problem: ProblemDescription, max_budget_seconds: float = 300.0, oracle_theorematique: Optional[Any] = None) -> Optional[dict]:
    """
    Execute the LIA test loop on the graph theory problem.
    Returns a result dict or None on failure.
    """
    start_time = time.time()
    failed_task_ids = set()
    max_cycles = 3  # Nombre maximum de cycles LIA
    
    # v25: Métriques de performance
    performance_metrics = {
        'oracle_calls': 0,
        'oracle_duration': 0.0,
        'tribunal_calls': 0,
        'tribunal_duration': 0.0,
        'mrd_calls': 0,
        'mrd_duration': 0.0,
        'total_llm_calls': 0,
    }

    # Persistence: load previous state if available
    state_path = Path("logs/lia_state.json")
    start_cycle = 1
    try:
        data = tribunal.load_state()
        if data:
            prev_failed = data.get('failed_task_ids') or []
            prev_cycle = data.get('current_cycle') or 0
            failed_task_ids.update(prev_failed)
            # Do not start beyond max cycles
            start_cycle = min(max(1, int(prev_cycle) + 1), max_cycles)
            logger.info(f"Resuming from cycle {start_cycle}")
    except Exception as e:
        logger.debug(f"No previous state to load: {e}")
    
    # Progress bar for LIA cycles
    cycles_progress = tqdm(
        range(start_cycle, max_cycles + 1),
        desc="LIA Cycles",
        unit="cycle",
        position=0,
        leave=True,
        file=sys.stdout,
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} cycles [{elapsed}<{remaining}]',
        dynamic_ncols=True,
        disable=False
    )
    
    for current_cycle in cycles_progress:
        cycles_progress.set_description(f"Cycle {current_cycle}/{max_cycles}")
        tqdm.write(f"--- LIA Cycle {current_cycle}/{max_cycles} ---")
        
        try:
            # === PHASE 2: Oracle Planner ===
            tqdm.write("[Phase 2] Oracle planner scans interfaces...")
            oratache = oracle.generer_ora_tache(problem, failed_task_ids)
            
            if oratache is None:
                tqdm.write("[Phase 2] Failed. Oracle found no relevant, untested ORA-Task.")
                tqdm.write(f"   (Confidence threshold: {oracle.min_confidence_threshold if hasattr(oracle,'min_confidence_threshold') else 'n/a'})")
                # Save state even if nothing was found
                tribunal.save_state({'failed_task_ids': list(failed_task_ids), 'current_cycle': current_cycle})
                continue
            
            tqdm.write(f"[Phase 2] ORA-Task generated: {oratache.interface.interface_id}")
            tqdm.write(f"   -> Confidence: {oratache.confidence_score:.3f} | Mappings: {len(oratache.concept_mappings)}")
            
            failed_task_ids.add(oratache.interface.interface_id)  # mark as attempted
            
            # === PHASE 3: Tribunal Executor (v5 - Corollarial + Meta-Recursive) ===
            tqdm.write(f"[Phase 3 v5] Tribunal-Executor receives Task '{oratache.interface.interface_id}'...")
            
            # v7: local queue for ORA tasks
            from src.lia_core.data_structures import ResultatExecutionORA
            ora_tache_queue = [(oratache, False)]
            while ora_tache_queue:
                tache_actuelle, from_geste = ora_tache_queue.pop(0)
                # v15: If task originates from a Gesture or lacks mappings, call Oracle Phase 2.5 first
                if from_geste or not tache_actuelle.concept_mappings:
                    tqdm.write(f"[Main v15] ARO-Task '{tache_actuelle.interface.interface_id}' without mappings detected. Calling Oracle Phase 2.5...")
                    oracle_start = time.time()
                    performance_metrics['oracle_calls'] += 1
                    tache_actuelle = oracle.generate_mappings_for_task(tache_actuelle, problem)
                    performance_metrics['oracle_duration'] += time.time() - oracle_start
                    if not tache_actuelle.concept_mappings:
                        # v30: Si l'Oracle v15 échoue pour un geste, on continue quand même
                        # Le mapping théorématique sera fait par l'Oracle v30 après que le Tribunal ait généré le geste
                        if from_geste:
                            tqdm.write(f"[Main v30] Oracle v15 failed for gesture task '{tache_actuelle.interface.interface_id}'. Proceeding - Oracle v30 will map after gesture generation.")
                        else:
                            tqdm.write(f"[Main v15] Oracle failed to map the new ARO-Task '{tache_actuelle.interface.interface_id}'. Dropping it.")
                            tribunal.save_state({'failed_task_ids': list(failed_task_ids), 'current_cycle': current_cycle})
                            continue
                # Note: LEVER header is handled at the start of Phase 3b in the Tribunal
                tqdm.write(f"[Phase 3 v7] Tribunal processing: {tache_actuelle.interface.interface_id}")
                tribunal_start = time.time()
                performance_metrics['tribunal_calls'] += 1
                res: ResultatExecutionORA = tribunal.execute_ora_tache(tache_actuelle, budget=max_budget_seconds)
                performance_metrics['tribunal_duration'] += time.time() - tribunal_start
                
                # v25: Détecter les appels MRD-v1 (via les gestes générés)
                if res.geste_genere:
                    performance_metrics['mrd_calls'] += 1
                    logger.info(f"[Performance] MRD-v1 a été appelé (geste: {res.geste_genere.type_geste})")
                
                tribunal.save_state({'failed_task_ids': list(failed_task_ids), 'current_cycle': current_cycle})
                if res.succes_final:
                    tqdm.write(f"LIA SUCCESS! ARO-Task {tache_actuelle.interface.interface_id} fully validated.")
                    try:
                        state_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    cycles_progress.close()
                    return {
                        'success': True,
                        'cycle': current_cycle,
                        'total_time': time.time() - start_time
                    }
                else:
                    if res.geste_genere and res.geste_genere.nouvelle_ora_tache:
                        nouv = res.geste_genere.nouvelle_ora_tache
                        # v22: enrichir métadonnées de geste
                        level = res.geste_genere.level if hasattr(res.geste_genere, 'level') else None
                        if level is None:
                            level = 1 if not getattr(tache_actuelle, 'gesture_level', None) else (tache_actuelle.gesture_level + 1)
                        nouv.gesture_level = level
                        nouv.gesture_parent_id = getattr(tache_actuelle.interface, 'interface_id', None)
                        
                        # v30: Si c'est un geste MRD-v1 et que l'Oracle v30 est disponible, mapper théorématiquement
                        if oracle_theorematique and hasattr(res.geste_genere, 'geste_formel_source') and res.geste_genere.geste_formel_source:
                            geste_formel = res.geste_genere.geste_formel_source
                            tqdm.write(f"[Main v30] Geste MRD-v1 détecté. Utilisation de l'Oracle Théorématique (v30) pour mapping...")
                            oracle_v30_start = time.time()
                            try:
                                nouv = oracle_theorematique.mapper_ora_tache(nouv, geste_formel, problem)
                                if nouv.concept_mappings:
                                    tqdm.write(f"[Main v30] ✅ Mapping théorématique réussi: {len(nouv.concept_mappings)} mapping(s)")
                                else:
                                    tqdm.write(f"[Main v30] ⚠️  Mapping théorématique échoué - aucune correspondance trouvée")
                            except Exception as e:
                                logger.error(f"[Main v30] Erreur lors du mapping théorématique: {e}")
                                tqdm.write(f"[Main v30] ❌ Erreur Oracle v30: {e}")
                            performance_metrics['oracle_duration'] += time.time() - oracle_v30_start
                        
                        tqdm.write(f"[Main v7] ARO-Gesture received (level {level}). Injecting: {nouv.interface.interface_id}")
                        ora_tache_queue.insert(0, (nouv, True))
                        continue
                    else:
                        tqdm.write(f"LIA FAILURE. ARO-Task {tache_actuelle.interface.interface_id} failed. Reason: {res.message}")
                        break
        
        except Exception as e:
            logger.error(f"Error during cycle {current_cycle}: {e}")
            import traceback
            logger.error(f"Error details: {traceback.format_exc()}")
            # Save state even on exception
            tribunal.save_state({'failed_task_ids': list(failed_task_ids), 'current_cycle': current_cycle})
            continue
    
    total_duration = time.time() - start_time
    
    # v25: Logger les métriques de performance
    logger.info("=" * 80)
    logger.info("MÉTRIQUES DE PERFORMANCE")
    logger.info("=" * 80)
    logger.info(f"Durée totale: {total_duration:.2f}s")
    logger.info(f"Oracle: {performance_metrics['oracle_calls']} appels, {performance_metrics['oracle_duration']:.2f}s")
    logger.info(f"Tribunal: {performance_metrics['tribunal_calls']} appels, {performance_metrics['tribunal_duration']:.2f}s")
    logger.info(f"MRD-v1: {performance_metrics['mrd_calls']} appels")
    logger.info("=" * 80)
    
    logger.error("All attempts failed")
    return {
        'success': False,
        'error': 'All attempts failed',
        'cycles': max_cycles,
        'total_time': total_duration,
        'performance_metrics': performance_metrics
    }


def main():
    """Main function for LIA - Graph Theory test."""
    # Logging setup
    setup_logging()
    # Stylized header (LAI axonometric)
    print_lai_header_iso(use_color=True, depth=5)
    # (header already printed at start)
    
    logger.info(bullet_orange("LIA START - GRAPH THEORY TEST"))
    
    try:
        # Purge previous state to avoid blocked resume (cycle/max or failed_task_ids)
        try:
            Path("logs/lia_state.json").unlink(missing_ok=True)
        except Exception:
            pass
        
        # Test configuration with lower threshold
        config = LIAConfig()
        config.min_confidence_threshold = 0.1  # Seuil réduit comme suggéré
        logger.info(f"Config: {config}")
        
        # Initialize components (v25 - MRD-v1)
        oracle, tribunal, mrd_module, oracle_theorematique = initialize_components(config)
        
        # Display stats
        logger.info(bullet_orange("COMPONENT STATS"))
        oracle_stats = oracle.get_statistics()
        tribunal_stats = tribunal.get_statistics()
        
        logger.info(f"Oracle: {oracle_stats['total_interfaces']} interfaces, "
                   f"embedding model: {oracle_stats['embedding_model']}, "
                   f"LLM available: {oracle_stats['llm_client_available']}")
        logger.info(f"Tribunal: max budget {tribunal_stats['max_budget_seconds']}s, "
                   f"max retries: {tribunal_stats['max_retries']}")
        
        # Create graph theory problem
        logger.info(bullet_orange("INJECT GRAPH THEORY PROBLEM"))
        problem = create_graph_theory_problem()
        
        logger.info(f"Problem created: {problem.problem_id}")
        logger.info(f"Description: {problem.description[:100]}...")
        logger.info(f"Preloaded concepts: {list(problem.concepts.keys())}")
        
        # Execute graph theory test
        logger.info(bullet_orange("START GRAPH THEORY TEST"))
        result = run_collatz_test(oracle, tribunal, problem, max_budget_seconds=config.max_budget_seconds, oracle_theorematique=oracle_theorematique)
        
        if result:
            if result['success']:
                logger.success("LIA succeeded on the graph theory test!")
            else:
                logger.error(f"LIA failed the graph theory test: {result.get('error', 'Unknown error')}")
            
            # v25: Sauvegarder métriques de performance si disponibles
            if 'performance_metrics' in result:
                metrics_path = Path("logs/performance_metrics.json")
                with open(metrics_path, 'w', encoding='utf-8') as f:
                    json.dump(result['performance_metrics'], f, indent=2, ensure_ascii=False)
                logger.info(f"Métriques de performance sauvegardées dans {metrics_path}")
        else:
            logger.error("LIA could not process the graph theory problem")
        
        logger.info(bullet_orange("END GRAPH THEORY TEST"))
        
    except Exception as e:
        logger.error(f"Fatal error in LIA: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
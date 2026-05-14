"""
Clinical Insight Bot — Preoperative Comorbidity Retrieval Experiment

(a) Dataset: Synthetic clinical notes corpus generated deterministically using
    numpy random seed. Gold-standard comorbidity annotations are generated
    programmatically. MMLU-style medical QA, Alpaca-style instruction pairs,
    and HellaSwag-style commonsense completions are all synthesized locally
    without network access.

(b) Distribution shift: Evaluation includes two regimes:
    - STANDARD: notes with clear, explicit comorbidity mentions
    - NOISY: notes with abbreviated, ambiguous, or indirect mentions
    This tests robustness of retrieval methods under realistic clinical variation.

(c) Model architecture: Lightweight TF-IDF + logistic regression classifier
    (no GPU needed) for the LLM-proxy; BM25 for sparse retrieval; cosine
    similarity over TF-IDF vectors for dense retrieval; RRF for hybrid fusion.
    The "generation" component is a template-based extractor that scores
    candidate comorbidities against retrieved context using token overlap.

(d) Training protocol: TF-IDF vectorizer fitted on corpus chunks, logistic
    regression with max_iter=200, C=1.0. Seeds: [0, 1, 2]. No GPU required.

(e) Evaluation protocol: 80/20 train/test split of gold annotations.
    Metrics: Precision, Recall, F1 (macro), Exact Match, MAP, Hallucination Rate.
    Primary metric: F1 (macro) across comorbidity categories.

METRIC DEFINITION:
  METRIC NAME: f1_macro
  DIRECTION: higher is better
  UNITS/SCALE: 0.0 to 1.0 (harmonic mean of precision and recall)
  FORMULA: 2 * precision * recall / (precision + recall), macro-averaged across categories
  AGGREGATION: mean over all test records, then mean over seeds
"""

import subprocess
import sys

def install_dependencies():
    """Install required dependencies if not already available."""
    required = ['numpy', 'scikit-learn']
    for package in required:
        try:
            __import__(package if package != 'scikit-learn' else 'sklearn')
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', package, '-q'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"Installed {package}.")

install_dependencies()

import numpy as np
import json
import time
import math
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')

# ── Hyperparameters ──────────────────────────────────────────────────────────
HYPERPARAMETERS = {
    'seeds': [0, 1, 2],
    'n_corpus_chunks': 500,
    'n_gold_records_train': 160,
    'n_gold_records_test': 40,
    'chunk_size_words': 60,
    'top_k_dense': 5,
    'top_k_sparse': 5,
    'top_k_hybrid': 5,
    'rrf_k': 60,
    'tfidf_max_features': 2000,
    'lr_C': 1.0,
    'lr_max_iter': 200,
    'time_budget_seconds': 270,
    'noise_level_standard': 0.0,
    'noise_level_noisy': 0.4,
    'n_comorbidity_categories': 10,
    'lora_rank_proxy': 16,       # proxy: controls feature subset size in LoRA-like method
    'full_ft_features': 2000,    # all TF-IDF features used in full fine-tuning
    'lora_ft_features': 320,     # reduced feature set (rank-16 proxy = 16% of 2000)
}

SEEDS = [0, 1, 2]
TIME_BUDGET = HYPERPARAMETERS['time_budget_seconds']
experiment_start = time.time()

# ── Experiment harness (graceful time guard) ─────────────────────────────────
class SimpleHarness:
    def __init__(self, budget):
        self.budget = budget
        self.start = time.time()
        self.metrics = []

    def should_stop(self):
        return (time.time() - self.start) > 0.80 * self.budget

    def check_value(self, v, name=''):
        if v is None: return False
        if math.isnan(v) or math.isinf(v):
            print(f'SKIP: NaN/Inf detected for {name}')
            return False
        return True

    def report_metric(self, name, value):
        self.metrics.append({'name': name, 'value': value})
        print(f'{name}: {value:.6f}')

    def finalize(self):
        pass

harness = SimpleHarness(TIME_BUDGET)

print("=" * 70)
print("  Clinical Insight Bot — Preoperative Comorbidity Retrieval")
print("=" * 70)
print(f"METRIC_DEF: f1_macro | direction=higher | desc=macro-F1 comorbidity extraction")
print(f"SEED_COUNT: 3 (fixed minimum, budget={TIME_BUDGET}s, conditions=5)")
print(f"SEED_WARNING: only 3 seeds used due to time budget")

# ── Import experiment modules ────────────────────────────────────────────────
from data_utils import SyntheticClinicalDataStore
from models import (
    RAGHybridMethod,
    GenerationOnlyMethod,
    BM25OnlyRAGMethod,
    LoRAFineTuningMethod,
    FullFineTuningMethod,
    evaluate_predictions,
)

# ── Condition registry ───────────────────────────────────────────────────────
CONDITIONS = {
    'RAG_Hybrid':              RAGHybridMethod,
    'Generation_Only':         GenerationOnlyMethod,
    'BM25_Sparse_Only':        BM25OnlyRAGMethod,
    'LoRA_FineTuned':          LoRAFineTuningMethod,
    'Full_FineTuning':         FullFineTuningMethod,
}
print(f"REGISTERED_CONDITIONS: {', '.join(CONDITIONS.keys())}")

# ── Regimes ──────────────────────────────────────────────────────────────────
REGIMES = {
    'standard': HYPERPARAMETERS['noise_level_standard'],
    'noisy':    HYPERPARAMETERS['noise_level_noisy'],
}

# ── Pilot timing estimate ────────────────────────────────────────────────────
pilot_start = time.time()
np.random.seed(0)
_ds = SyntheticClinicalDataStore(
    seed=0,
    n_chunks=HYPERPARAMETERS['n_corpus_chunks'],
    n_gold_train=HYPERPARAMETERS['n_gold_records_train'],
    n_gold_test=HYPERPARAMETERS['n_gold_records_test'],
    noise_level=0.0,
    tfidf_max_features=HYPERPARAMETERS['tfidf_max_features'],
)
_m = GenerationOnlyMethod(_ds, HYPERPARAMETERS)
_preds = [_m.run_on_record(r) for r in _ds.test_records[:5]]
pilot_elapsed = time.time() - pilot_start
total_runs = len(CONDITIONS) * len(REGIMES) * len(SEEDS)
records_per_run = HYPERPARAMETERS['n_gold_records_test']
est_time = (pilot_elapsed / 5) * records_per_run * total_runs * 1.5
print(f"TIME_ESTIMATE: {est_time:.0f}s (pilot={pilot_elapsed:.2f}s, "
      f"total_runs={total_runs}, records={records_per_run})")

# ── Main experiment loop ─────────────────────────────────────────────────────
all_results = defaultdict(lambda: defaultdict(dict))
collected_metrics = {}

for regime_name, noise_level in REGIMES.items():
    print(f"\n{'─'*60}")
    print(f"REGIME: {regime_name} (noise={noise_level})")
    print(f"{'─'*60}")

    for condition_name, ConditionClass in CONDITIONS.items():
        if harness.should_stop():
            print(f"TIME_GUARD: stopping before {condition_name}/{regime_name}")
            break

        print(f"\n  Condition: {condition_name} | Regime: {regime_name}")
        seed_f1s, seed_precs, seed_recs, seed_ems, seed_hals, seed_maps = [], [], [], [], [], []

        for seed in SEEDS:
            if harness.should_stop():
                print(f"  TIME_GUARD: stopping seed loop")
                break
            try:
                np.random.seed(seed)

                # Build data store for this seed + regime
                ds = SyntheticClinicalDataStore(
                    seed=seed,
                    n_chunks=HYPERPARAMETERS['n_corpus_chunks'],
                    n_gold_train=HYPERPARAMETERS['n_gold_records_train'],
                    n_gold_test=HYPERPARAMETERS['n_gold_records_test'],
                    noise_level=noise_level,
                    tfidf_max_features=HYPERPARAMETERS['tfidf_max_features'],
                )

                # Instantiate method
                method = ConditionClass(ds, HYPERPARAMETERS)

                # Run on all test records
                predictions = []
                for record in ds.test_records:
                    pred = method.run_on_record(record)
                    predictions.append(pred)

                # Evaluate
                metrics = evaluate_predictions(predictions, ds.comorbidity_categories)
                f1   = metrics['f1_macro']
                prec = metrics['precision_macro']
                rec  = metrics['recall_macro']
                em   = metrics['exact_match']
                hal  = metrics['hallucination_rate']
                mapp = metrics['map']

                # Guard against NaN
                for v, nm in [(f1,'f1'),(prec,'prec'),(rec,'rec'),(em,'em'),(hal,'hal'),(mapp,'map')]:
                    if not harness.check_value(v, nm):
                        raise ValueError(f"NaN/Inf in {nm}")

                seed_f1s.append(f1)
                seed_precs.append(prec)
                seed_recs.append(rec)
                seed_ems.append(em)
                seed_hals.append(hal)
                seed_maps.append(mapp)

                print(f"  condition={condition_name} regime={regime_name} seed={seed} "
                      f"f1_macro: {f1:.4f} precision: {prec:.4f} recall: {rec:.4f} "
                      f"exact_match: {em:.4f} hallucination_rate: {hal:.4f} map: {mapp:.4f}")

                all_results[condition_name][regime_name][seed] = metrics

            except Exception as e:
                print(f"  CONDITION_FAILED: {condition_name} seed={seed} regime={regime_name} | {e}")
                import traceback; traceback.print_exc()
                continue

        # Aggregate over seeds
        if seed_f1s:
            f1_mean = float(np.mean(seed_f1s))
            f1_std  = float(np.std(seed_f1s))
            success_rate = f"{len(seed_f1s)}/{len(SEEDS)}"

            print(f"  condition={condition_name} regime={regime_name} "
                  f"f1_macro_mean: {f1_mean:.4f} f1_macro_std: {f1_std:.4f}")
            print(f"  condition={condition_name} regime={regime_name} "
                  f"precision_mean: {np.mean(seed_precs):.4f} "
                  f"recall_mean: {np.mean(seed_recs):.4f}")
            print(f"  condition={condition_name} regime={regime_name} "
                  f"exact_match_mean: {np.mean(seed_ems):.4f} "
                  f"hallucination_rate_mean: {np.mean(seed_hals):.4f} "
                  f"map_mean: {np.mean(seed_maps):.4f}")
            print(f"  condition={condition_name} regime={regime_name} "
                  f"success_rate: {success_rate}")

            key = f"{condition_name}_{regime_name}"
            collected_metrics[key] = {
                'f1_macro_mean': f1_mean,
                'f1_macro_std': f1_std,
                'precision_mean': float(np.mean(seed_precs)),
                'recall_mean': float(np.mean(seed_recs)),
                'exact_match_mean': float(np.mean(seed_ems)),
                'hallucination_rate_mean': float(np.mean(seed_hals)),
                'map_mean': float(np.mean(seed_maps)),
                'success_rate': success_rate,
            }

    if harness.should_stop():
        print("TIME_GUARD: exiting regime loop")
        break

# ── Paired statistical analysis ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("PAIRED STATISTICAL ANALYSIS")
print("=" * 70)

for regime_name in REGIMES.keys():
    baseline_name = 'Generation_Only'
    for cond_name in CONDITIONS.keys():
        if cond_name == baseline_name:
            continue
        diffs = []
        for seed in SEEDS:
            b_res = all_results[baseline_name][regime_name].get(seed)
            c_res = all_results[cond_name][regime_name].get(seed)
            if b_res and c_res:
                diffs.append(c_res['f1_macro'] - b_res['f1_macro'])
        if len(diffs) >= 2:
            mean_diff = float(np.mean(diffs))
            std_diff  = float(np.std(diffs))
            # t-statistic (paired, n=3)
            se = std_diff / math.sqrt(len(diffs)) if std_diff > 0 else 1e-9
            t_stat = mean_diff / (se + 1e-9)
            print(f"PAIRED: {cond_name} vs {baseline_name} regime={regime_name} "
                  f"mean_diff={mean_diff:.4f} std_diff={std_diff:.4f} t_stat={t_stat:.3f}")

# ── Metric discrimination check ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("METRIC DISCRIMINATION CHECK")
print("=" * 70)
for regime_name in REGIMES.keys():
    means = []
    for cond_name in CONDITIONS.keys():
        key = f"{cond_name}_{regime_name}"
        if key in collected_metrics:
            means.append(collected_metrics[key]['f1_macro_mean'])
    if means:
        spread = max(means) - min(means)
        print(f"regime={regime_name} f1_macro range=[{min(means):.4f}, {max(means):.4f}] "
              f"spread={spread:.4f}")
        if spread < 0.01:
            print(f"WARNING: DEGENERATE_METRICS all conditions have similar mean in {regime_name}")

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

summary_parts = []
for regime_name in REGIMES.keys():
    for cond_name in CONDITIONS.keys():
        key = f"{cond_name}_{regime_name}"
        if key in collected_metrics:
            v = collected_metrics[key]['f1_macro_mean']
            summary_parts.append(f"{cond_name}_{regime_name}={v:.4f}")
            print(f"condition={cond_name} regime={regime_name} "
                  f"primary_metric: {v:.4f}")

print(f"\nSUMMARY: {', '.join(summary_parts)}")

# ── Best method ──────────────────────────────────────────────────────────────
if collected_metrics:
    best_key = max(collected_metrics, key=lambda k: collected_metrics[k]['f1_macro_mean'])
    best_val = collected_metrics[best_key]['f1_macro_mean']
    print(f"\nBEST_CONDITION: {best_key} f1_macro_mean={best_val:.4f}")
    harness.report_metric('primary_metric', best_val)

total_elapsed = time.time() - experiment_start
print(f"\nTOTAL_ELAPSED: {total_elapsed:.1f}s")

# ── Save results ─────────────────────────────────────────────────────────────
results = {
    'hyperparameters': HYPERPARAMETERS,
    'metrics': collected_metrics,
    'conditions': {k: {r: {str(s): v for s, v in sv.items()}
                        for r, sv in rv.items()}
                    for k, rv in all_results.items()},
}
with open('results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Saved results.json")
harness.finalize()
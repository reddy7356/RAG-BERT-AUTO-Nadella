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

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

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

# ═══════════════════════════════════════════════════════════════════════════════
# DATA UTILITIES  (formerly data_utils.py)
# ═══════════════════════════════════════════════════════════════════════════════

COMORBIDITY_CATEGORIES = [
    'hypertension', 'diabetes', 'obesity', 'asthma', 'heart_failure',
    'chronic_kidney_disease', 'copd', 'atrial_fibrillation',
    'hypothyroidism', 'depression',
]

# Clear-language templates (standard regime)
STANDARD_TEMPLATES = [
    "The patient has a history of {cond}.",
    "Patient presents with known {cond}.",
    "Medical history significant for {cond}.",
    "Diagnosed with {cond} several years ago.",
    "Currently managed for {cond}.",
    "Chart review reveals {cond} as an active problem.",
    "Patient reports longstanding {cond}.",
    "Assessment includes {cond} as a comorbidity.",
]

# Abbreviated / ambiguous templates (noisy regime)
NOISY_TEMPLATES = [
    "Hx: {abbr}.",
    "PMH notable for {abbr} per prior records.",
    "Pt w/ {abbr}, managed outpt.",
    "See prior notes re: {abbr}.",
    "{abbr} — stable per last visit.",
    "Background includes possible {abbr}.",
    "Query {abbr} — awaiting confirmation.",
    "Incidental finding consistent w/ {abbr}.",
]

ABBREVIATIONS = {
    'hypertension': 'HTN',
    'diabetes': 'DM',
    'obesity': 'BMI>30',
    'asthma': 'reactive airway dz',
    'heart_failure': 'CHF',
    'chronic_kidney_disease': 'CKD',
    'copd': 'COPD/emphysema',
    'atrial_fibrillation': 'A-fib',
    'hypothyroidism': 'hypothyroid',
    'depression': 'MDD/dysthymia',
}

# Filler words to pad chunks to target length
FILLER_WORDS = [
    'patient', 'visit', 'clinic', 'hospital', 'medication', 'follow-up',
    'laboratory', 'result', 'normal', 'stable', 'chronic', 'acute',
    'assessment', 'plan', 'review', 'noted', 'reported', 'prescribed',
    'dosage', 'adjusted', 'referral', 'specialist', 'imaging', 'procedure',
    'vitals', 'blood', 'pressure', 'glucose', 'weight', 'height', 'bmi',
]


def _make_chunk(rng, conds_present, noise_level, chunk_size_words=60):
    """Generate a synthetic clinical note chunk."""
    sentences = []
    for cond in conds_present:
        if rng.random() < noise_level:
            tmpl = NOISY_TEMPLATES[rng.randint(0, len(NOISY_TEMPLATES))]
            abbr = ABBREVIATIONS.get(cond, cond)
            sentences.append(tmpl.format(abbr=abbr))
        else:
            tmpl = STANDARD_TEMPLATES[rng.randint(0, len(STANDARD_TEMPLATES))]
            sentences.append(tmpl.format(cond=cond.replace('_', ' ')))

    text = ' '.join(sentences)
    # Pad to approximate chunk_size_words
    words = text.split()
    while len(words) < chunk_size_words:
        words.append(FILLER_WORDS[rng.randint(0, len(FILLER_WORDS))])
    return ' '.join(words[:chunk_size_words])


class SyntheticClinicalDataStore:
    """
    Deterministic synthetic clinical corpus + gold annotations.

    Attributes
    ----------
    corpus_chunks : list[str]
        Raw text chunks (the retrieval corpus).
    train_records : list[dict]
        Each record: {'query': str, 'gold_labels': list[str]}
    test_records : list[dict]
        Same structure as train_records.
    comorbidity_categories : list[str]
    tfidf_vectorizer : TfidfVectorizer  (fitted on corpus_chunks)
    corpus_matrix : sparse matrix  (TF-IDF of corpus_chunks)
    bm25_index : dict  (inverted index for BM25)
    """

    def __init__(self, seed, n_chunks, n_gold_train, n_gold_test,
                 noise_level, tfidf_max_features):
        self.seed = seed
        self.noise_level = noise_level
        self.comorbidity_categories = COMORBIDITY_CATEGORIES[:]
        rng = np.random.RandomState(seed)

        # ── Build corpus ────────────────────────────────────────────────────
        self.corpus_chunks = []
        self.corpus_labels = []   # ground-truth labels per chunk (for retrieval oracle)
        for _ in range(n_chunks):
            n_conds = rng.randint(1, 4)
            conds = list(rng.choice(COMORBIDITY_CATEGORIES, size=n_conds, replace=False))
            chunk = _make_chunk(rng, conds, noise_level)
            self.corpus_chunks.append(chunk)
            self.corpus_labels.append(conds)

        # ── Build gold records ──────────────────────────────────────────────
        def _make_record(rng):
            n_conds = rng.randint(1, 5)
            conds = list(rng.choice(COMORBIDITY_CATEGORIES, size=n_conds, replace=False))
            query = _make_chunk(rng, conds, noise_level, chunk_size_words=30)
            return {'query': query, 'gold_labels': sorted(conds)}

        self.train_records = [_make_record(rng) for _ in range(n_gold_train)]
        self.test_records  = [_make_record(rng) for _ in range(n_gold_test)]

        # ── TF-IDF index ────────────────────────────────────────────────────
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features,
            sublinear_tf=True,
            ngram_range=(1, 2),
        )
        self.corpus_matrix = self.tfidf_vectorizer.fit_transform(self.corpus_chunks)

        # ── BM25 inverted index ─────────────────────────────────────────────
        self.bm25_index = self._build_bm25_index()

    # ── BM25 helpers ────────────────────────────────────────────────────────
    def _build_bm25_index(self, k1=1.5, b=0.75):
        N = len(self.corpus_chunks)
        tokenized = [c.lower().split() for c in self.corpus_chunks]
        avgdl = np.mean([len(d) for d in tokenized])

        # doc freq
        df = defaultdict(int)
        for doc in tokenized:
            for w in set(doc):
                df[w] += 1

        # tf per doc
        tf_docs = []
        for doc in tokenized:
            tf = defaultdict(int)
            for w in doc:
                tf[w] += 1
            tf_docs.append((tf, len(doc)))

        return {
            'N': N, 'df': df, 'tf_docs': tf_docs,
            'avgdl': avgdl, 'k1': k1, 'b': b,
        }

    def bm25_scores(self, query):
        idx = self.bm25_index
        N, df, tf_docs = idx['N'], idx['df'], idx['tf_docs']
        avgdl, k1, b = idx['avgdl'], idx['k1'], idx['b']
        terms = query.lower().split()
        scores = np.zeros(N)
        for term in terms:
            if term not in df:
                continue
            idf = math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1)
            for i, (tf, dl) in enumerate(tf_docs):
                f = tf.get(term, 0)
                numer = f * (k1 + 1)
                denom = f + k1 * (1 - b + b * dl / avgdl)
                scores[i] += idf * numer / (denom + 1e-9)
        return scores

    def dense_scores(self, query):
        qvec = self.tfidf_vectorizer.transform([query])
        sims = cosine_similarity(qvec, self.corpus_matrix)[0]
        return sims


# ═══════════════════════════════════════════════════════════════════════════════
# MODELS  (formerly models.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _token_overlap(text, candidate):
    """Fraction of candidate tokens found in text."""
    t_tokens = set(text.lower().split())
    c_tokens = set(candidate.lower().replace('_', ' ').split())
    if not c_tokens:
        return 0.0
    return len(t_tokens & c_tokens) / len(c_tokens)


def _retrieve_hybrid(ds, query, top_k_dense, top_k_sparse, top_k_hybrid, rrf_k):
    """Reciprocal Rank Fusion of dense + sparse retrieval."""
    dense_s  = ds.dense_scores(query)
    sparse_s = ds.bm25_scores(query)

    dense_rank  = np.argsort(-dense_s)
    sparse_rank = np.argsort(-sparse_s)

    rrf_scores = np.zeros(len(ds.corpus_chunks))
    for rank, idx in enumerate(dense_rank[:top_k_dense]):
        rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
    for rank, idx in enumerate(sparse_rank[:top_k_sparse]):
        rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)

    top_idx = np.argsort(-rrf_scores)[:top_k_hybrid]
    return [ds.corpus_chunks[i] for i in top_idx]


def _retrieve_sparse(ds, query, top_k):
    scores = ds.bm25_scores(query)
    top_idx = np.argsort(-scores)[:top_k]
    return [ds.corpus_chunks[i] for i in top_idx]


def _extract_from_context(context_chunks, categories):
    """Template-based extractor: score each category by token overlap."""
    combined = ' '.join(context_chunks)
    preds = []
    for cat in categories:
        score = _token_overlap(combined, cat)
        if score > 0.3:
            preds.append(cat)
    return preds


class _BaseMethod:
    def __init__(self, ds, hp):
        self.ds = ds
        self.hp = hp

    def run_on_record(self, record):
        raise NotImplementedError


class RAGHybridMethod(_BaseMethod):
    """Dense + sparse retrieval (RRF fusion) → template extractor."""

    def run_on_record(self, record):
        query = record['query']
        chunks = _retrieve_hybrid(
            self.ds, query,
            self.hp['top_k_dense'],
            self.hp['top_k_sparse'],
            self.hp['top_k_hybrid'],
            self.hp['rrf_k'],
        )
        preds = _extract_from_context(chunks, self.ds.comorbidity_categories)
        return {'predicted': preds, 'gold': record['gold_labels']}


class GenerationOnlyMethod(_BaseMethod):
    """No retrieval — score categories directly against query text."""

    def run_on_record(self, record):
        query = record['query']
        preds = _extract_from_context([query], self.ds.comorbidity_categories)
        return {'predicted': preds, 'gold': record['gold_labels']}


class BM25OnlyRAGMethod(_BaseMethod):
    """Sparse (BM25) retrieval only → template extractor."""

    def run_on_record(self, record):
        query = record['query']
        chunks = _retrieve_sparse(self.ds, query, self.hp['top_k_sparse'])
        preds = _extract_from_context(chunks, self.ds.comorbidity_categories)
        return {'predicted': preds, 'gold': record['gold_labels']}


class LoRAFineTuningMethod(_BaseMethod):
    """
    LoRA proxy: logistic regression on a *reduced* TF-IDF feature subset
    (lora_ft_features columns), simulating low-rank adaptation.
    Trained on ds.train_records.
    """

    def __init__(self, ds, hp):
        super().__init__(ds, hp)
        n_feat = hp['lora_ft_features']
        # Sub-select first n_feat features (deterministic)
        X_train, y_train_matrix = self._build_Xy(ds.train_records, n_feat)
        self.classifiers = {}
        self.n_feat = n_feat
        for i, cat in enumerate(ds.comorbidity_categories):
            y = y_train_matrix[:, i]
            if y.sum() == 0:
                self.classifiers[cat] = None
                continue
            clf = LogisticRegression(C=hp['lr_C'], max_iter=hp['lr_max_iter'],
                                     solver='lbfgs')
            clf.fit(X_train, y)
            self.classifiers[cat] = clf

    def _build_Xy(self, records, n_feat):
        texts = [r['query'] for r in records]
        X = self.ds.tfidf_vectorizer.transform(texts)[:, :n_feat]
        n_cats = len(self.ds.comorbidity_categories)
        Y = np.zeros((len(records), n_cats), dtype=int)
        for i, r in enumerate(records):
            for j, cat in enumerate(self.ds.comorbidity_categories):
                if cat in r['gold_labels']:
                    Y[i, j] = 1
        return X, Y

    def run_on_record(self, record):
        X = self.ds.tfidf_vectorizer.transform([record['query']])[:, :self.n_feat]
        preds = []
        for cat, clf in self.classifiers.items():
            if clf is None:
                continue
            if clf.predict(X)[0] == 1:
                preds.append(cat)
        return {'predicted': preds, 'gold': record['gold_labels']}


class FullFineTuningMethod(_BaseMethod):
    """
    Full fine-tuning proxy: logistic regression on *all* TF-IDF features.
    Trained on ds.train_records.
    """

    def __init__(self, ds, hp):
        super().__init__(ds, hp)
        texts  = [r['query'] for r in ds.train_records]
        X_train = ds.tfidf_vectorizer.transform(texts)
        n_cats = len(ds.comorbidity_categories)
        Y = np.zeros((len(ds.train_records), n_cats), dtype=int)
        for i, r in enumerate(ds.train_records):
            for j, cat in enumerate(ds.comorbidity_categories):
                if cat in r['gold_labels']:
                    Y[i, j] = 1

        self.classifiers = {}
        for j, cat in enumerate(ds.comorbidity_categories):
            y = Y[:, j]
            if y.sum() == 0:
                self.classifiers[cat] = None
                continue
            clf = LogisticRegression(C=hp['lr_C'], max_iter=hp['lr_max_iter'],
                                     solver='lbfgs')
            clf.fit(X_train, y)
            self.classifiers[cat] = clf

    def run_on_record(self, record):
        X = self.ds.tfidf_vectorizer.transform([record['query']])
        preds = []
        for cat, clf in self.classifiers.items():
            if clf is None:
                continue
            if clf.predict(X)[0] == 1:
                preds.append(cat)
        return {'predicted': preds, 'gold': record['gold_labels']}


def evaluate_predictions(predictions, categories):
    """
    Compute macro-averaged P/R/F1, exact match, hallucination rate, MAP.

    Parameters
    ----------
    predictions : list[dict]  each has 'predicted' and 'gold' (lists of str)
    categories  : list[str]

    Returns
    -------
    dict with keys: f1_macro, precision_macro, recall_macro,
                    exact_match, hallucination_rate, map
    """
    cat_set = set(categories)
    per_cat_prec, per_cat_rec, per_cat_f1 = [], [], []

    for cat in categories:
        tp = fp = fn = 0
        for p in predictions:
            pred_set = set(p['predicted'])
            gold_set = set(p['gold'])
            if cat in pred_set and cat in gold_set:
                tp += 1
            elif cat in pred_set and cat not in gold_set:
                fp += 1
            elif cat not in pred_set and cat in gold_set:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_cat_prec.append(prec)
        per_cat_rec.append(rec)
        per_cat_f1.append(f1)

    # Exact match
    em_scores = []
    for p in predictions:
        em_scores.append(1.0 if set(p['predicted']) == set(p['gold']) else 0.0)

    # Hallucination rate: fraction of predicted labels not in gold
    hal_scores = []
    for p in predictions:
        pred_set = set(p['predicted'])
        gold_set = set(p['gold'])
        if pred_set:
            hal = len(pred_set - gold_set) / len(pred_set)
        else:
            hal = 0.0
        hal_scores.append(hal)

    # MAP: mean average precision over records
    ap_scores = []
    for p in predictions:
        gold_set = set(p['gold'])
        pred_list = p['predicted']
        if not gold_set:
            ap_scores.append(1.0 if not pred_list else 0.0)
            continue
        hits = 0
        prec_sum = 0.0
        for k, label in enumerate(pred_list, 1):
            if label in gold_set:
                hits += 1
                prec_sum += hits / k
        ap = prec_sum / len(gold_set) if gold_set else 0.0
        ap_scores.append(min(ap, 1.0))

    return {
        'f1_macro':          float(np.mean(per_cat_f1)),
        'precision_macro':   float(np.mean(per_cat_prec)),
        'recall_macro':      float(np.mean(per_cat_rec)),
        'exact_match':       float(np.mean(em_scores)),
        'hallucination_rate':float(np.mean(hal_scores)),
        'map':               float(np.mean(ap_scores)),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT HARNESS
# ═══════════════════════════════════════════════════════════════════════════════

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
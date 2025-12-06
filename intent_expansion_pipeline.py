import json
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from collections import defaultdict
import re
from pathlib import Path
import random
import os
import time
import warnings

# Try to load dotenv for local env vars
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Optional imports for ML/NLP
try:
    from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False
    warnings.warn("scikit-learn not available. Clustering features will be limited.")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    warnings.warn("sentence-transformers not available. Using basic embeddings.")

try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False
    warnings.warn("openai not available. LLM features will be limited.")

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False
    warnings.warn("google-generativeai not available. Gemini features will be limited.")

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class PipelineConfig:
    # Embedding configuration
    embedding_model: str = "all-MiniLM-L6-v2"
    use_openai_embeddings: bool = False
    openai_model: str = "text-embedding-3-small"

    # Clustering configuration
    min_cluster_size: int = 1
    min_coherence_threshold: float = 0.5  # legacy default — will be auto-adjusted
    low_intent_overlap_threshold: float = 0.3
    max_clusters: int = 20
    use_pca: bool = True
    pca_components: int = 50
    use_minibatch_kmeans: bool = True

    # LLM configuration
    llm_model: str = "gpt-4o-mini"  # default token-light model
    llm_temperature: float = 0.1  # Lower temperature for more deterministic responses
    llm_max_tokens: int = 400
    llm_retry_attempts: int = 3  # More retries for Gemini

    # Gemini configuration
    use_gemini: bool = False
    gemini_model: str = "gemini-2.5-flash" # Use fast model for proposal
    gemini_api_key: Optional[str] = None

    # Batching configuration
    batch_size: int = 5  # Process clusters in batches
    # Reduced delay for local testing, can be increased to 5.0 for production
    batch_delay: float = 1.0  

    # Output configuration
    output_dir: str = "./outputs"
    cache_embeddings: bool = True
    verbose: bool = True
    random_seed: int = 42

    # Strict pre-LLM filtering thresholds (will be adapted automatically)
    strict_llm_min_size: int = 5
    strict_llm_min_cohesion: float = 0.5

    # Auto-threshold tuning targets
    auto_target_pct: float = 0.35  # aim to accept ~35% clusters by default

    def __post_init__(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class ConversationMessage:
    history: str
    current_message: str
    full_context: str = ""
    embedding: Optional[np.ndarray] = None

    def __post_init__(self):
        if not self.full_context:
            pieces = [self.history or "", self.current_message or ""]
            self.full_context = " ".join(p.strip() for p in pieces if p and p.strip()).strip()


@dataclass
class ClusterAnalysis:
    cluster_id: int
    size: int
    centroid: Optional[np.ndarray] = None
    cohesion: float = 0.0
    separation: float = 0.0
    intent_overlap: float = 0.0
    top_keywords: List[str] = field(default_factory=list)
    sample_messages: List[str] = field(default_factory=list)
    outlier_indices: List[int] = field(default_factory=list)


@dataclass
class ProposedIntent:
    intent_id: str
    intent_name: str
    description: str
    primary_intent_id: str
    cluster_id: int
    confidence_score: float
    sample_messages: List[str]
    positive_examples: List[str]
    negative_examples: List[str]
    related_existing_intents: List[str]
    justification: str


@dataclass
class RefinedIntent:
    original_intent_id: str
    original_intent_name: str
    refinement_type: str
    suggestion: str
    affected_clusters: List[int]
    confidence: float

# ============================================================================
# EMBEDDING LAYER
# ============================================================================

class EmbeddingEngine:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = None
        self.cache: Dict[str, np.ndarray] = {}
        self.backend = "basic"
        self.dim = 384
        self._initialize_model()

    def _initialize_model(self):
        if self.config.use_openai_embeddings and OPENAI_AVAILABLE:
            self.backend = "openai"
            self.dim = 1536
            if self.config.verbose:
                print(f"[INFO] Using OpenAI embeddings: {self.config.openai_model}")
        elif SENTENCE_TRANSFORMERS_AVAILABLE:
            self.backend = "sentence-transformers"
            try:
                self.model = SentenceTransformer(self.config.embedding_model)
                try:
                    self.dim = self.model.get_sentence_embedding_dimension()
                except Exception:
                    pass
                if self.config.verbose:
                    print(f"[INFO] Loaded sentence-transformers model: {self.config.embedding_model} (dim={self.dim})")
            except Exception as e:
                print(f"[ERROR] Failed to load sentence-transformers model: {e}. Falling back to basic embeddings.")
                self.backend = "basic"
        else:
            self.backend = "basic"
            if self.config.verbose:
                print("[INFO] Using basic hash-based embeddings")

    def embed_text(self, text: str) -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            return np.zeros(self.dim, dtype=np.float32)

        text = text.strip()[:1024]
        if self.config.cache_embeddings and text in self.cache:
            return self.cache[text]

        try:
            if self.backend == "sentence-transformers" and self.model is not None:
                emb = self.model.encode(text, convert_to_numpy=True)
            elif self.backend == "openai":
                emb = self._openai_embed(text)
            else:
                emb = self._basic_embed(text)
        except Exception as e:
            print(f"[ERROR] Embedding failed for text: {e}")
            emb = np.zeros(self.dim, dtype=np.float32)

        emb = np.array(emb, dtype=np.float32)
        if emb.shape[0] != self.dim:
            padded = np.zeros(self.dim, dtype=np.float32)
            padded[: min(emb.shape[0], self.dim)] = emb[: self.dim]
            emb = padded

        if self.config.cache_embeddings:
            self.cache[text] = emb

        return emb

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self.embed_text(t) for t in texts])

    def _openai_embed(self, text: str) -> np.ndarray:
        try:
            resp = openai.Embedding.create(input=text, model=self.config.openai_model)
            return np.array(resp["data"][0]["embedding"], dtype=np.float32)
        except Exception as e:
            print(f"[ERROR] OpenAI embedding failed: {e}")
            return np.zeros(self.dim, dtype=np.float32)

    def _basic_embed(self, text: str) -> np.ndarray:
        words = re.findall(r"\w+", text.lower())
        emb = np.zeros(self.dim, dtype=np.float32)
        for w in words:
            idx = hash(w) % self.dim
            emb[idx] += 1.0
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb /= norm
        return emb

# ============================================================================
# CLUSTERING & PATTERN DISCOVERY
# ============================================================================

class ClusteringEngine:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.pca: Optional[PCA] = None

    def _preprocess(self, embeddings: np.ndarray) -> np.ndarray:
        if not SKLEARN_AVAILABLE:
            return embeddings

        X = embeddings.astype(np.float32)
        if self.scaler is not None:
            X = self.scaler.fit_transform(X)

        if self.config.use_pca:
            n_components = min(self.config.pca_components, X.shape[0], X.shape[1])
            if n_components >= 2:
                self.pca = PCA(n_components=n_components, random_state=self.config.random_seed)
                X = self.pca.fit_transform(X)
        return X

    def find_optimal_k(self, embeddings: np.ndarray, max_k: int = 10) -> int:
        if not SKLEARN_AVAILABLE or embeddings.shape[0] < 3:
            return max(1, min(3, embeddings.shape[0]))

        X = self._preprocess(embeddings)
        max_k = min(max_k, embeddings.shape[0] - 1)
        best_k, best_score = 2, -1.0

        for k in range(2, max_k + 1):
            try:
                model = MiniBatchKMeans(n_clusters=k, random_state=self.config.random_seed) if self.config.use_minibatch_kmeans else KMeans(n_clusters=k, random_state=self.config.random_seed, n_init=10)
                labels = model.fit_predict(X)
                score = silhouette_score(X, labels)
                if score > best_score:
                    best_score, best_k = score, k
            except Exception as e:
                if self.config.verbose:
                    print(f"[DEBUG] find_optimal_k: k={k} failed: {e}")
        return best_k

    def kmeans_clustering(self, embeddings: np.ndarray, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        n_samples = embeddings.shape[0]
        if not SKLEARN_AVAILABLE or n_samples == 0:
            labels = np.zeros(n_samples, dtype=int)
            centroids = embeddings.mean(axis=0, keepdims=True) if n_samples > 0 else np.zeros((1, embeddings.shape[1]))
            return labels, centroids

        if n_samples == 1:
            return np.array([0], dtype=int), embeddings.copy()

        X = self._preprocess(embeddings)
        if k is None:
            k = self.find_optimal_k(embeddings, max_k=self.config.max_clusters)
        k = max(1, min(k, n_samples))

        try:
            model = MiniBatchKMeans(n_clusters=k, random_state=self.config.random_seed, batch_size=256) if self.config.use_minibatch_kmeans else KMeans(n_clusters=k, random_state=self.config.random_seed, n_init=10)
            labels = model.fit_predict(X)
            if self.pca is not None:
                centroids_reduced = model.cluster_centers_
                centroids = self.pca.inverse_transform(centroids_reduced)
            else:
                centroids = model.cluster_centers_
            return labels.astype(int), centroids
        except Exception as e:
            print(f"[ERROR] K-means clustering failed: {e}")
            labels = np.zeros(n_samples, dtype=int)
            centroid = embeddings.mean(axis=0, keepdims=True)
            return labels, centroid

    def hierarchical_clustering(self, embeddings: np.ndarray, n_clusters: int = 5) -> np.ndarray:
        if not SKLEARN_AVAILABLE or embeddings.shape[0] == 0:
            return np.zeros(embeddings.shape[0], dtype=int)
        n_clusters = max(1, min(n_clusters, embeddings.shape[0]))
        try:
            X = self._preprocess(embeddings)
            model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
            labels = model.fit_predict(X)
            return labels.astype(int)
        except Exception as e:
            print(f"[ERROR] Hierarchical clustering failed: {e}")
            return np.zeros(embeddings.shape[0], dtype=int)

    def compute_cluster_metrics(self, embeddings: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> Dict[int, ClusterAnalysis]:
        metrics: Dict[int, ClusterAnalysis] = {}
        unique_labels = np.unique(labels)
        n_centroids = centroids.shape[0] if centroids is not None else 0

        for cid in unique_labels:
            cluster_id = int(cid)
            mask = labels == cluster_id
            pts = embeddings[mask]
            if pts.shape[0] == 0:
                continue

            if n_centroids == 0 or cluster_id >= n_centroids:
                centroid = pts.mean(axis=0)
            else:
                centroid = centroids[cluster_id]

            dists = np.linalg.norm(pts - centroid, axis=1)
            mean_dist = float(np.mean(dists))
            cohesion = 1.0 / (1.0 + mean_dist)
            separation = self._compute_separation(centroid, centroids, cluster_id) if n_centroids > 1 else 0.0
            thr = mean_dist + 2 * float(np.std(dists)) if pts.shape[0] > 1 else float("inf")
            outliers = np.where(dists > thr)[0].tolist()

            metrics[cluster_id] = ClusterAnalysis(
                cluster_id=cluster_id,
                size=int(pts.shape[0]),
                centroid=centroid,
                cohesion=cohesion,
                separation=separation,
                outlier_indices=outliers,
            )
        return metrics

    def _compute_separation(self, centroid: np.ndarray, all_centroids: np.ndarray, cluster_id: int) -> float:
        if all_centroids is None or all_centroids.shape[0] <= 1:
            return 0.0
        dists = [float(np.linalg.norm(centroid - c)) for i, c in enumerate(all_centroids) if i != cluster_id]
        if not dists:
            return 0.0
        mind = min(dists)
        return 1.0 / (1.0 + mind)

# ============================================================================
# GAP & SPLIT DETECTION with AUTO-THRESHOLDING
# ============================================================================

class GapDetectionEngine:
    def __init__(self, config: PipelineConfig, embedding_engine: EmbeddingEngine):
        self.config = config
        self.embedding_engine = embedding_engine
        self.intent_embeddings: Dict[str, np.ndarray] = {}

    def analyze_clusters_for_gaps(self, cluster_metrics: Dict[int, ClusterAnalysis], messages: List[ConversationMessage], labels: np.ndarray, existing_intents: Dict[str, Any]) -> Tuple[List[int], List[int]]:
        # Build simple stats array for auto thresholds
        stats = [
            {
                "cluster_id": cid,
                "size": m.size,
                "cohesion": m.cohesion,
                "separation": m.separation,
            }
            for cid, m in cluster_metrics.items()
        ]

        cohesion_thresh, separation_thresh, size_thresh = self._auto_adjust_thresholds(stats)
        if self.config.verbose:
            print(f"[AUTO] auto thresholds -> cohesion: {cohesion_thresh:.3f}, separation: {separation_thresh:.3f}, size: {size_thresh}")

        gap_clusters: List[int] = []
        noise_clusters: List[int] = []

        for cid, m in cluster_metrics.items():
            # Rule 1: too small (absolute)
            if m.size < 1:
                noise_clusters.append(cid)
                continue

            # Compute intent overlap
            cluster_messages = [messages[i].current_message for i, lab in enumerate(labels) if lab == cid]
            overlap = self._compute_intent_overlap(cluster_messages, existing_intents)
            cluster_metrics[cid].intent_overlap = overlap

            # Auto-accept clusters that meet at least one of the auto thresholds
            accept = False
            reasons = []
            
            # --- QUALITY CHECK ---
            if m.cohesion >= cohesion_thresh:
                accept = True
                reasons.append('cohesion')
            if m.separation >= separation_thresh:
                accept = True
                reasons.append('separation')
            if m.size >= size_thresh:
                accept = True
                reasons.append('size')
            # --- END QUALITY CHECK ---

            # If overlap is too high (cluster is covered by existing intents), mark as noise
            if overlap > (1.0 - self.config.low_intent_overlap_threshold):
                noise_clusters.append(cid)
                if self.config.verbose:
                    print(f"[AUTO] Cluster {cid} marked as noise due to high overlap {overlap:.2f}")
                continue

            # If none of the acceptance criteria is met -> noise
            if not accept:
                noise_clusters.append(cid)
                if self.config.verbose:
                    print(f"[AUTO] Cluster {cid} rejected: reasons_met={reasons} (size={m.size}, cohesion={m.cohesion:.3f})")
                continue

            # Passed auto-accept -> gap cluster
            gap_clusters.append(cid)
            if self.config.verbose:
                print(f"[AUTO] Cluster {cid} accepted for LLM processing (reasons: {reasons})")

        return gap_clusters, noise_clusters

    def _auto_adjust_thresholds(self, stats: List[Dict[str, Any]]) -> Tuple[float, float, int]:
        if not stats:
            return self.config.min_coherence_threshold, 0.0, self.config.min_cluster_size

        cohesions = np.array([s['cohesion'] for s in stats])
        seps = np.array([s['separation'] for s in stats])
        sizes = np.array([s['size'] for s in stats])

        # choose thresholds based on percentiles and target acceptance rate
        target = max(0.05, min(0.5, self.config.auto_target_pct))
        # set cohesion threshold to the percentile that will accept roughly `target` fraction
        try:
            pct = int((1 - target) * 100)
            cohesion_thresh = float(np.percentile(cohesions, pct)) if cohesions.size > 0 else self.config.min_coherence_threshold
        except Exception:
            cohesion_thresh = self.config.min_coherence_threshold

        # separation: lower percentile
        try:
            sep_pct = int(20)
            separation_thresh = float(np.percentile(seps, sep_pct)) if seps.size > 0 else 0.0
        except Exception:
            separation_thresh = 0.0

        # size threshold: small fraction of sizes
        try:
            size_thresh = max(1, int(np.percentile(sizes, 20)))
        except Exception:
            size_thresh = self.config.min_cluster_size

        # clamp
        cohesion_thresh = float(max(0.05, min(cohesion_thresh, 0.9)))
        separation_thresh = float(max(0.0, min(separation_thresh, 0.9)))
        size_thresh = int(max(1, size_thresh))

        return cohesion_thresh, separation_thresh, size_thresh

    def _compute_intent_overlap(self, messages: List[str], existing_intents: Dict[str, Any]) -> float:
        if not messages or not existing_intents:
            return 0.0

        cluster_keywords = self._extract_keywords(messages)
        intent_keywords = self._extract_intent_keywords(existing_intents)
        kw_overlap = len(cluster_keywords & intent_keywords) / max(1, len(cluster_keywords | intent_keywords))

        cluster_text = " ".join(messages[:10])
        cluster_emb = self.embedding_engine.embed_text(cluster_text)

        if not self.intent_embeddings:
            self._build_intent_embeddings(existing_intents)

        sims = []
        for emb in self.intent_embeddings.values():
            if np.linalg.norm(emb) == 0 or np.linalg.norm(cluster_emb) == 0:
                continue
            sim = float(np.dot(cluster_emb, emb) / (np.linalg.norm(cluster_emb) * np.linalg.norm(emb)))
            sims.append(sim)

        sem_overlap = max(sims) if sims else 0.0
        return 0.5 * kw_overlap + 0.5 * sem_overlap

    def _build_intent_embeddings(self, existing_intents: Dict[str, Any]):
        self.intent_embeddings = {}
        for primary in existing_intents.get('intent_mapper', []):
            pid = primary.get('primary_intent_id') or primary.get('id') or primary.get('name', '')
            text = ' '.join([primary.get('name', ''), primary.get('description', '')]).strip()
            if text:
                self.intent_embeddings[pid] = self.embedding_engine.embed_text(text)
            for sec in primary.get('secondary_intents', []):
                sid = sec.get('secondary_intent_id') or sec.get('id') or sec.get('name', '')
                stext = ' '.join([sec.get('name', ''), sec.get('description', '')]).strip()
                if stext:
                    self.intent_embeddings[sid] = self.embedding_engine.embed_text(stext)

    def _extract_keywords(self, texts: List[str], top_n: int = 10) -> set:
        freq = defaultdict(int)
        for t in texts:
            for w in re.findall(r"\b\w+\b", (t or '').lower()):
                if len(w) >= 3:
                    freq[w] += 1
        top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return set(w for w, _ in top)

    def _extract_intent_keywords(self, existing_intents: Dict[str, Any]) -> set:
        kw = set()
        for primary in existing_intents.get('intent_mapper', []):
            fields = [primary.get('name', ''), primary.get('description', '')]
            for sec in primary.get('secondary_intents', []):
                fields.append(sec.get('name', ''))
                fields.append(sec.get('description', ''))
            for text in fields:
                for w in re.findall(r"\b\w+\b", (text or '').lower()):
                    if len(w) >= 3:
                        kw.add(w)
        return kw

    def extract_cluster_keywords(self, messages: List[str], top_n: int = 5) -> List[str]:
        return list(self._extract_keywords(messages, top_n=top_n))

# ============================================================================
# LLM ASSISTANT
# ============================================================================

class LLMAssistant:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.call_count = 0
        self.gemini_model = None
        if self.config.use_gemini and GEMINI_AVAILABLE:
            api_key = self.config.gemini_api_key or os.getenv('GEMINI_API_KEY')
            if api_key:
                try:
                    genai.configure(api_key=api_key)
                    self.gemini_model = genai.GenerativeModel(self.config.gemini_model)
                    if self.config.verbose:
                        print(f"[INFO] Gemini API initialized with model: {self.config.gemini_model}")
                except Exception as e:
                    print(f"[WARN] Failed to init Gemini: {e}")
                    self.gemini_model = None

    def summarize_cluster(self, messages: List[str], keywords: List[str]) -> str:
        prompt = self._build_cluster_summary_prompt(messages, keywords)
        return self._call_llm(prompt, fallback=self._fallback_summary(messages, keywords))

    def propose_intent(self, cluster_summary: str, keywords: List[str], samples: List[str]) -> Dict[str, Any]:
        prompt = self._build_intent_proposal_prompt(cluster_summary, keywords, samples)
        raw = self._call_llm(prompt, fallback=None)
        if raw is None:
            return self._fallback_intent_proposal(cluster_summary, keywords)
        return self._parse_intent_proposal(raw)

    def validate_intent_boundaries(self, proposed_intent: Dict[str, Any], existing_intents: Dict[str, Any]) -> Dict[str, Any]:
        prompt = self._build_boundary_validation_prompt(proposed_intent, existing_intents)
        raw = self._call_llm(prompt, fallback=None)
        if raw is None:
            return {"valid": True, "conflicts": [], "confidence": 0.5}
        return self._parse_validation_response(raw)

    def _call_llm(self, prompt: str, fallback: Optional[str]) -> Optional[str]:
        # Prefer Gemini if configured
        if self.config.use_gemini and self.gemini_model is not None:
            return self._call_gemini(prompt, fallback)
        if OPENAI_AVAILABLE:
            return self._call_openai(prompt, fallback)
        return fallback

    def _call_gemini(self, prompt: str, fallback: Optional[str]) -> Optional[str]:
        for attempt in range(self.config.llm_retry_attempts):
            try:
                response = self.gemini_model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=self.config.llm_temperature,
                        max_output_tokens=self.config.llm_max_tokens,
                    ),
                )
                self.call_count += 1
                # Check if response has valid text (not blocked/empty)
                try:
                    text = response.text
                    if text and text.strip():
                        return text.strip()
                except (ValueError, AttributeError):
                    # Response was blocked or empty
                    if self.config.verbose:
                        print(f"[WARN] Gemini attempt {attempt+1} blocked or empty response")
                    time.sleep(1)
                    continue
            except Exception as e:
                if self.config.verbose:
                    print(f"[WARN] Gemini attempt {attempt+1} failed: {e}")
                time.sleep(1)
        return fallback

    def _call_openai(self, prompt: str, fallback: Optional[str]) -> Optional[str]:
        if not OPENAI_AVAILABLE:
            return fallback
        for attempt in range(self.config.llm_retry_attempts):
            try:
                # Try modern OpenAI client if present
                try:
                    client = openai.OpenAI()
                    resp = client.chat.completions.create(
                        model=self.config.llm_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.config.llm_temperature,
                        max_tokens=self.config.llm_max_tokens,
                    )
                    self.call_count += 1
                    return resp.choices[0].message.content.strip()
                except AttributeError:
                    resp = openai.ChatCompletion.create(
                        model=self.config.llm_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.config.llm_temperature,
                        max_tokens=self.config.llm_max_tokens,
                    )
                    self.call_count += 1
                    return resp["choices"][0]["message"]["content"].strip()
            except Exception as e:
                if self.config.verbose:
                    print(f"[WARN] OpenAI attempt {attempt+1} failed: {e}")
                time.sleep(1)
        return fallback

    def process_batch(self, clusters_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results = []
        for i in range(0, len(clusters_data), self.config.batch_size):
            batch = clusters_data[i:i + self.config.batch_size]
            if self.config.verbose:
                print(f"[INFO] Processing batch {i//self.config.batch_size + 1}/{(len(clusters_data) + self.config.batch_size - 1)//self.config.batch_size}")
            for cluster_info in batch:
                result = self.propose_intent(cluster_info["summary"], cluster_info["keywords"], cluster_info["samples"])
                results.append(result)
            if i + self.config.batch_size < len(clusters_data):
                time.sleep(self.config.batch_delay)
        return results

    # Prompt builders and parsers
    def _build_cluster_summary_prompt(self, messages: List[str], keywords: List[str]) -> str:
        sample = "\n".join(messages[:5])
        k = ", ".join(keywords)
        return (
            "You are analyzing a cluster of customer messages for intent discovery.\n\n"
            f"Sample messages:\n{sample}\n\n"
            f"Key terms: {k}\n\n"
            "In 1-2 sentences, describe the main customer need or question expressed in these messages."
        )

    def _build_intent_proposal_prompt(self, summary: str, keywords: List[str], samples: List[str]) -> str:
        k = ", ".join(keywords)
        s = "\n".join(samples[:3])
        return (
            "You are designing intents for a production conversational AI system.\n"
            "Given the cluster summary, keywords, and sample messages, propose a new intent.\n\n"
            f"Cluster summary: {summary}\n"
            f"Key terms: {k}\n"
            f"Sample messages:\n{s}\n\n"
            "Return ONLY valid JSON with the following fields:\n"
            '{\n'
            '  "intent_id": "snake_case_id",\n'
            '  "intent_name": "Human readable name",\n'
            '  "description": "1-2 sentence description",\n'
            '  "positive_examples": ["...", "..."],\n'
            '  "negative_examples": ["...", "..."],\n'
            '  "confidence": 0.0-1.0\n'
            '}\n'
        )

    def _build_boundary_validation_prompt(self, proposed: Dict[str, Any], existing: Dict[str, Any]) -> str:
        subset = existing.get("intent_mapper", [])[:10]
        return (
            "You are validating whether a proposed intent overlaps too much with existing intents in a conversational AI system.\n\n"
            f"Proposed intent:\n{json.dumps(proposed, indent=2)}\n\n"
            f"Existing intents (sample):\n{json.dumps(subset, indent=2)}\n\n"
            "Return ONLY valid JSON with fields:\n"
            '{\n'
            '  "valid": true/false,\n'
            '  "conflicts": ["list of intent_ids that conflict"],\n'
            '  "confidence": 0.0-1.0\n'
            '}\n'
        )

    def _fallback_summary(self, messages: List[str], keywords: List[str]) -> str:
        return f"Cluster focused on: {', '.join(keywords[:3])}. Based on {len(messages)} messages."

    def _fallback_intent_proposal(self, summary: str, keywords: List[str]) -> Dict[str, Any]:
        base_id = "_".join(keywords[:2]).lower() if keywords else "new_intent"
        return {
            "intent_id": base_id,
            "intent_name": " ".join(w.capitalize() for w in keywords[:2]) or "New Intent",
            "description": summary,
            "positive_examples": ["Example 1", "Example 2"],
            "negative_examples": ["Non-example 1"],
            "confidence": 0.6,
        }

    def _parse_intent_proposal(self, response: str) -> Dict[str, Any]:
        try:
            m = re.search(r"\{.*\}", response, re.DOTALL)
            if m:
                return json.loads(m.group())
        except Exception as e:
            if self.config.verbose:
                print(f"[DEBUG] Failed to parse intent proposal JSON: {e}")
        return {
            "intent_id": "unknown_intent",
            "intent_name": "Unknown Intent",
            "description": response[:120],
            "positive_examples": [],
            "negative_examples": [],
            "confidence": 0.5,
        }

    def _parse_validation_response(self, response: str) -> Dict[str, Any]:
        try:
            m = re.search(r"\{.*\}", response, re.DOTALL)
            if m:
                return json.loads(m.group())
        except Exception as e:
            if self.config.verbose:
                print(f"[DEBUG] Failed to parse validation response JSON: {e}")
        return {"valid": True, "conflicts": [], "confidence": 0.5}

# ============================================================================
# MAIN PIPELINE
# ============================================================================

class IntentExpansionPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.embedding_engine = EmbeddingEngine(config)
        self.clustering_engine = ClusteringEngine(config)
        self.gap_detection = GapDetectionEngine(config, self.embedding_engine)
        self.llm_assistant = LLMAssistant(config)

        self.messages: List[ConversationMessage] = []
        self.embeddings: Optional[np.ndarray] = None
        self.cluster_labels: Optional[np.ndarray] = None
        self.cluster_centers: Optional[np.ndarray] = None
        self.cluster_metrics: Dict[int, ClusterAnalysis] = {}
        self.intent_mapper: List[Dict[str, Any]] = []
        self.classification_prompt: str = ""

        if config.verbose:
            print("[INFO] Intent Expansion Pipeline initialized")

    def load_data(self, input_file: str) -> None:
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.intent_mapper = data.get("intent_mapper", [])
        self.classification_prompt = data.get("prompt_for_classification", "")
        raw_messages = data.get("customer_messages", [])
        loaded_messages: List[ConversationMessage] = []
        for m in raw_messages:
            history = m.get("history", "") or ""
            current = m.get("current_human_message", "") or ""
            if not current.strip() and not history.strip():
                continue
            loaded_messages.append(ConversationMessage(history=history, current_message=current))
        self.messages = loaded_messages
        if self.config.verbose:
            print(f"[INFO] Loaded {len(self.messages)} messages")
            print(f"[INFO] Loaded {len(self.intent_mapper)} primary intents")

    def generate_embeddings(self) -> None:
        if not self.messages:
            print("[ERROR] No messages loaded")
            return
        texts = [m.current_message for m in self.messages]
        if self.config.verbose:
            print(f"[INFO] Generating embeddings for {len(texts)} messages (using current messages only)...")
        self.embeddings = self.embedding_engine.embed_batch(texts)
        for msg, emb in zip(self.messages, self.embeddings):
            msg.embedding = emb
        if self.config.verbose:
            print(f"[INFO] Embeddings generated. Shape: {self.embeddings.shape}")

    def cluster_messages(self) -> None:
        if self.embeddings is None or self.embeddings.shape[0] == 0:
            print("[ERROR] Embeddings not generated")
            return
        if self.config.verbose:
            print("[INFO] Starting clustering...")
        labels, centers = self.clustering_engine.kmeans_clustering(self.embeddings)
        self.cluster_labels = labels
        self.cluster_centers = centers
        self.cluster_metrics = self.clustering_engine.compute_cluster_metrics(self.embeddings, labels, centers)
        if self.config.verbose:
            print(f"[INFO] Clustering complete. Found {len(self.cluster_metrics)} clusters")
            for cid, m in self.cluster_metrics.items():
                print(f"  Cluster {cid}: size={m.size}, cohesion={m.cohesion:.3f}, separation={m.separation:.3f}")

    def detect_gaps(self) -> Tuple[List[int], List[int]]:
        if not self.cluster_metrics:
            print("[ERROR] Clustering not performed")
            return [], []
        if self.config.verbose:
            print("[INFO] Detecting gaps and noise clusters...")
        gap_clusters, noise_clusters = self.gap_detection.analyze_clusters_for_gaps(self.cluster_metrics, self.messages, self.cluster_labels, {"intent_mapper": self.intent_mapper})
        if self.config.verbose:
            print(f"[INFO] Found {len(gap_clusters)} gap clusters and {len(noise_clusters)} noise clusters")
        return gap_clusters, noise_clusters

    def _infer_primary_intent(self, keywords: List[str]) -> str:
        text = " ".join(keywords).lower()
        if any(w in text for w in ["order", "track", "delivery", "refund", "cancel"]):
            return "logistics"
        if any(w in text for w in ["product", "ingredient", "price", "specialty"]):
            return "specific_product"
        if any(w in text for w in ["recommend", "suggest", "problem", "concern"]):
            return "recommendation"
        if any(w in text for w in ["company", "contact", "team"]):
            return "about_company"
        return "basic_interactions"

    def _build_justification(self, metrics: ClusterAnalysis, keywords: List[str], validation: Dict[str, Any]) -> str:
        return (
            f"Cluster size: {metrics.size} messages. "
            f"Cohesion: {metrics.cohesion:.2f}. "
            f"Separation: {metrics.separation:.2f}. "
            f"Key themes: {', '.join(keywords[:3])}. "
            f"Validation confidence: {validation.get('confidence', 0.7):.2f}. "
            f"Potential conflicts: {len(validation.get('conflicts', []))} existing intents."
        )

    def propose_new_intents(self, gap_clusters: List[int]) -> List[ProposedIntent]:
        results: List[ProposedIntent] = []
        if self.config.verbose:
            print(f"[INFO] Proposing new intents for {len(gap_clusters)} gap clusters...")

        for cid in gap_clusters:
            metrics = self.cluster_metrics[cid]

            # Strategic LLM pre-filter check is now handled implicitly by the 
            # GapDetectionEngine which uses auto-thresholds for acceptance into gap_clusters.
            # We skip tiny clusters (which should have been noise, but act as a safety check)
            if metrics.size < 1:
                continue

            mask = self.cluster_labels == cid
            indices = np.where(mask)[0]
            cluster_msgs = [self.messages[i].current_message for i in indices]

            keywords = self.gap_detection.extract_cluster_keywords(cluster_msgs)
            
            if self.config.verbose:
                 print(f"[INFO] Processing cluster {cid} (Size: {metrics.size}, Cohesion: {metrics.cohesion:.2f}) with LLM...")

            # LLM: summarize + propose intent + validate
            summary = self.llm_assistant.summarize_cluster(cluster_msgs, keywords)
            
            # --- Throttle check before the next two API calls ---
            if (cid % self.config.batch_size == 0) and (cid > 0):
                 if self.config.verbose:
                     print(f"[INFO] Applying batch delay of {self.config.batch_delay}s...")
                 time.sleep(self.config.batch_delay)
            # --- End Throttle ---
                 
            proposal = self.llm_assistant.propose_intent(summary, keywords, cluster_msgs[:3])
            validation = self.llm_assistant.validate_intent_boundaries(proposal, {"intent_mapper": self.intent_mapper})

            base_id = proposal.get("intent_id") or f"new_intent"
            intent_id = f"{base_id}_{cid}"

            proposed = ProposedIntent(
                intent_id=intent_id,
                intent_name=proposal.get("intent_name", "New Intent"),
                description=proposal.get("description", summary),
                primary_intent_id=self._infer_primary_intent(keywords),
                cluster_id=cid,
                confidence_score=float(validation.get("confidence", proposal.get("confidence", 0.6))),
                sample_messages=cluster_msgs[:3],
                positive_examples=proposal.get("positive_examples", []),
                negative_examples=proposal.get("negative_examples", []),
                related_existing_intents=validation.get("conflicts", []),
                justification=self._build_justification(metrics, keywords, validation),
            )

            results.append(proposed)

        return results

    def generate_output(self, proposed_intents: List[ProposedIntent], gap_clusters: List[int], noise_clusters: List[int]) -> Dict[str, Any]:
        output = {
            "metadata": {
                "total_messages_analyzed": len(self.messages),
                "total_clusters": len(self.cluster_metrics),
                "gap_clusters": len(gap_clusters),
                "noise_clusters": len(noise_clusters),
                "llm_calls": self.llm_assistant.call_count,
                "embedding_model": self.config.embedding_model,
            },
            "new_intents": [asdict(p) for p in proposed_intents if p.confidence_score > 0.6],
            "ambiguous_intents": [asdict(p) for p in proposed_intents if 0.4 <= p.confidence_score <= 0.6],
            "low_confidence_intents": [asdict(p) for p in proposed_intents if p.confidence_score < 0.4],
            "cluster_analysis": [
                {
                    "cluster_id": cid,
                    "size": m.size,
                    "cohesion": float(m.cohesion),
                    "separation": float(m.separation),
                    "outliers": len(m.outlier_indices),
                    "intent_overlap": float(m.intent_overlap),
                    "is_gap": cid in gap_clusters,
                    "is_noise": cid in noise_clusters,
                }
                for cid, m in self.cluster_metrics.items()
            ],
            "discarded_clusters": [
                {
                    "cluster_id": cid,
                    "reason": (
                        "low_coherence" if self.cluster_metrics[cid].cohesion < self.config.min_coherence_threshold else "too_small"
                    ),
                }
                for cid in noise_clusters
                if cid in self.cluster_metrics
            ],
        }
        return output

    def save_output(self, output: Dict[str, Any], output_file: Optional[str] = None) -> str:
        if output_file is None:
            output_file = f"{self.config.output_dir}/proposed_intents.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        if self.config.verbose:
            print(f"[INFO] Output saved to {output_file}")
        return output_file

    def run(self, input_file: str, output_file: Optional[str] = None) -> Dict[str, Any]:
        print("\n" + "=" * 70)
        print("INTENT EXPANSION PIPELINE")
        print("=" * 70 + "\n")

        self.load_data(input_file)
        self.generate_embeddings()
        self.cluster_messages()
        gap_clusters, noise_clusters = self.detect_gaps()
        proposed_intents = self.propose_new_intents(gap_clusters)
        output = self.generate_output(proposed_intents, gap_clusters, noise_clusters)
        self.save_output(output, output_file)

        print("\n" + "=" * 70)
        print("PIPELINE COMPLETE")
        print("=" * 70)
        print("\nSummary:")
        print(f"  - Messages analyzed: {output['metadata']['total_messages_analyzed']}")
        print(f"  - Clusters found: {output['metadata']['total_clusters']}")
        print(f"  - New intents proposed: {len(output['new_intents'])}")
        print(f"  - Ambiguous intents: {len(output['ambiguous_intents'])}")
        print(f"  - LLM calls made: {output['metadata']['llm_calls']}")
        print()
        return output

# ============================================================================
# SIMPLE CLI (for manual runs)
# ============================================================================

if __name__ == "__main__":
    import argparse

    # 1. Check for API keys in environment
    USE_GEMINI_API = GEMINI_AVAILABLE and os.getenv('GEMINI_API_KEY')
    USE_OPENAI_API = OPENAI_AVAILABLE and os.getenv('OPENAI_API_KEY')

    p = argparse.ArgumentParser(description="Intent Expansion Pipeline (auto-threshold)")
    p.add_argument("--input", "-i", help="Input JSON file", default="./input_for_assignment.json")
    p.add_argument("--output", "-o", help="Output JSON file", default="./outputs/proposed_intents.json")
    
    # Use the check result to set the default action for LLM
    p.add_argument("--use_llm_api", action='store_true', default=USE_GEMINI_API or USE_OPENAI_API, 
                   help=f"Enable remote LLM API. Default is {USE_GEMINI_API or USE_OPENAI_API} based on environment keys.")
    
    args = p.parse_args()
    
    # 2. Configure the pipeline based on API availability
    if args.use_llm_api:
        if USE_GEMINI_API:
            print("[INFO] API ACTIVATION: Using GEMINI (via env key).")
            config = PipelineConfig(
                use_gemini=True, 
                gemini_api_key=os.getenv('GEMINI_API_KEY'), 
                verbose=True
            )
        elif USE_OPENAI_API:
            print("[INFO] API ACTIVATION: Using OPENAI (via env key).")
            config = PipelineConfig(
                use_gemini=False, 
                llm_model="gpt-4o-mini",
                verbose=True
            )
        else:
             # Should not happen if args.use_llm_api is true, but fallback to local
            print("[WARNING] API FLAG SET, but no key found. Falling back to local/basic.")
            config = PipelineConfig(use_gemini=False, verbose=True)
    else:
        print("[WARNING] API DISABLED: Running with local embeddings and fallbacks.")
        config = PipelineConfig(use_gemini=False, verbose=True)
        
    pipeline = IntentExpansionPipeline(config)
    
    if not os.path.exists(args.input):
        print(f"[ERROR] Input file not found: {args.input}")
    else:
        pipeline.run(args.input, args.output)
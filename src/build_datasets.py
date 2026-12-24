"""Reproducible generator for the CYNARIS Haystack Practice Project datasets.

Creates two official datasets inside ``data/``:
1. ``data/sample_dataset.csv`` — 180 distinct, originally authored (synthetic)
   educational technical documents across 12 categories (15 per category).
   No real-world URLs, papers, or external citations are fabricated.
   A small, clearly documented subset omits optional metadata (``source`` or
   ``keywords``) so missing-value handling can be audited on real records.
2. ``data/relevance_pairs.csv`` — 360 curated query-document relevance pairs
   (36 queries × 10 candidate documents each: 4 relevant, 3 hard negatives,
   3 easy negatives). Relevance labels are assigned deterministically using
   explicit curated document mappings and documented in ``label_rationale``
   (audit metadata only — must NOT be used as ML input features).

Run with:
    venv\\Scripts\\python.exe src\\build_datasets.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

SOURCE_LABEL = "CYNARIS Synthetic Educational KB v1.0"

# Each entry: (title, content, keywords)
DOCUMENTS_BY_CATEGORY: Dict[str, List[Tuple[str, str, str]]] = {
    "Python programming": [
        (
            "Python List Comprehensions and Generator Expressions",
            "List comprehensions provide a concise syntax for building new lists by transforming or filtering items from an iterable in a single readable expression. They often execute faster than equivalent manual append loops because the loop runs inside the Python interpreter's bytecode optimization path. When datasets grow large, generator expressions replace square brackets with parentheses to yield items lazily one at a time, drastically reducing memory consumption while preserving composability with functions like sum, any, and itertools pipelines. In data processing workflows, choosing between eager list comprehensions and lazy generator expressions directly impacts RAM usage and latency.",
            "python; list comprehension; generator; lazy evaluation; memory",
        ),
        (
            "Type Hints and Static Analysis in Modern Python",
            "Python type hints allow engineers to annotate function parameters, return types, and class attributes using standard syntax such as Optional, Union, list, and dict. Although Python remains dynamically typed at runtime, static checkers like mypy and pyright catch mismatched types, missing None guards, and API contract violations before code ever reaches production. Libraries such as FastAPI and Pydantic go further by reading type annotations at runtime to validate incoming HTTP payloads and serialize JSON responses automatically.",
            "python; type hints; static typing; mypy; pydantic",
        ),
        (
            "Context Managers and the with Statement",
            "Context managers guarantee deterministic setup and cleanup of external resources such as open files, database connections, network sockets, and thread locks. Using the with statement ensures that the __exit__ method executes even when an exception interrupts the code block, preventing leaked file descriptors and stale locks. Developers can write custom context managers either by implementing __enter__ and __exit__ on a class or by decorating a generator function with contextlib.contextmanager.",
            "python; context manager; with statement; resource management; contextlib",
        ),
        (
            "Python Decorators for Logging and Caching",
            "A decorator is a callable that wraps another function or class to extend its behavior without modifying the original source code. Common production uses include execution timing, structured logging, retry backoff, authentication checks, and memoization via functools.lru_cache. Always apply functools.wraps inside custom decorators so the wrapped function preserves its original name, docstring, and signature metadata for debugging and documentation tools.",
            "python; decorators; functools; caching; logging",
        ),
        (
            "Working Safely with pathlib for File Paths",
            "The pathlib module offers an object-oriented alternative to os.path string manipulation and handles platform differences between Windows backslashes and POSIX forward slashes automatically. Path objects expose clean methods for joining directories with the slash operator, resolving relative paths, checking existence, reading or writing UTF-8 text, and globbing matching files. Standardizing on pathlib inside ingestion pipelines eliminates fragile string concatenation bugs when moving code from a Windows laptop to a Linux container.",
            "python; pathlib; cross-platform; filesystem; windows",
        ),
        (
            "Virtual Environments and Dependency Isolation",
            "Virtual environments isolate a project's Python interpreter and installed site-packages directory from system-wide Python installations and other projects. Creating one with python -m venv venv prevents version conflicts between incompatible releases of libraries such as numpy, pandas, or haystack-ai. Pinning exact verified package versions in requirements.txt allows teammates and reviewers to reproduce the same runtime reliably across machines.",
            "python; venv; virtual environment; pip; reproducibility",
        ),
        (
            "Structured Error Handling and Custom Exceptions",
            "Defensive Python applications catch specific exception types rather than bare except blocks so genuine bugs like KeyboardInterrupt or NameError are never silently swallowed. Raising custom exception subclasses—such as MissingColumnError or EmptyDocumentError—communicates domain-specific failures clearly to callers and API layers. Pairing try/except/else/finally with logging preserves tracebacks for post-mortem diagnosis while keeping user-facing messages concise and actionable.",
            "python; exceptions; error handling; logging; debugging",
        ),
        (
            "Dataclasses for Clean Structured Records",
            "The dataclasses module automatically generates boilerplate methods such as __init__, __repr__, and __eq__ from annotated class fields. Setting frozen=True creates immutable value objects that are safer to pass across pipeline stages and can even serve as dictionary keys when hashable. Using default_factory for mutable fields like lists or dicts prevents the classic Python bug where multiple instances accidentally share the same container.",
            "python; dataclasses; immutable; boilerplate; records",
        ),
        (
            "Asynchronous Programming with asyncio",
            "Python's asyncio library supports cooperative multitasking on a single thread using async def coroutines, await expressions, and an event loop. It shines on I/O-bound workloads—such as querying multiple HTTP endpoints, reading streaming sockets, or handling concurrent FastAPI requests—where waiting dominates CPU time. Because CPU-bound numeric tasks block the event loop, heavy matrix operations should be offloaded to multiprocessing pools or native C-backed libraries like NumPy.",
            "python; asyncio; coroutines; concurrency; io-bound",
        ),
        (
            "Itertools and Functional Helpers for Data Streams",
            "The standard-library itertools module supplies memory-efficient building blocks such as islice, chain, groupby, and batched for transforming streaming iterables without materializing intermediate lists. Combining itertools with pure helper functions makes batch document chunking, sliding-window generation, and pair enumeration concise and predictable. Because iterators are consumed only once, pipelines should clearly document whether they return a reusable sequence or a single-pass iterator.",
            "python; itertools; iterators; streaming; batching",
        ),
        (
            "Regular Expressions for Text Normalization",
            "Python's re module helps detect and clean recurring text patterns such as redundant whitespace, email addresses, URLs, bullet markers, and HTML tags. Pre-compiling frequently used patterns with re.compile avoids repeated parsing overhead across thousands of documents. For robust production code, keep regular expressions simple, document each group clearly, and test edge cases like Unicode punctuation and nested delimiters.",
            "python; regex; text cleaning; normalization; unicode",
        ),
        (
            "JSON and CSV Serialization Best Practices",
            "Reliable data pipelines explicitly specify UTF-8 encoding and newline handling when reading or writing CSV and JSON files in Python, especially on Windows where default encodings can differ from UTF-8. The csv and json standard libraries cover basic interchange, while pandas adds schema inspection and bulk columnar operations. Always validate expected column headers immediately after deserialization to fail fast on malformed inputs.",
            "python; json; csv; utf-8; serialization",
        ),
        (
            "Writing Modular Python Packages with __init__.py",
            "Organizing code into cohesive modules inside a src/ package separates data loading, feature extraction, retrieval logic, and user interfaces into independently testable units. Including __init__.py clearly marks a directory as a regular Python package and allows defining package metadata such as __version__. Small single-responsibility functions with clear docstrings and type annotations make onboarding easier for teammates and simplify unit testing.",
            "python; modules; packages; architecture; clean code",
        ),
        (
            "Logging vs Print Statements in Production Code",
            "While print statements are handy during quick experiments, Python's logging module provides severity levels (DEBUG, INFO, WARNING, ERROR), timestamps, module names, and configurable handlers for files or console output. Separating operational diagnostics from program return values allows downstream scripts to redirect logs cleanly without corrupting structured stdout outputs. Using lazy percent-style formatting in log calls also avoids formatting strings when a log level is disabled.",
            "python; logging; diagnostics; observability; levels",
        ),
        (
            "Unit Testing Python Functions with Pytest and Assertions",
            "Automated unit tests verify that individual functions handle both expected inputs and boundary conditions such as empty strings, duplicate IDs, and missing values. Writing small deterministic tests that assert exact outputs, exception types, and invariants catches regressions immediately after refactoring. Keeping tests independent of external networks and paid APIs ensures fast, repeatable verification in continuous integration.",
            "python; unit testing; assertions; pytest; regression",
        ),
    ],
    "Artificial intelligence": [
        (
            "Symbolic AI versus Statistical Machine Learning",
            "Early artificial intelligence systems relied on symbolic reasoning, manually encoded if-then rules, and formal logic to solve narrow structured problems such as chess or tax calculation. Statistical machine learning shifted the paradigm toward discovering patterns directly from data rather than hand-authoring every rule. Modern intelligent systems frequently combine both approaches, pairing neural or statistical ranking models with deterministic validation rules and business constraints.",
            "artificial intelligence; symbolic ai; rules; statistical learning; hybrid",
        ),
        (
            "Narrow AI and General Artificial Intelligence",
            "Practically all deployed AI systems today are narrow AI applications designed to excel at well-defined tasks such as document retrieval, fraud detection, medical image triage, or speech transcription. Artificial general intelligence refers to a hypothetical system capable of transferring flexible reasoning across arbitrary domains at human versatility. Distinguishing narrow task performance from general understanding helps engineering teams set realistic evaluation criteria and avoid overclaiming system capabilities.",
            "artificial intelligence; narrow ai; agi; evaluation; scope",
        ),
        (
            "Knowledge Representation and Ontologies",
            "Knowledge representation studies how facts, entities, attributes, and relationships are structured so machines can store, query, and reason over them efficiently. Ontologies, taxonomies, and knowledge graphs formalize domain vocabularies—for example linking symptoms to conditions or concepts to prerequisite topics. In search systems, structured metadata tags act as a lightweight form of knowledge representation that enables faceted filtering alongside free-text queries.",
            "artificial intelligence; knowledge representation; ontology; knowledge graph; metadata",
        ),
        (
            "Heuristic Search and State-Space Exploration",
            "Classical AI planning models problems as states connected by actions and searches for a goal path using algorithms such as breadth-first search, depth-first search, and A*. A heuristic function estimates remaining distance to the goal so search prioritizes promising branches without exploring every state exhaustively. Balancing exploration efficiency against optimality guarantees remains central to scheduling, routing, and autonomous decision-making.",
            "artificial intelligence; heuristic search; a-star; planning; state space",
        ),
        (
            "Human-in-the-Loop AI Workflows",
            "Human-in-the-loop systems intentionally insert expert review at high-risk decisions, uncertain predictions, or dataset labeling checkpoints. Reviewers verify outputs, correct model mistakes, and feed labeled corrections back into future training cycles to improve reliability over time. This design is especially valuable in document intelligence, legal discovery, and healthcare where unverified automated errors carry steep costs.",
            "artificial intelligence; human-in-the-loop; review; feedback; safety",
        ),
        (
            "Explainability and Interpretability in AI Systems",
            "Explainable AI aims to make automated decisions understandable to developers, auditors, and end users rather than treating models as opaque black boxes. Intrinsic interpretability comes from transparent models like BM25 term matching, linear models, or shallow decision trees, while post-hoc methods analyze complex networks via feature attribution. Clear explanations—such as showing matched query tokens and score components—build user trust during search and ranking.",
            "artificial intelligence; explainability; interpretability; transparency; trust",
        ),
        (
            "AI Safety, Hallucinations, and Grounding",
            "Generative AI systems can produce fluent yet factually incorrect outputs known as hallucinations when they rely solely on memorized parameters without verifying sources. Grounding responses in retrieved passages from a trusted knowledge base dramatically lowers hallucination risk and enables source citations. Engineers should also design explicit refusal behavior when retrieved evidence does not sufficiently support an answer.",
            "artificial intelligence; ai safety; hallucination; grounding; citations",
        ),
        (
            "Bias and Fairness Audits for AI Datasets",
            "AI models inherit and sometimes amplify historical biases present in their training data, sampling procedures, or labeling guidelines. Auditing dataset coverage across categories, languages, and user groups reveals under-represented segments before deployment. Fairness monitoring should track error rates separately across relevant subgroups instead of relying solely on a single global average metric.",
            "artificial intelligence; bias; fairness; audit; dataset coverage",
        ),
        (
            "Edge AI and Local Inference on Consumer GPUs",
            "Running AI workloads locally on laptop GPUs—such as an NVIDIA RTX 4050 with 6 GB VRAM—reduces latency, preserves data privacy, and eliminates recurring API costs. Quantization, compact model selection, and classical baselines like BM25 or gradient-boosted trees allow impressive capability within tight memory budgets. Local-first architectures also make internship practice projects reproducible without external cloud credentials.",
            "artificial intelligence; local inference; gpu; quantization; privacy",
        ),
        (
            "Intelligent Agents and Tool-Use Orchestration",
            "An AI agent perceives context, selects actions from a bounded set of tools, observes tool outputs, and iterates until a goal is achieved or a stopping condition triggers. Examples of tools include document retrievers, SQL queries, calculators, and code linters. Production agent systems enforce strict permission boundaries, structured output schemas, and timeout guards to prevent runaway loops or unintended side effects.",
            "artificial intelligence; agents; tool use; orchestration; guardrails",
        ),
        (
            "Decision Theory and Utility Optimization",
            "Rational AI systems evaluate uncertain outcomes by combining predicted probabilities with explicit utility or cost weights. In relevance ranking and classification, the cost of missing a highly relevant document often differs from the cost of displaying a mildly irrelevant one. Formalizing business costs clarifies how probability thresholds, top-k cutoffs, and reranking weights should be chosen.",
            "artificial intelligence; decision theory; utility; uncertainty; thresholds",
        ),
        (
            "Foundation Models and Transfer Learning Paradigm",
            "Foundation models are large pretrained networks trained on broad unlabeled corpora that can be adapted to specialized downstream tasks with modest task-specific data or prompting. This transfer learning paradigm replaced training every model from scratch for many language and vision problems. Nevertheless, lightweight task-specific models frequently remain faster, cheaper, and easier to audit for structured tabular scoring tasks.",
            "artificial intelligence; foundation models; transfer learning; adaptation; pretraining",
        ),
        (
            "AI Lifecycle and Responsible Deployment Governance",
            "A mature AI lifecycle moves sequentially through problem scoping, data governance, baseline modeling, rigorous offline evaluation, staged rollout, and continuous monitoring for drift. Documenting dataset provenance, known limitations, and evaluation assumptions in model cards keeps stakeholders aligned. Treating governance as an engineering habit prevents brittle prototypes from failing unexpectedly when real user queries evolve.",
            "artificial intelligence; governance; lifecycle; model card; drift",
        ),
        (
            "Probabilistic Reasoning Under Uncertainty",
            "Real-world text and sensor inputs are noisy and ambiguous, so modern AI represents belief using probabilities rather than rigid true-or-false assertions. Bayes' theorem updates prior beliefs as new evidence arrives, forming the conceptual backbone of spam filtering, probabilistic retrieval, and uncertainty calibration. Well-calibrated probabilities let downstream systems decide when to answer automatically versus ask a clarifying question.",
            "artificial intelligence; probability; bayes; uncertainty; calibration",
        ),
        (
            "Multimodal AI Systems Combining Text and Vision",
            "Multimodal AI architectures process multiple data modalities—such as text, images, tables, audio, or layout geometry—within a shared representation space. In document intelligence, combining visual layout cues like headings and tables with extracted text preserves meaning that plain text scraping loses. Even simple document ingestion pipelines benefit from recognizing page boundaries, section titles, and structured metadata fields.",
            "artificial intelligence; multimodal; layout; document intelligence; representation",
        ),
    ],
    "Machine learning": [
        (
            "Supervised, Unsupervised, and Semi-Supervised Learning",
            "Supervised learning trains models on input-target pairs such as query-document features paired with relevance labels, aiming to generalize to unseen pairs. Unsupervised learning discovers latent structure—like topic clusters or anomalies—without labeled targets. Semi-supervised approaches combine a small pool of carefully labeled examples with larger volumes of unlabeled data to stretch limited annotation budgets.",
            "machine learning; supervised; unsupervised; semi-supervised; labels",
        ),
        (
            "Bias-Variance Tradeoff and Model Complexity",
            "Underfitting happens when an overly simple model carries high bias and fails to capture real relationships between features and targets. Overfitting happens when a complex model carries high variance and memorizes training noise, causing strong training scores but weak validation performance. Learning curves and validation scores across varying complexity settings help engineers pick the sweet spot that generalizes cleanly.",
            "machine learning; bias-variance; overfitting; underfitting; generalization",
        ),
        (
            "Linear and Logistic Regression Baselines",
            "Linear regression predicts continuous values while logistic regression estimates calibrated class probabilities through a sigmoid transformation of a weighted feature sum. Both serve as fast, interpretable baselines that verify whether a pipeline works end to end before introducing tree ensembles or neural networks. Inspecting standardized coefficients reveals which features positively or negatively drive predictions.",
            "machine learning; logistic regression; linear regression; baseline; interpretable",
        ),
        (
            "Decision Trees and Random Forest Ensembles",
            "Decision trees partition feature space using axis-aligned threshold rules that naturally capture non-linear interactions without requiring feature scaling. Because single deep trees overfit easily, Random Forests average predictions across many trees trained on bootstrapped samples and random feature subsets. This bagging strategy reduces variance substantially while supplying useful feature importance diagnostics.",
            "machine learning; decision tree; random forest; bagging; ensemble",
        ),
        (
            "Gradient Boosting Machines for Tabular Data",
            "Gradient boosting builds shallow decision trees sequentially, where each new tree learns to correct the residual errors made by the previous ensemble. With well-tuned learning rates, tree depth, and subsampling, gradient-boosted models routinely achieve top accuracy on structured tabular features such as query-document overlap, BM25 score, and length ratios. Early stopping on a held-out validation split guards against overfitting.",
            "machine learning; gradient boosting; residuals; tabular; early stopping",
        ),
        (
            "Support Vector Machines and Kernel Methods",
            "Support vector machines find a maximum-margin decision boundary separating classes, focusing primarily on the closest boundary instances called support vectors. Using kernel functions such as RBF projects non-linearly separable features into higher-dimensional spaces implicitly. Because SVMs optimize geometric margins, proper feature scaling is essential so large-magnitude columns do not dominate distance calculations.",
            "machine learning; svm; margin; kernel; scaling",
        ),
        (
            "K-Nearest Neighbors and Distance Metrics",
            "K-nearest neighbors is a non-parametric algorithm that predicts a sample's label based on the closest k training examples under a metric such as Euclidean distance or cosine similarity. It requires virtually no training time but incurs higher query-time search cost and degrades in very high dimensions due to the curse of dimensionality. Standardizing numeric features ensures every column contributes comparably to neighborhood distance.",
            "machine learning; knn; distance metric; cosine; curse of dimensionality",
        ),
        (
            "Regularization with L1 Lasso and L2 Ridge",
            "Regularization penalizes overly large model weights to curb overfitting and stabilize parameter estimates when features are correlated. L2 (Ridge) regularization shrinks coefficients smoothly toward zero, while L1 (Lasso) regularization encourages exact zeros and performs implicit feature selection. Controlling penalty strength through cross-validation balances fit quality against model simplicity.",
            "machine learning; regularization; ridge; lasso; overfitting",
        ),
        (
            "Handling Class Imbalance with imbalanced-learn",
            "In document search and fraud detection, irrelevant or negative examples typically outnumber relevant positives by a wide margin. Training blindly on imbalanced data biases models toward predicting the majority class and yields misleading accuracy figures. Techniques in imbalanced-learn—such as SMOTE oversampling, random undersampling, and class weighting—must always be applied strictly inside training folds rather than before splitting.",
            "machine learning; class imbalance; imbalanced-learn; smote; class weights",
        ),
        (
            "Data Leakage and How to Prevent It",
            "Data leakage occurs whenever information from the validation or test set—or from future target outcomes—accidentally influences model training or preprocessing. Common mistakes include fitting scalers on the entire dataset before splitting, including label-derived columns as input features, or letting duplicate documents appear in both train and test splits. Wrapping all transformations inside scikit-learn Pipeline objects ensures strict fold-level isolation.",
            "machine learning; data leakage; pipeline; validation; isolation",
        ),
        (
            "Learning-to-Rank Approaches for Relevance Scoring",
            "Learning-to-rank frames search ranking as a supervised ML task using three main formulations: pointwise (scoring each query-document pair independently), pairwise (predicting which of two documents ranks higher), and listwise (optimizing an entire ranking list directly). Pointwise binary classifiers built with scikit-learn provide an accessible starting point that re-scores BM25 candidates using lexical and statistical features.",
            "machine learning; learning to rank; pointwise; pairwise; relevance scoring",
        ),
        (
            "Hyperparameter Tuning with Grid and Random Search",
            "Parameters like regression weights are learned from training data, whereas hyperparameters—such as max_depth, C, or n_estimators—control the learning algorithm itself. Grid search evaluates every combination on a structured grid, while randomized search explores broader hyperparameter spaces more efficiently under a fixed compute budget. Always tune hyperparameters via inner cross-validation to keep the outer test set unbiased.",
            "machine learning; hyperparameters; grid search; random search; tuning",
        ),
        (
            "Scikit-Learn Pipelines and ColumnTransformer",
            "Scikit-learn's Pipeline chains preprocessing steps and an estimator into one unified object supporting fit, predict, and predict_proba. ColumnTransformer routes numeric columns through median imputation and scaling while sending categorical columns through OneHotEncoder without leaking test statistics. Combining both produces clean, serializable artifacts that behave identically during evaluation and live inference.",
            "machine learning; sklearn; pipeline; columntransformer; preprocessing",
        ),
        (
            "Model Serialization and Versioning with joblib",
            "Trained scikit-learn models and preprocessing pipelines are commonly persisted to disk using joblib, which handles large embedded NumPy arrays more efficiently than standard pickle. Saving the full pipeline alongside metadata—training date, schema version, feature names, and evaluation metrics—prevents silent skew between notebooks and serving APIs. Never load untrusted pickle or joblib files from unknown external sources.",
            "machine learning; joblib; serialization; versioning; deployment",
        ),
        (
            "Feature Drift and Monitoring After Deployment",
            "Even an accurate model degrades over time when incoming user queries, vocabulary trends, or document length distributions shift away from training distributions. Monitoring summary statistics such as average query length, missing-field rates, score histograms, and zero-hit query ratios catches drift early. Periodic re-evaluation on freshly curated relevance pairs verifies whether retraining is warranted.",
            "machine learning; drift; monitoring; distribution shift; retraining",
        ),
    ],
    "Deep learning": [
        (
            "Neural Networks, Perceptrons, and Backpropagation",
            "Deep neural networks stack layers of weighted linear projections and non-linear activation functions such as ReLU or GELU to learn hierarchical representations directly from raw inputs. During training, a loss function measures prediction error and backpropagation applies the chain rule of calculus to compute exact gradients for every weight. Optimization algorithms like Adam or SGD with momentum then iteratively nudge weights downhill to reduce loss.",
            "deep learning; neural network; backpropagation; relu; gradient descent",
        ),
        (
            "Transformer Architecture and Self-Attention",
            "Transformers replaced sequential recurrence with self-attention, enabling every token in a sequence to weigh and attend to every other token simultaneously in parallel. Multi-head attention captures diverse syntactic and semantic relationships across different subspaces, while positional encodings preserve word order information. This parallelism unlocked massive pretraining efficiency and underpins modern embedding models and large language models.",
            "deep learning; transformer; self-attention; multi-head; positional encoding",
        ),
        (
            "Activation Functions: ReLU, GELU, Sigmoid, and Softmax",
            "Non-linear activation functions allow stacked neural layers to approximate complex decision surfaces rather than collapsing into one linear transformation. ReLU zeroes negative values simply and efficiently, while smooth variants like GELU appear widely in transformer feed-forward layers. At output layers, sigmoid maps logits to independent binary probabilities whereas softmax produces a normalized probability distribution across mutually exclusive classes.",
            "deep learning; activation; relu; gelu; softmax",
        ),
        (
            "Dropout, Weight Decay, and Layer Normalization",
            "Deep networks contain millions of parameters and therefore require strong regularization and stabilization techniques. Dropout randomly deactivates a fraction of neurons during training to discourage brittle co-adaptation, while weight decay penalizes excessive parameter magnitudes. Layer normalization rescales hidden activations across features within each token, stabilizing gradient flow and accelerating transformer convergence.",
            "deep learning; dropout; weight decay; layer norm; regularization",
        ),
        (
            "Loss Functions for Classification and Contrastive Learning",
            "Binary cross-entropy guides models predicting whether a document is relevant to a query, while categorical cross-entropy serves multi-class classification. Contrastive and triplet loss functions power dense retrieval encoders by pulling matching query-passage embeddings closer together and pushing non-matching pairs apart. Choosing a loss aligned with the actual retrieval or ranking objective matters as much as architecture choice.",
            "deep learning; loss function; cross-entropy; contrastive; embeddings",
        ),
        (
            "Optimizers and Learning Rate Scheduling",
            "Adaptive optimizers such as AdamW combine per-parameter gradient scaling with decoupled weight decay, making them reliable defaults for training neural architectures. Learning rate warmup gradually increases step sizes during early iterations so randomly initialized layers stabilize, followed by cosine or linear decay to settle smoothly into a flat minimum. Selecting a poor learning rate often causes divergence or stalled plateaus.",
            "deep learning; optimizer; adamw; learning rate; warmup",
        ),
        (
            "Transfer Learning and Fine-Tuning Pretrained Models",
            "Fine-tuning adapts a pretrained neural backbone to a specialized domain by continuing training on a smaller labeled dataset with a conservative learning rate. Parameter-efficient approaches such as LoRA freeze original weights and train compact low-rank adapter matrices, cutting GPU memory dramatically on 6 GB laptop cards. Freezing lower layers preserves general linguistic structure while upper layers specialize on domain vocabulary.",
            "deep learning; fine-tuning; transfer learning; lora; vram",
        ),
        (
            "Dense Embeddings and Bi-Encoder Architectures",
            "Bi-encoder models map queries and documents separately into fixed-length dense vectors so document embeddings can be precomputed and indexed ahead of time. At search time, only the user query needs encoding, and cosine similarity or inner product ranks candidate documents in milliseconds. Because query and document tokens do not cross-attend during encoding, bi-encoders trade a bit of fine-grained precision for huge speed gains.",
            "deep learning; bi-encoder; dense embeddings; cosine similarity; retrieval",
        ),
        (
            "Cross-Encoders for High-Precision Reranking",
            "Unlike bi-encoders, a cross-encoder feeds the concatenated query and document together through a transformer so full token-by-token cross-attention evaluates exact semantic relevance. This yields noticeably stronger ranking accuracy on ambiguous or paraphrased queries. Because every query-document pair requires a forward pass, cross-encoders are typically used only to rerank a small shortlist of top-20 to top-50 candidates retrieved first by BM25 or a bi-encoder.",
            "deep learning; cross-encoder; reranking; cross-attention; precision",
        ),
        (
            "GPU VRAM Management and Mixed Precision Training",
            "Laptop GPUs such as the NVIDIA RTX 4050 provide 6 GB of VRAM, making memory budgeting essential when running deep learning experiments. Mixed precision (FP16 or BF16) halves tensor storage requirements and speeds up matrix multiplications on modern Tensor Cores. Gradient accumulation lets practitioners simulate larger effective batch sizes when physical mini-batches must remain small to avoid out-of-memory errors.",
            "deep learning; gpu; vram; mixed precision; gradient accumulation",
        ),
        (
            "Batching, Shuffling, and DataLoader Throughput",
            "Neural networks train on mini-batches rather than full datasets or single noisy samples, balancing GPU parallelism with frequent gradient updates. Shuffling training batches each epoch prevents models from memorizing input ordering or oscillating across grouped categories. Padding sequences dynamically to the longest item in the current batch avoids wasting compute on unnecessary pad tokens.",
            "deep learning; batching; shuffling; padding; dataloader",
        ),
        (
            "Vanishing and Exploding Gradients",
            "When multiplying many layer Jacobians during backpropagation, gradients can shrink exponentially toward zero (vanishing) or grow uncontrollably (exploding). Residual skip connections give gradients a clean additive highway straight back through deep stacks, while gradient clipping caps extreme norm spikes before optimizer updates. Together with normalization and careful initialization, these mechanisms enabled stable training of very deep networks.",
            "deep learning; vanishing gradient; residual; gradient clipping; stability",
        ),
        (
            "Quantization for Lightweight Local Deployment",
            "Post-training quantization converts 32-bit floating-point model weights into 8-bit or 4-bit representations, shrinking disk footprint and memory bandwidth dramatically. While minor accuracy degradation can occur on sensitive tasks, quantized models frequently run several times faster on consumer laptops and edge CPUs. Quantization is especially practical when deploying local semantic search encoders alongside an API server.",
            "deep learning; quantization; int8; int4; inference",
        ),
        (
            "Convolutional Neural Networks Overview",
            "Convolutional neural networks (CNNs) apply shared spatial filters that slide across images or grids, capturing local edges, textures, and high-level shapes efficiently. Translation equivariance and pooling layers keep parameter counts far lower than fully connected layers on image data. In document processing, CNNs assist with optical character recognition, page layout segmentation, and table boundary detection.",
            "deep learning; cnn; convolution; pooling; ocr",
        ),
        (
            "Recurrent Networks and Long-Range Memory Limits",
            "Recurrent neural networks (RNNs) and gated variants like LSTM and GRU process tokens sequentially while maintaining a hidden state vector summarizing earlier context. Although gating mitigated severe vanishing gradients compared to vanilla RNNs, sequential dependency prevented parallel GPU training across long documents. Transformers largely superseded RNNs in modern NLP while RNNs remain instructive for understanding sequence modeling history.",
            "deep learning; rnn; lstm; sequence; hidden state",
        ),
    ],
    "Natural language processing": [
        (
            "Tokenization Strategies: Word, Subword, and BPE",
            "Tokenization splits raw text into discrete units before indexing or feeding text into neural networks. Whitespace and regex tokenization work well for BM25 keyword search, whereas modern transformers rely on subword algorithms like Byte-Pair Encoding (BPE) or WordPiece. Subword vocabularies handle rare technical jargon and misspelled words gracefully by decomposing them into familiar morphemes instead of collapsing them to an unknown token.",
            "nlp; tokenization; bpe; wordpiece; subword",
        ),
        (
            "Text Normalization: Lowercasing, Punctuation, and Unicode",
            "Text normalization converts superficially different surface forms—such as 'FastAPI', 'fastapi', or curly versus straight quotes—into a consistent canonical representation. Normalizing Unicode compatibility forms (NFKC), collapsing repeated whitespace, and stripping invisible control characters prevent index fragmentation during search. Overly aggressive normalization can hurt technical text, however, so symbols like C++, versions, and acronyms require careful rules.",
            "nlp; normalization; unicode; lowercasing; punctuation",
        ),
        (
            "Stopwords Removal and Its Tradeoffs in Search",
            "Stopwords are high-frequency grammatical terms like 'the', 'is', 'of', and 'and' that carry little standalone topical meaning. Removing stopwords shrinks index size and cuts noise in classic bag-of-words analysis. Yet in phrase queries or technical contexts—such as 'to be or not to be' or 'not relevant'—removing stopwords or negations can distort user intent, so modern BM25 and transformer pipelines apply removal cautiously.",
            "nlp; stopwords; bag of words; negation; search",
        ),
        (
            "Stemming versus Lemmatization",
            "Stemming uses heuristic suffix-stripping rules—like the Porter stemmer—to map words such as 'retrieving', 'retrieved', and 'retrieval' to a shared root, sometimes producing non-dictionary stems. Lemmatization consults morphological dictionaries and part-of-speech tags to return valid base forms such as 'running' to 'run'. Both boost lexical recall on small corpora, though exact technical names and library identifiers must be protected from mangling.",
            "nlp; stemming; lemmatization; morphology; recall",
        ),
        (
            "TF-IDF Vectorization and Sparse Representations",
            "Term Frequency-Inverse Document Frequency (TF-IDF) scores each word higher when it appears frequently inside a document and lower when it appears across almost every document in the corpus. Representing documents as sparse TF-IDF vectors gives a fast, interpretable baseline for similarity search and text classification via scikit-learn. Its primary limitation is vocabulary mismatch when queries use synonyms absent from the document.",
            "nlp; tf-idf; sparse vectors; sklearn; vocabulary mismatch",
        ),
        (
            "Word Embeddings and Semantic Geometry",
            "Static word embedding methods such as Word2Vec and GloVe learn dense vectors from co-occurrence statistics so words appearing in similar contexts occupy neighboring coordinates in vector space. Unlike sparse one-hot vectors, dense embeddings naturally capture graded similarity between related concepts like 'query' and 'question'. Their limitation is assigning one fixed vector per word type regardless of polysemous context.",
            "nlp; word embeddings; word2vec; glove; semantics",
        ),
        (
            "Contextual Embeddings from Language Models",
            "Contextual encoders generate distinct token vectors depending on surrounding sentence context, easily distinguishing 'Python' the programming language from 'python' the snake. Mean pooling or CLS pooling aggregates token representations into sentence- or passage-level vectors suitable for semantic search. Contextual embeddings bridge lexical gaps when users phrase questions differently from source documentation.",
            "nlp; contextual embeddings; pooling; polysemy; semantic search",
        ),
        (
            "N-Grams and Phrase Modeling in Text Analysis",
            "An n-gram is a contiguous sequence of n tokens, such as the bigram 'machine learning' or the trigram 'retrieval augmented generation'. Modeling bigrams and trigrams preserves local word order that pure unigram bag-of-words counts discard, distinguishing 'not relevant' from 'relevant'. In TF-IDF and EDA, top n-grams quickly reveal recurring technical themes across a corpus.",
            "nlp; n-grams; bigrams; phrases; bag of words",
        ),
        (
            "Named Entity Recognition in Technical Documents",
            "Named Entity Recognition (NER) locates and classifies spans such as people, organizations, locations, software libraries, dates, or product codes inside unstructured text. Extracted entities become valuable metadata filters inside search systems, allowing users to slice results cleanly by framework, version, or component. Domain-specific terminology often benefits from curated keyword dictionaries or lightweight fine-tuned taggers.",
            "nlp; ner; entities; metadata; information extraction",
        ),
        (
            "Part-of-Speech Tagging and Syntactic Structure",
            "Part-of-speech tagging labels each token as a noun, verb, adjective, or other grammatical category based on context. Noun phrases frequently anchor informative search keywords and document titles, while verbs clarify actions and relationships. Syntactic parsing extends tagging into dependency trees that support relation extraction and accurate lemmatization.",
            "nlp; pos tagging; syntax; noun phrases; dependency parsing",
        ),
        (
            "Document Similarity Using Jaccard and Cosine Metrics",
            "Jaccard similarity measures the ratio of shared unique tokens to the total union of unique tokens between two texts, offering a fast, parameter-free measure of lexical overlap. Cosine similarity computes the normalized dot product between vector representations, making it less sensitive to raw document length differences. Combining lexical overlap signals like Jaccard with BM25 scores provides strong complementary features for relevance scoring.",
            "nlp; jaccard; cosine similarity; token overlap; lexical",
        ),
        (
            "Text Summarization: Extractive versus Abstractive",
            "Extractive summarization selects and stitches together the highest-scoring sentences directly from the source document, guaranteeing factual fidelity to original wording. Abstractive summarization uses generative models to paraphrase and synthesize concise overviews, improving readability at the risk of hallucinating unsupported details. Search result snippets typically rely on extractive window highlighting around matched query terms.",
            "nlp; summarization; extractive; abstractive; snippets",
        ),
        (
            "Sentiment Analysis and Text Classification",
            "Text classification assigns predefined labels such as topic category, urgency, intent, or sentiment polarity to documents or queries. Classic pipelines pair TF-IDF n-grams with logistic regression or linear SVM and remain remarkably strong baselines on compact datasets. Understanding user query intent—for instance definition lookup versus troubleshooting—can dynamically tailor retrieval depth and ranking weights.",
            "nlp; text classification; sentiment; intent; tf-idf",
        ),
        (
            "Sentence Boundary Detection and Chunk Hygiene",
            "Splitting text into clean chunks requires respecting sentence and paragraph boundaries rather than slicing blindly mid-word at fixed character indices. Naive period splitting breaks on abbreviations like 'e.g.', version numbers like '3.10.11', and decimal scores like '0.85'. Proper sentence-aware chunking preserves coherent factual propositions inside each indexed passage.",
            "nlp; sentence splitting; chunking; abbreviations; coherence",
        ),
        (
            "Lexical versus Semantic Understanding Limits",
            "Lexical methods excel when queries contain exact rare identifiers—such as 'InMemoryBM25Retriever', error codes, or chemical formulas—where semantic encoders may blur distinct tokens. Semantic methods excel when users paraphrase concepts using synonyms not literally written in the passage. Recognizing the complementary failure modes of both paradigms motivates modern hybrid retrieval architectures.",
            "nlp; lexical; semantic; synonyms; hybrid",
        ),
    ],
    "Haystack": [
        (
            "Haystack Architecture: Documents, Stores, and Pipelines",
            "Haystack is a modular open-source Python framework for building search, retrieval, and question-answering systems out of composable building blocks. Its core abstractions include Document objects holding text and metadata, DocumentStores persisting searchable records, Components performing focused operations, and Pipelines wiring components into directed execution graphs. This separation lets teams swap BM25 for dense or hybrid retrieval without rewriting application logic.",
            "haystack; architecture; document store; pipeline; components",
        ),
        (
            "Creating and Inspecting Haystack Document Objects",
            "In Haystack, every indexed item is represented as a Document dataclass containing a unique id, text content, optional embedding vector, optional relevance score, and a flexible meta dictionary. Storing fields like title, category, source, and chunk_index inside meta preserves full provenance throughout retrieval and UI rendering. Clean, non-empty content fields are essential because retrievers index and score directly against document content.",
            "haystack; document; metadata; provenance; dataclass",
        ),
        (
            "InMemoryDocumentStore for Fast Prototyping",
            "InMemoryDocumentStore keeps documents and optional embeddings directly in RAM with zero external server setup, making it ideal for local development, unit tests, and smoke tests. Documents are added via write_documents and can be filtered using structured metadata conditions. Because data disappears when the Python process exits, production deployments typically transition to persistent backends such as Elasticsearch, OpenSearch, Qdrant, or Weaviate.",
            "haystack; inmemorydocumentstore; prototyping; local; storage",
        ),
        (
            "Keyword Retrieval with InMemoryBM25Retriever",
            "InMemoryBM25Retriever ranks documents stored in an InMemoryDocumentStore using the BM25 lexical scoring function with configurable top_k and optional metadata filters. It runs entirely on CPU with no API keys or downloaded neural weights, making it an ideal reproducible baseline. Inspecting returned doc.score values reveals relative term-matching strength across candidate passages for a given query.",
            "haystack; inmemorybm25retriever; bm25; top_k; baseline",
        ),
        (
            "Building Directed Pipelines in Haystack 3",
            "Haystack Pipelines connect named components explicitly using add_component and connect methods, verifying input and output socket type compatibility automatically. Even a single-component BM25 pipeline can later expand to include metadata filters, document splitters, rankers, and answer generators cleanly. Calling pipeline.run with nested component dictionaries keeps execution explicit, inspectable, and easy to unit test.",
            "haystack; pipeline; add_component; connect; sockets",
        ),
        (
            "Document Splitting and Chunk Overlap Strategies",
            "Long documents often mix multiple subtopics and exceed retriever or generator context limits, diluting BM25 or embedding relevance scores. Document splitters break large texts into shorter passages by word, sentence, or page count while applying a small overlap window so key ideas spanning chunk boundaries remain intact. Recording parent_document_id and chunk_index in metadata lets interfaces link retrieved snippets back to full articles.",
            "haystack; splitting; chunking; overlap; metadata",
        ),
        (
            "Metadata Filtering in Haystack Retrievers",
            "Metadata filters restrict candidate documents before or during retrieval using structured comparison operators such as ==, in, >, or logical AND/OR combinations. Filtering by category='FastAPI' or source narrows search space and boosts precision whenever users explicitly pick a facet in the UI. Designing clean, consistent metadata keys during ingestion unlocks expressive filtering later with zero re-indexing effort.",
            "haystack; filters; metadata; faceted search; precision",
        ),
        (
            "Custom Components Using the @component Decorator",
            "Developers extend Haystack by writing standard Python classes marked with the @component decorator and declaring output socket types via @component.output_types. A custom component could compute query-document lexical overlap features, apply a trained scikit-learn relevance scorer, or format API citations cleanly. Because custom components obey the same socket contracts as built-in nodes, they integrate seamlessly into existing pipelines.",
            "haystack; custom component; decorator; output types; extensibility",
        ),
        (
            "Indexing Pipelines Versus Query Pipelines",
            "Haystack systems cleanly separate offline indexing pipelines from online query pipelines. Indexing pipelines load raw files, clean text, remove duplicates, split long articles into chunks, optionally compute embeddings, and write Documents into the store. Query pipelines receive a user question, retrieve candidate passages, optionally rerank or score them, and return ranked outputs with minimal latency.",
            "haystack; indexing pipeline; query pipeline; separation; latency",
        ),
        (
            "Hybrid Retrieval Combining BM25 and Dense Search",
            "A hybrid Haystack pipeline runs a keyword retriever (BM25) and a dense embedding retriever in parallel against the same query, then fuses their ranked lists using a DocumentJoiner component. Methods like Reciprocal Rank Fusion combine rankings cleanly even though BM25 scores and cosine similarities occupy completely different numerical scales. Hybrid retrieval captures both exact keyword matches and semantic paraphrases.",
            "haystack; hybrid retrieval; documentjoiner; rrf; bm25",
        ),
        (
            "Document Ranking and Reranker Integration",
            "After fast first-stage retrieval narrows thousands of passages down to a top-k candidate set, Haystack rankers reorder those candidates using stronger relevance signals. Rankers can wrap cross-encoder transformers, diversity filters, or custom scikit-learn ML relevance scoring models. Two-stage retrieve-then-rerank pipelines preserve responsive query speed while materially improving top-3 ranking quality.",
            "haystack; ranker; reranking; two-stage; relevance",
        ),
        (
            "Write Policies for Duplicate Document Handling",
            "When writing Documents into a Haystack store, duplicate policy settings such as OVERWRITE, SKIP, or FAIL govern how colliding document IDs behave. Choosing an explicit policy—alongside deterministic content hashing or upstream deduplication—prevents silently inflating corpus statistics or returning identical snippets twice. Proper duplicate handling directly preserves clean BM25 inverse document frequency estimates.",
            "haystack; duplicate policy; overwrite; skip; indexing",
        ),
        (
            "Local PDF Ingestion with PyPDF and Haystack",
            "In local environments without heavy OCR suites, pypdf extracts embedded text page by page from PDF reports and manuals while preserving page numbers for citations. Cleaning broken line wraps, headers, and repeated footers before creating Haystack Document objects improves retrieval quality substantially. Recording source filename and page number in metadata enables clickable evidence tracing inside search UIs.",
            "haystack; pypdf; pdf ingestion; page metadata; extraction",
        ),
        (
            "Pipeline Serialization to YAML for Reproducibility",
            "Haystack pipelines can serialize their component graph and parameters into human-readable YAML files via dumps or dump. Storing pipeline configuration separately from Python code lets teams review retrieval changes like top_k or BM25 parameters cleanly in Git diffs. YAML serialization also simplifies sharing standardized indexing and query pipelines across local notebooks and API services.",
            "haystack; yaml; serialization; reproducibility; config",
        ),
        (
            "Evaluating Haystack Retrieval Without External APIs",
            "Retrieval components can be evaluated completely offline using labeled query-document relevance pairs—no LLM judge or paid API required. Standard metrics such as Recall@k, Precision@k, Mean Reciprocal Rank (MRR), and NDCG@k quantify whether known relevant documents rise to the top of retrieved results. Tracking baseline BM25 scores establishes a transparent benchmark before introducing ML rerankers or embeddings.",
            "haystack; evaluation; offline; recall; mrr",
        ),
    ],
    "Information retrieval": [
        (
            "How the BM25 Probabilistic Ranking Algorithm Works",
            "Okapi BM25 scores a document against a query by combining term frequency (TF), inverse document frequency (IDF), and document length normalization. Unlike naive raw term counting, BM25 applies diminishing returns controlled by parameter k1 so repeating a word ten times does not yield ten times the score. Parameter b controls length normalization so very long documents do not automatically outrank focused, concise passages that answer the query directly.",
            "information retrieval; bm25; tf-idf; length normalization; k1",
        ),
        (
            "Inverted Index Data Structures for Fast Search",
            "An inverted index maps every unique term in a corpus to a postings list containing the documents where that term occurs, along with term frequency or token positions. Instead of scanning every document linearly on each query, the search engine intersects or merges only the postings lists for query terms. Inverted indexes enable sub-millisecond keyword retrieval even across millions of text records.",
            "information retrieval; inverted index; postings list; latency; keywords",
        ),
        (
            "Precision@k and Recall@k Explained",
            "Precision@k measures what fraction of the top k retrieved documents are actually relevant to the user's query, emphasizing cleanliness at the top of results. Recall@k measures what fraction of all truly relevant documents in the corpus were successfully recovered within the top k results. Because increasing k typically raises recall while lowering precision, evaluating both metrics across k=1, 3, 5, and 10 reveals retrieval tradeoffs clearly.",
            "information retrieval; precision@k; recall@k; top-k; tradeoffs",
        ),
        (
            "Mean Reciprocal Rank (MRR) for First-Hit Quality",
            "Reciprocal Rank equals 1 divided by the rank position of the first relevant document returned for a query—1.0 for rank 1, 0.5 for rank 2, and 0.33 for rank 3. Mean Reciprocal Rank averages this value across a benchmark query set. MRR is particularly informative for question-answering and lookup interfaces where users care strongly about finding one authoritative answer near the very top.",
            "information retrieval; mrr; reciprocal rank; ranking; evaluation",
        ),
        (
            "Normalized Discounted Cumulative Gain (NDCG@k)",
            "NDCG@k evaluates graded relevance rankings by awarding higher weight to relevant documents placed near rank 1 and applying a logarithmic discount as rank increases. Dividing Discounted Cumulative Gain by the ideal possible ordering normalizes scores between 0 and 1 across queries with differing numbers of relevant documents. NDCG@k is the gold-standard metric for comparing BM25 against learned reranking models.",
            "information retrieval; ndcg; dcg; graded relevance; ranking",
        ),
        (
            "Query Expansion and Synonym Handling",
            "Users frequently phrase queries using everyday words or abbreviations that differ from formal terminology inside technical documentation—for example searching 'RAG' versus 'Retrieval-Augmented Generation'. Query expansion appends curated synonyms, acronym expansions, or pseudo-relevance feedback terms to improve lexical recall. Careless expansion can introduce off-topic drift, so expanded terms should receive lower weight than the original user query.",
            "information retrieval; query expansion; synonyms; acronyms; recall",
        ),
        (
            "Score Normalization and Reciprocal Rank Fusion",
            "BM25 produces unbounded positive scores that depend on query length and corpus size, whereas cosine similarity lives strictly in [-1, 1]. Combining heterogeneous retrievers naively by summing raw scores causes whichever scale has larger variance to dominate. Reciprocal Rank Fusion sidesteps scale mismatch by merging rank positions via 1/(c + rank), while min-max scaling handles score-level calibration inside controlled experiments.",
            "information retrieval; score normalization; rrf; fusion; hybrid",
        ),
        (
            "Boolean Retrieval and Metadata Faceting",
            "Classic Boolean retrieval matches documents exactly using logical AND, OR, and NOT expressions over terms or structured attributes. While Boolean logic alone lacks relevance ranking, combining hard metadata facets (such as category, date range, or source type) with ranked BM25 scoring gives users crisp control over both scope and ordering. Faceted search reduces cognitive overload in growing document libraries.",
            "information retrieval; boolean; facets; filtering; scope",
        ),
        (
            "Corpus Deduplication and IDF Integrity",
            "Exact or near-duplicate documents skew inverse document frequency statistics and clutter top-k result lists with repetitive content that wastes screen space. Detecting duplicates via normalized text hashes, exact content matching, or MinHash similarity cleans the corpus prior to indexing. Removing duplicates improves both user-facing diversity and offline relevance metric trustworthiness.",
            "information retrieval; deduplication; idf; diversity; hashing",
        ),
        (
            "Hard Negatives Versus Easy Negatives in Evaluation",
            "An easy negative is an irrelevant document from a completely unrelated topic that any basic keyword matcher rejects effortlessly. A hard negative shares vocabulary or belongs to an adjacent topic yet fails to answer the specific query. Including realistic hard negatives inside evaluation datasets prevents inflated, overly optimistic benchmark scores and tests true fine-grained relevance discrimination.",
            "information retrieval; hard negatives; evaluation; benchmark; discrimination",
        ),
        (
            "Position Bias and Result Presentation",
            "In live search applications, users disproportionately click results near the top of page one regardless of subtle quality differences—a phenomenon called position bias. Highlighting matched query terms, displaying clean titles alongside concise content snippets, and surfacing transparent scores help users inspect relevance quickly. Raw click logs require debiasing before serving directly as ground-truth training labels.",
            "information retrieval; position bias; snippets; click logs; presentation",
        ),
        (
            "Zero-Hit Queries and Fallback Strategies",
            "Strict keyword retrieval can return zero matches when queries contain typos, unfamiliar abbreviations, or natural conversational phrasing. Monitoring zero-hit rates exposes vocabulary gaps inside knowledge bases. Practical fallbacks include fuzzy character matching, relaxing conjunctive filters, showing top category browse cards, or combining keyword lookup with dense semantic retrieval.",
            "information retrieval; zero-hit; fuzzy matching; fallback; recall",
        ),
        (
            "Passage Retrieval Versus Full-Document Retrieval",
            "Indexing whole multi-page documents forces unrelated paragraphs to compete inside a single relevance score, making pinpointing exact answers harder. Passage-level retrieval splits articles into coherent chunks so each paragraph receives a targeted score. Returning both the matched passage and its parent document title preserves precision while keeping broader context accessible.",
            "information retrieval; passage retrieval; chunking; granularity; context",
        ),
        (
            "Benchmark Construction and Relevance Judgments",
            "A credible information retrieval benchmark pairs a realistic query set with explicit relevance judgments created under documented annotation guidelines. Binary judgments label pairs as relevant (1) or irrelevant (0), while graded schemes capture partial relevance (0, 1, 2). Separating query creation from tuning prevents overfitting keywords to specific test prompts and yields honest comparisons across retrieval versions.",
            "information retrieval; benchmark; qrels; relevance judgments; annotation",
        ),
        (
            "Latency Versus Recall in Multi-Stage Retrieval",
            "Modern search architectures operate as a funnel: fast candidate generators like inverted BM25 indexes or approximate nearest neighbors scan large corpora in milliseconds to gather top-100 items. Slower, richer scoring stages—such as ML rerankers or cross-encoders—then inspect only those shortlist candidates to polish the top 10. This multi-stage funnel achieves high quality without sacrificing interactive response times.",
            "information retrieval; multi-stage; funnel; latency; approximate nearest neighbors",
        ),
    ],
    "Retrieval-Augmented Generation": [
        (
            "What Is Retrieval-Augmented Generation (RAG)?",
            "Retrieval-Augmented Generation (RAG) pairs an information retrieval engine with a language generation model so answers are grounded in external documents fetched at query time. Instead of memorizing every domain fact inside static neural weights, the system searches an up-to-date corpus, inserts top retrieved passages into a structured prompt, and asks the generator to synthesize a cited answer. RAG lowers hallucinations, supports instant document updates, and preserves auditability.",
            "rag; retrieval augmented generation; grounding; llm; citations",
        ),
        (
            "End-to-End RAG Pipeline Stages",
            "A standard RAG pipeline comprises two decoupled phases: offline ingestion and online querying. Offline ingestion parses source documents, cleans text, splits passages into chunks, and indexes them into a keyword, vector, or hybrid store. Online querying retrieves top-k relevant passages, optionally reranks them, builds a grounded prompt containing context and citation IDs, generates a concise answer, and returns both the text and supporting evidence.",
            "rag; pipeline; ingestion; retrieval; prompt",
        ),
        (
            "Chunk Size and Overlap Tradeoffs in RAG",
            "Tiny chunks often lose surrounding qualifiers such as units, conditions, or exceptions, yielding fragmented answers. Oversized chunks waste prompt context budget and bury the decisive sentence amid irrelevant background paragraphs—an effect sometimes called 'lost in the middle'. Testing chunk sizes around 150 to 400 words with 10 to 20 percent overlap balances self-contained context against crisp retrieval accuracy.",
            "rag; chunk size; overlap; context window; lost in the middle",
        ),
        (
            "Why Retrieval Quality Caps RAG Answer Quality",
            "Even the strongest language model cannot synthesize a correct grounded answer if the retriever fails to pull the relevant passage into the prompt context. Consequently, engineers should optimize and measure retrieval metrics—Recall@k, MRR, and NDCG@k—before spending time tweaking prompt wording or swapping generators. High-precision reranking further reduces distractor noise that can confuse answer synthesis.",
            "rag; retrieval quality; recall; distractors; optimization",
        ),
        (
            "Prompt Grounding and Source Citation Design",
            "Effective RAG prompts explicitly instruct the generator to rely strictly on provided context snippets, quote or reference document IDs inline, and admit clearly when the context lacks sufficient evidence. Wrapping each passage with numbered headers such as [DOC_014] helps downstream UIs convert references into clickable source panels. Explicit grounding rules make answers verifiable by human reviewers in seconds.",
            "rag; prompt engineering; citations; grounding; refusal",
        ),
        (
            "Handling Unanswerable Queries Gracefully",
            "Users inevitably ask questions whose answers do not exist in the indexed knowledge base. Setting minimum retrieval score thresholds and instructing the system to reply 'insufficient evidence in indexed documents' prevents confident fabrication. Logging unanswerable queries also reveals concrete gaps to prioritize when curating new knowledge base articles.",
            "rag; unanswerable; threshold; abstention; safety",
        ),
        (
            "Evaluating RAG: Faithfulness, Relevance, and Context",
            "Evaluating RAG breaks down into three distinct lenses: context relevance (did retrieval fetch the right passages?), faithfulness or groundedness (are generated claims strictly supported by the fetched context?), and answer relevance (does the final reply actually address the user's question?). Decoupling these checks pinpoints whether a failure stemmed from poor chunking, weak retrieval, or unsupported generation.",
            "rag; evaluation; faithfulness; context relevance; answer relevance",
        ),
        (
            "Hybrid RAG Using BM25 and Dense Retrievers",
            "Pure vector RAG sometimes misses exact acronyms, error codes, or library names like 'uvicorn', whereas pure BM25 misses conceptual paraphrases. Hybrid RAG retrieves candidates via both lexical BM25 and dense embeddings, fuses them via Reciprocal Rank Fusion, and feeds the unified shortlist to a reranker. This complementary setup improves robustness across diverse technical question styles.",
            "rag; hybrid rag; bm25; dense; fusion",
        ),
        (
            "Query Rewriting and Multi-Turn Context Resolution",
            "In conversational search, follow-up questions like 'How do I scale it?' omit the subject mentioned in the previous turn. Query rewriting transforms elliptical follow-ups into standalone search queries—for example 'How do I scale numerical features with StandardScaler?'—before calling the retriever. Rewriting dramatically boosts retrieval accuracy without polluting the vector store with chat history.",
            "rag; query rewriting; conversational; follow-up; context",
        ),
        (
            "Context Compression and Reranking Before Generation",
            "Passing twenty raw passages to a generator inflates latency, cost, and distraction risk. Two-stage RAG retrieves a broad shortlist and then applies a reranker or extractive sentence selector to keep only the highest-value snippets inside the prompt. Compact, high-signal context consistently yields clearer, more accurate answers.",
            "rag; context compression; reranking; latency; signal-to-noise",
        ),
        (
            "Access Control and Metadata Security in RAG",
            "Enterprise document stores often hold public manuals alongside restricted HR or legal documents. Permission filtering must happen inside the retriever using mandatory metadata filters tied to the authenticated user's roles—never merely asking a generator to 'ignore confidential text' in a prompt. Enforcing document-level access control before context assembly prevents sensitive data leaks.",
            "rag; access control; metadata filters; security; permissions",
        ),
        (
            "Local RAG Without Paid APIs",
            "Practitioners can build functional RAG architectures locally without external API keys by pairing Haystack's InMemoryDocumentStore and BM25 retriever with open-weight compact generators or extractive answer selection. Keeping retrieval, feature scoring, and API serving strictly offline eliminates recurring billing risk, respects data privacy, and ensures reproducible demos on consumer laptops.",
            "rag; local rag; offline; open source; privacy",
        ),
        (
            "Updating Knowledge Bases Incrementally",
            "One flagship advantage of RAG over model fine-tuning is rapid knowledge freshness: adding a newly revised document or deleting an outdated policy requires only updating the document store index rather than retraining billions of parameters. Tracking document hashes and modification timestamps enables incremental re-indexing that touches only changed records.",
            "rag; incremental indexing; freshness; updates; hashes",
        ),
        (
            "Common RAG Failure Modes and Diagnostics",
            "Frequent RAG pitfalls include missing PDF extraction text (such as scanned images without OCR), broken table rows, ambiguous chunk pronouns, overly strict metadata filters yielding zero hits, and stale duplicate records dominating top-k slots. Inspecting intermediate retrieved passages side by side with scores exposes most root causes immediately before changing any model.",
            "rag; debugging; failure modes; diagnostics; ocr",
        ),
        (
            "Extractive Question Answering as a Reliable Stepping Stone",
            "Before deploying full free-form text generation, extractive search and QA highlight the exact matching sentence or passage straight from indexed documents alongside its relevance score. Because no tokens are hallucinated, extractive answers guarantee verbatim faithfulness while testing the entire ingestion, indexing, and scoring backbone end to end.",
            "rag; extractive qa; verbatim; faithfulness; baseline",
        ),
    ],
    "FastAPI": [
        (
            "Introduction to FastAPI for ML Microservices",
            "FastAPI is a modern, high-performance Python web framework built on Starlette and Pydantic for designing typed REST APIs. It automatically parses JSON bodies, validates incoming parameters via Python type hints, and generates interactive OpenAPI/Swagger documentation at /docs with zero extra boilerplate. FastAPI integrates smoothly into ML and Haystack projects to decouple backend search pipelines from Streamlit or web frontends.",
            "fastapi; rest api; starlette; pydantic; swagger",
        ),
        (
            "Request and Response Validation with Pydantic Models",
            "Defining explicit Pydantic BaseModel schemas for search requests—such as query string constraints and top_k bounds between 1 and 50—catches malformed inputs immediately and returns clear HTTP 422 errors. Typed response models enforce consistent JSON output keys including document_id, title, score, and snippet. Explicit schemas protect frontend clients against accidental backend contract drift.",
            "fastapi; pydantic; validation; schema; http 422",
        ),
        (
            "Running FastAPI Applications with Uvicorn",
            "Uvicorn is a lightweight ASGI web server designed to run asynchronous Python frameworks like FastAPI reliably on Windows, macOS, and Linux. During local development, running uvicorn with --reload restarts the server automatically whenever Python source files change. Production deployments run without auto-reload, bind explicit hosts and ports, and pair Uvicorn workers with structured access logging.",
            "fastapi; uvicorn; asgi; reload; serving",
        ),
        (
            "Dependency Injection for Shared Document Stores",
            "Loading an ML model or indexing thousands of Haystack documents on every HTTP request would ruin latency. FastAPI's Depends mechanism and lifespan startup hooks initialize expensive resources—such as the InMemoryDocumentStore, BM25 retriever, and serialized sklearn scorer—exactly once at startup and inject them cleanly into route handlers. Dependency injection also simplifies swapping real retrievers for mock doubles during unit tests.",
            "fastapi; dependency injection; lifespan; startup; caching",
        ),
        (
            "Designing Clean Search and Health Endpoints",
            "A well-structured document search API exposes a lightweight GET /health endpoint returning service status and indexed document count, alongside a POST /search endpoint accepting a query, top_k, and optional category filter. Returning consistent HTTP status codes—200 for success, 400/422 for invalid inputs, and 404 for unknown document IDs—makes monitoring and client integration straightforward.",
            "fastapi; endpoints; health check; rest; status codes",
        ),
        (
            "Handling File Uploads with python-multipart",
            "Uploading PDF or CSV files to a FastAPI ingestion endpoint requires python-multipart to parse multipart/form-data payloads. Route handlers should inspect allowed file extensions, enforce maximum upload size limits, sanitize filenames against path traversal, and parse content safely before indexing new documents. Returning the count of indexed chunks confirms ingestion succeeded cleanly.",
            "fastapi; file upload; multipart; security; pdf",
        ),
        (
            "Async Endpoints Versus Sync Endpoints in FastAPI",
            "FastAPI executes regular def endpoints in an external worker threadpool so blocking CPU or synchronous file operations do not stall the asyncio event loop. Use async def only when awaiting genuinely asynchronous libraries such as httpx or async database drivers. Calling heavy blocking NumPy or Haystack functions directly inside an async def handler can freeze concurrent requests.",
            "fastapi; async; sync; threadpool; concurrency",
        ),
        (
            "CORS Configuration for Frontend Integration",
            "When a browser-based frontend served from one origin calls a FastAPI backend on another port, browsers enforce Cross-Origin Resource Sharing (CORS) policies. FastAPI's CORSMiddleware lets developers whitelist specific trusted origins, HTTP methods, and headers explicitly. Avoid wildcard allow_origins=['*'] combined with credentials in production environments.",
            "fastapi; cors; middleware; origins; security",
        ),
        (
            "Testing FastAPI Routes with TestClient",
            "FastAPI ships with TestClient built on httpx so engineers can exercise endpoints in memory without starting a separate Uvicorn network socket. Automated tests can verify /health responses, confirm /search returns ranked documents for real queries, and assert HTTP 422 validation failures on empty queries or negative top_k values. In-memory API tests run rapidly and reproducibly inside CI.",
            "fastapi; testclient; testing; httpx; assertions",
        ),
        (
            "Structured Error Handling and Exception Handlers",
            "Registering custom exception handlers via @app.exception_handler lets APIs translate internal domain errors—such as missing datasets or empty indexes—into clean JSON error payloads with predictable fields. Avoid leaking raw stack traces or local filesystem secrets inside client-facing HTTP 500 responses. Instead, log full tracebacks internally alongside a correlation request ID for rapid debugging.",
            "fastapi; error handling; exception handler; json; security",
        ),
        (
            "API Versioning and Backward Compatibility",
            "Prefixing routes with a version namespace such as /api/v1/search allows teams to introduce breaking response changes later under /api/v2 without breaking existing clients or demos. Grouping related endpoints inside APIRouter modules keeps main.py compact as an application grows. Explicit versioning reflects sound engineering discipline even on compact portfolio projects.",
            "fastapi; versioning; apirouter; architecture; compatibility",
        ),
        (
            "Environment Configuration Without Hardcoded Secrets",
            "FastAPI apps should read runtime settings—like port numbers, dataset paths, or optional API toggles—from environment variables or Pydantic BaseSettings rather than hardcoding values in source files. Providing an empty .env.example template documents expected variables without ever committing real credentials to Git. Local-first projects run safely with zero secrets required.",
            "fastapi; config; env; secrets; settings",
        ),
        (
            "Pagination and Filtering Query Parameters",
            "Exposing optional query parameters like category, limit, and offset keeps large document listing endpoints responsive and easy to navigate. Validating limit ceilings prevents clients from requesting tens of thousands of records in one payload. Combining metadata filters with ranked search results delivers flexible exploration inside dashboards and API consumers.",
            "fastapi; pagination; filtering; query parameters; limit",
        ),
        (
            "Request Timing and Lightweight Logging Middleware",
            "Adding a small HTTP middleware that records method, path, response status code, and elapsed milliseconds provides instant visibility into retrieval latency bottlenecks. Monitoring query execution time separately from document startup indexing highlights whether slowness stems from preprocessing, BM25 retrieval, or downstream serialization.",
            "fastapi; middleware; latency; logging; profiling",
        ),
        (
            "Interactive OpenAPI Documentation and Curl Probes",
            "One signature productivity boost of FastAPI is automatic generation of interactive Swagger UI (/docs) and ReDoc (/redoc) directly from type annotations and docstrings. Adding concise field descriptions and realistic example payloads lets teammates test /search queries directly inside the browser without writing scripts first. Clear API documentation also makes internship project reviews effortless.",
            "fastapi; openapi; swagger; redoc; documentation",
        ),
    ],
    "Streamlit": [
        (
            "Building Interactive Data Apps with Streamlit",
            "Streamlit transforms plain Python scripts into interactive browser applications for exploring datasets, inspecting search results, and visualizing model metrics without writing HTML, CSS, or JavaScript. Every time a user interacts with a widget such as a text box or slider, Streamlit reruns the script top to bottom to reflect updated state. Its clean API makes it a favorite prototyping frontend for AI and ML internship demos.",
            "streamlit; frontend; prototyping; python ui; dashboard",
        ),
        (
            "Caching Datasets and Document Stores with @st.cache_resource",
            "Because Streamlit reruns the script on every interaction, repeatedly reloading CSV files or rebuilding a Haystack InMemoryDocumentStore would cause noticeable lag. Decorating data loaders with @st.cache_data caches serializable DataFrames safely, while @st.cache_resource caches non-serializable singleton objects like retrievers and ML models across reruns. Proper caching keeps search interactions crisp and instantaneous.",
            "streamlit; cache_data; cache_resource; performance; reruns",
        ),
        (
            "Search Interface Widgets and Layout Patterns",
            "Streamlit offers text_input for search queries, selectbox and multiselect for category filters, slider for selecting top_k results, and button triggers for explicit submission. Organizing inputs inside st.sidebar keeps the main canvas clean for ranked results, expandable document cards, and dataset charts. Using st.columns presents KPI metrics such as total documents, categories, and top BM25 score cleanly side by side.",
            "streamlit; widgets; sidebar; layout; columns",
        ),
        (
            "Displaying Ranked Tables and Charts in Streamlit",
            "Search apps benefit from pairing human-readable expandable result cards with compact st.dataframe summary tables that users can sort and inspect. Streamlit integrates cleanly with Matplotlib, Seaborn, and Altair so exploratory charts—such as category distribution bar charts or score histograms—render directly inside the dashboard. Clear axis labels, sorted bars, and concise captions turn raw data into compelling visual stories.",
            "streamlit; dataframe; charts; matplotlib; visualization",
        ),
        (
            "Managing Interactive State with st.session_state",
            "Local Python variables reset on every Streamlit rerun, so persistent UI data like recent search history, active filters, or feedback ratings should live in st.session_state. Checking keys cleanly before initializing prevents overwriting user choices accidentally. Using st.form batches multiple input changes together so the script reruns only when the user clicks Submit.",
            "streamlit; session_state; forms; state; interactivity",
        ),
        (
            "Connecting Streamlit to Local Modules Versus FastAPI",
            "Early prototypes often import src/ ingestion and Haystack retrieval functions directly inside app.py for simplicity and single-command startup. As applications grow toward multi-user deployment, Streamlit can act as a thin client calling a separate FastAPI backend over HTTP. Cleanly isolating retrieval logic inside src/ lets teams make that architectural transition without duplicating business code.",
            "streamlit; architecture; fastapi; thin client; modularity",
        ),
        (
            "Empty States, Loading Spinners, and Error Banners",
            "Thoughtful UI feedback differentiates polished apps from brittle scripts. Wrapping retrieval calls in st.spinner communicates progress, while st.warning and st.error surface empty queries, missing dataset files, or zero-hit results gracefully without dumping raw tracebacks. Providing one or two clickable sample queries helps reviewers test the search interface immediately on first launch.",
            "streamlit; ux; spinner; error handling; empty state",
        ),
        (
            "Page Configuration and Clean Visual Hierarchy",
            "Calling st.set_page_config at the top of app.py configures the browser tab title, optional icon, and wide layout mode for dashboards displaying tables beside charts. Consistent section headings, short descriptive captions, and st.divider separators improve scannability during live internship demonstrations. Keep visual styling uncluttered so retrieved document evidence remains the clear focal point.",
            "streamlit; page_config; layout; wide mode; hierarchy",
        ),
        (
            "Headless Startup Checks and Port Management",
            "When verifying a Streamlit app automatically inside scripts or CI, launching with --server.headless true suppresses interactive email prompts and browser auto-open dialogs. Probing the chosen localhost port and stopping the process cleanly afterward verifies startup health without leaving stray background servers running. Documenting the exact launch command inside README.md ensures reviewers can reproduce the UI effortlessly.",
            "streamlit; headless; port; verification; startup",
        ),
        (
            "Download Buttons and Exporting Search Results",
            "Adding st.download_button lets analysts export filtered search results or scoring diagnostics straight to CSV or JSON from the browser. Caching serialized CSV bytes keeps export rendering responsive even on larger result sets. Exportable outputs connect interactive exploration cleanly back into written reports and spreadsheet reviews.",
            "streamlit; download; export; csv; reporting",
        ),
        (
            "File Uploader Widgets for Interactive Ingestion",
            "Streamlit's st.file_uploader accepts CSV or PDF files directly through the browser so users can test search pipelines on custom documents. Always validate file extension, schema columns, and maximum size before feeding uploaded bytes into parsing code. Showing a preview of extracted row counts confirms ingestion worked accurately before re-indexing.",
            "streamlit; file_uploader; ingestion; validation; preview",
        ),
        (
            "Highlighting Document Metadata and Provenance Badges",
            "Showing clear metadata—document ID, category, source provenance, and matched keywords—alongside each BM25 score helps users judge trustworthiness at a glance. Displaying explicit synthetic/curated provenance captions prevents confusion between educational sample data and live external documents. Transparent badges echo responsible AI visualization practices.",
            "streamlit; metadata; provenance; badges; transparency",
        ),
        (
            "Responsive Charts and Readable Figure Sizing",
            "Charts embedded via st.pyplot should set balanced figure dimensions, rotate crowded category labels or use horizontal bar charts, and call tight_layout to prevent clipped text. Passing use_container_width=True ensures DataFrames and native charts adapt gracefully across laptop displays and wide monitors. Closing Matplotlib figures after rendering avoids gradual memory growth across repeated reruns.",
            "streamlit; matplotlib; responsive; tight_layout; memory",
        ),
        (
            "Separating Business Logic From app.py",
            "A common beginner mistake in Streamlit projects is stuffing file loading, regex cleaning, feature math, and Haystack indexing directly inside one monolithic app.py script. Keeping app.py strictly focused on layout, inputs, and rendering—while importing reusable logic from src/—keeps code readable, testable, and reusable across notebooks and FastAPI routes.",
            "streamlit; clean code; modularity; src; maintainability",
        ),
        (
            "Capturing Authentic Screenshots for Project Reports",
            "Internship deliverables often require visual proof of a running application such as docs/week1_output.png. Genuine screenshots captured from the live Streamlit browser session—displaying a real query, retrieved titles, BM25 scores, and dataset summary—communicate progress clearly and honestly. Always verify that figures reflect the current dataset rather than stale placeholder text.",
            "streamlit; screenshot; docs; deliverable; reporting",
        ),
    ],
    "Data preprocessing": [
        (
            "Auditing Raw Datasets Before Modeling",
            "Every reliable ML project begins with a structured data audit checking row counts, column names, data types, missing value percentages, duplicate records, and unexpected values. Inspecting real sample rows catches subtle problems such as encoding artifacts, stray whitespace, or mislabeled categories before they silently corrupt downstream features. Recording baseline audit counts establishes transparent before-and-after cleaning traceability.",
            "data preprocessing; audit; schema; missing values; duplicates",
        ),
        (
            "Strategies for Handling Missing Text and Metadata",
            "Not all missing values deserve identical treatment. Records missing essential target or document content fields usually cannot be repaired honestly and should be dropped (never inventing missing relevance labels). Optional metadata like source or keywords can receive explicit fallback values such as 'Unknown' or empty strings so valuable document content stays searchable while preserving honest provenance flags.",
            "data preprocessing; missing values; dropna; imputation; metadata",
        ),
        (
            "Median Versus Mean Imputation for Numeric Features",
            "Numeric feature columns occasionally contain NaN values due to parsing edge cases or empty-text divisions. Mean imputation is sensitive to skewed outliers—such as a single huge document inflating average word count—whereas median imputation remains robust on skewed distributions. In ML pipelines, always compute imputation medians strictly from training folds and apply those learned medians to validation and test splits.",
            "data preprocessing; median imputation; mean; outliers; sklearn",
        ),
        (
            "Text Cleaning and Whitespace Normalization",
            "Raw documents scraped from PDFs, CSVs, or HTML frequently carry double spaces, stray tabs, non-breaking spaces, broken line wraps, and inconsistent casing. Careful normalization trims leading and trailing spaces, collapses repeated whitespace, and removes non-printable control characters while retaining meaningful technical punctuation such as hyphens, version dots, and acronyms. Clean text yields more reliable word counts and sharper BM25 matching.",
            "data preprocessing; text cleaning; whitespace; normalization; pdf",
        ),
        (
            "Detecting and Removing Duplicate Records",
            "Duplicate records inflate apparent dataset size, bias category counts, distort BM25 IDF weights, and cause catastrophic train-test leakage if identical documents land in opposite splits. Deduplication should check both duplicate identifiers (document_id) and duplicate normalized content text. Logging exact counts before and after removal proves dataset integrity clearly during code reviews.",
            "data preprocessing; duplicates; deduplication; leakage; integrity",
        ),
        (
            "Feature Engineering for Document and Query-Document Signals",
            "Raw text alone cannot be fed straight into tabular scikit-learn models, so feature engineering converts text and search interactions into informative numeric signals. Document features capture length and lexical richness (word count, character count, average word length, unique word ratio, keyword count), while query-document features capture relevance alignment (query length, token overlap, Jaccard similarity, BM25 score). Thoughtful features often lift accuracy more than swapping classifiers.",
            "data preprocessing; feature engineering; token overlap; jaccard; bm25",
        ),
        (
            "Unique Word Ratio and Lexical Richness",
            "Unique word ratio—also called type-token ratio—divides the number of distinct lowercased tokens by total token count. Focused, terminology-dense technical notes tend to exhibit higher ratios, whereas repetitive boilerplate or copy-pasted text pulls the ratio downward. Because very short texts naturally yield ratios near 1.0, interpreting unique word ratio alongside raw word count avoids misleading conclusions.",
            "data preprocessing; lexical richness; type-token ratio; unique words; eda",
        ),
        (
            "StandardScaler for Zero-Mean Unit-Variance Features",
            "StandardScaler transforms each numeric feature by subtracting its mean and dividing by its standard deviation, centering values around zero with unit variance. It works well for algorithms sensitive to feature scale—such as logistic regression, SVMs, kNN, and neural networks—and preserves outlier visibility without hard clipping. During model evaluation, StandardScaler must be fit strictly on training data to prevent leakage.",
            "data preprocessing; standardscaler; z-score; scaling; sklearn",
        ),
        (
            "MinMaxScaler for Bounded Range Normalization",
            "MinMaxScaler linearly rescales each numeric feature into a fixed interval, typically [0, 1], using observed minimum and maximum values. It is intuitive for visual comparison across features and algorithms expecting bounded positive inputs. However, a single extreme outlier compresses all remaining normal observations into a tiny corner of [0, 1], so inspecting distributions before choosing MinMaxScaler is essential.",
            "data preprocessing; minmaxscaler; normalization; range; outliers",
        ),
        (
            "Separating Identifiers, Text, Features, and Labels",
            "Clean tabular ML workflows explicitly separate columns into four roles: identifiers/audit metadata (document_id, pair_id, source), raw text (title, content, query), numeric or categorical model inputs (engineered features), and targets (relevance_label). Never scale IDs, never feed label_rationale into training features, and never impute missing targets. Explicit column lists inside preprocessing modules prevent accidental feature leakage.",
            "data preprocessing; column separation; leakage; ids; targets",
        ),
        (
            "Encoding Categorical Metadata Safely",
            "Linear and neural models cannot consume string category names directly. One-hot encoding converts nominal categories such as 'FastAPI' or 'Streamlit' into binary indicator columns without inventing artificial numeric ordering. Setting handle_unknown='ignore' inside scikit-learn's OneHotEncoder guarantees inference pipelines will not crash if a fresh unseen category appears later.",
            "data preprocessing; encoding; one-hot; categorical; handle_unknown",
        ),
        (
            "Outlier Detection Using IQR and Distribution Plots",
            "Interquartile Range (IQR) analysis flags unusually extreme values lying below Q1 - 1.5*IQR or above Q3 + 1.5*IQR. Histograms and boxplots reveal whether outliers reflect corrupted parsing errors (which should be fixed or removed) or genuine long technical deep-dive articles (which should be retained and chunked properly). Always inspect outliers in context rather than deleting valid tail observations blindly.",
            "data preprocessing; outliers; iqr; boxplot; histogram",
        ),
        (
            "Skewness and Log Transformations",
            "Document lengths, keyword counts, and BM25 scores often display right-skewed distributions with many moderate items and a few large tails. Applying log1p compresses extreme right tails while mapping zero safely to zero, improving symmetry for linear models and visualizations. Comparing before-and-after histograms verifies whether transformation genuinely helps downstream modeling.",
            "data preprocessing; skewness; log1p; distribution; transform",
        ),
        (
            "Building Reusable End-to-End Preprocessing Pipelines",
            "Moving cleaning and feature logic out of exploratory notebooks into a dedicated module such as preprocessing/pipeline.py eliminates duplicated code and silent notebook execution-order bugs. A single entry-point function—preprocess_pipeline(csv_path)—validates schemas, cleans text, computes features deterministically, and returns a clean DataFrame ready for EDA, Haystack indexing, or train/test splitting. Reusability turns experiments into dependable engineering assets.",
            "data preprocessing; pipeline; modular; reproducible; engineering",
        ),
        (
            "Train-Only Preprocessing to Preserve Honest Evaluation",
            "Any statistic learned from data—imputation medians, scaler means and standard deviations, TF-IDF vocabularies, or category encoders—must be estimated exclusively on the training partition inside each cross-validation fold. Exploratory globally scaled CSVs (such as data/scaled_dataset.csv) are strictly educational visuals and must never be fed into final model evaluation. Strict fold isolation guarantees trustworthy, unbiased metrics.",
            "data preprocessing; train-only; cross-validation; leakage; scaler",
        ),
    ],
    "Model evaluation": [
        (
            "Why Accuracy Fails on Imbalanced Classification",
            "If 90 percent of query-document pairs are irrelevant, a trivial dummy classifier predicting 'irrelevant' for every pair achieves 90 percent accuracy while returning zero useful documents. Accuracy masks complete failure on the minority positive class that users actually care about. Imbalanced retrieval and scoring tasks should prioritize precision, recall, F1-score, ROC-AUC, PR-AUC, and ranking metrics instead.",
            "model evaluation; accuracy; imbalance; dummy baseline; metrics",
        ),
        (
            "Confusion Matrix Anatomy: TP, FP, TN, and FN",
            "A binary confusion matrix breaks predictions into four transparent counts: True Positives (relevant documents ranked relevant), False Positives (irrelevant noise surfaced falsely), True Negatives (irrelevant items correctly suppressed), and False Negatives (relevant answers missed). Inspecting exact error counts illuminates whether a system suffers mostly from false alarms or missed evidence, guiding targeted feature or threshold improvements.",
            "model evaluation; confusion matrix; tp; fp; fn",
        ),
        (
            "Precision, Recall, and F1-Score",
            "Precision asks: of all items predicted relevant, what share truly are? Recall asks: of all truly relevant items, what share did the model find? The F1-score computes their harmonic mean, penalizing extreme imbalance between precision and recall much more sharply than a plain average. Reporting all three together clarifies exact operating tradeoffs clearly.",
            "model evaluation; precision; recall; f1-score; harmonic mean",
        ),
        (
            "ROC-AUC Versus Precision-Recall AUC",
            "ROC-AUC summarizes the tradeoff between true positive rate and false positive rate across all decision thresholds and stays invariant to class priors. Precision-Recall AUC focuses directly on positive-class retrieval quality and exposes weaknesses on heavily imbalanced datasets where abundant true negatives make ROC curves look deceptively optimistic. Evaluating both curves gives a fuller picture of scoring separation.",
            "model evaluation; roc-auc; pr-auc; threshold; imbalance",
        ),
        (
            "Train, Validation, and Test Split Hygiene",
            "Partitioning data into train, validation, and held-out test sets separates learning, hyperparameter selection, and final unbiased reporting. In query-document relevance datasets, splitting by query_id using GroupShuffleSplit or GroupKFold prevents the same query's patterns from leaking across train and test splits. Touch the final test set only once after design choices are locked.",
            "model evaluation; train-val-test; groupkfold; split; unbiased",
        ),
        (
            "Stratified K-Fold Cross-Validation",
            "K-fold cross-validation trains and evaluates a model k separate times on rotating validation folds, averaging scores and reporting standard deviation to capture variance across small datasets. Stratified variants preserve the exact positive-to-negative class ratio inside every fold, preventing unstable folds lacking rare labels. Reporting mean ± std is far more trustworthy than quoting a single lucky split.",
            "model evaluation; cross-validation; stratified k-fold; variance; std",
        ),
        (
            "Probability Calibration and Brier Score",
            "A model with strong ranking AUC can still output overconfident raw probabilities (for instance predicting 0.95 when true accuracy is 0.65). Reliability diagrams compare predicted probabilities against observed positive frequencies, while the Brier score measures mean squared probability error. Calibrated probabilities allow meaningful score thresholds and downstream confidence warnings in search UIs.",
            "model evaluation; calibration; brier score; reliability diagram; probabilities",
        ),
        (
            "Establishing Simple Baselines First",
            "Before investing time in complex ensembles or neural networks, always benchmark simple interpretable baselines: a dummy majority-class predictor for scoring, pure BM25 for retrieval, and logistic regression on minimal features. Strong baselines expose subtle bugs immediately and measure honestly how much incremental value added complexity delivers. Never claim success without comparing against a clear baseline.",
            "model evaluation; baseline; dummy classifier; bm25; comparison",
        ),
        (
            "Threshold Tuning for Business Tradeoffs",
            "Classification models emit continuous scores in [0, 1] that are typically converted to binary labels at a default 0.50 cutoff. Yet optimal thresholds depend on application goals: high-stakes legal search favors lowering the cutoff to maximize recall, whereas concise mobile snippets favor raising the cutoff to keep precision tight. Tune thresholds only on validation folds—never on the final test set.",
            "model evaluation; threshold tuning; precision-recall; cutoff; validation",
        ),
        (
            "Error Analysis on Worst False Positives and Negatives",
            "Aggregate metrics summarize overall health, but inspecting actual misclassified query-document pairs unlocks actionable engineering insight. Reading top false positives reveals misleading keyword overlap or missing negation handling, while inspecting false negatives highlights synonym gaps or truncated document chunks. Systematic error analysis guides the next high-leverage feature or corpus fix.",
            "model evaluation; error analysis; false positives; false negatives; debugging",
        ),
        (
            "Feature Importance and Permutation Checks",
            "Tree-based Gini importances favor high-cardinality continuous features and can misrepresent true predictive value on correlated columns. Permutation importance measures how much a validation metric drops when each feature's values are randomly shuffled, applying cleanly to any model family. Checking importances also helps detect suspiciously dominant features that might signal accidental target leakage.",
            "model evaluation; feature importance; permutation; leakage; diagnostics",
        ),
        (
            "Ranking Metrics Summary: Hit Rate, MRR, and NDCG",
            "Binary classification metrics ignore ordering, whereas search users examine rank 1 far more carefully than rank 10. Hit Rate@k checks whether at least one relevant item appears inside the top k; MRR rewards pushing the first relevant hit higher; NDCG@k rewards placing all relevant items as near the top as possible. Pairing ranking metrics with classification diagnostics captures both scoring accuracy and real search usefulness.",
            "model evaluation; hit rate; mrr; ndcg; ranking metrics",
        ),
        (
            "Reproducibility: Random Seeds and Saved Artifacts",
            "Reproducible experiments fix random seeds across splits, sampling, and stochastic models, record exact Python and package versions, and persist evaluation metrics as structured JSON or CSV files under outputs/metrics/. Never round away unflattering variance or overwrite prior experiment logs without version labels. Honest reproducibility builds credibility across internship reviews and team handoffs.",
            "model evaluation; reproducibility; random seed; json; experiment tracking",
        ),
        (
            "Learning Curves for Diagnosing Data Hunger",
            "Plotting training and validation scores against increasing training-set size distinguishes data-limited problems from capacity-limited ones. A wide persistent gap between high training score and lower validation score indicates overfitting needing regularization or more data; two low converging curves indicate underfitting needing stronger features or a more expressive model. Learning curves replace guesswork with clear diagnostic evidence.",
            "model evaluation; learning curve; overfitting; underfitting; diagnostics",
        ),
        (
            "Statistical Significance and Honest Reporting",
            "On modest datasets of a few hundred pairs, a 0.01 difference in F1 or NDCG can easily arise purely from random split variance. Reporting confidence intervals or fold-level standard deviations alongside exact sample sizes prevents over-interpreting noisy gains. Honest, transparent reporting—stating limitations plainly and never fabricating metrics—is the cornerstone of trustworthy ML engineering.",
            "model evaluation; statistical significance; variance; honesty; reporting",
        ),
    ],
}

# Realistic optional metadata omissions on a small documented subset of records
# (no missing document content, no duplicate IDs, zero fabricated corruption).
MISSING_SOURCE_INDICES = {17, 62, 118, 155}      # 4 records missing optional `source`
MISSING_KEYWORDS_INDICES = {8, 44, 79, 131, 169}  # 5 records missing optional `keywords`

# 36 realistic queries (3 per category × 12 categories).
# Each tuple: (category, query_text, relevant_title_indices_in_category, hard_neg_category, hard_neg_indices)
# For each query we build 10 labeled pairs:
#   - 4 relevant (label=1): 4 matching docs within the target category (curated by concept)
#   - 3 hard negatives (label=0): 3 related-but-non-matching docs from an adjacent category
#   - 3 easy negatives (label=0): 3 unrelated docs from distant categories
QUERY_SPECS: List[Tuple[str, str, List[int], str, List[int]]] = [
    # Python programming (3)
    ("Python programming", "memory efficient python generator expressions and iterators", [0, 9, 7, 12], "Data preprocessing", [0, 3, 7]),
    ("Python programming", "python type hints static analysis and dataclasses", [1, 7, 12, 6], "FastAPI", [0, 1, 11]),
    ("Python programming", "resource cleanup context manager exceptions and logging", [2, 6, 13, 3], "FastAPI", [9, 13, 4]),
    # Artificial intelligence (3)
    ("Artificial intelligence", "ai hallucinations grounding and safety guardrails", [6, 4, 9, 12], "Retrieval-Augmented Generation", [0, 4, 5]),
    ("Artificial intelligence", "explainable ai bias fairness and human review", [5, 7, 4, 12], "Model evaluation", [0, 10, 14]),
    ("Artificial intelligence", "local edge ai inference on laptop gpu", [8, 11, 13, 1], "Deep learning", [9, 12, 6]),
    # Machine learning (3)
    ("Machine learning", "handling class imbalance smote and data leakage", [8, 9, 12, 11], "Data preprocessing", [1, 14, 9]),
    ("Machine learning", "random forest gradient boosting and decision trees", [3, 4, 1, 7], "Model evaluation", [10, 13, 7]),
    ("Machine learning", "scikit-learn pipeline serialization and hyperparameter tuning", [12, 13, 11, 9], "Data preprocessing", [13, 14, 2]),
    # Deep learning (3)
    ("Deep learning", "transformer self-attention backpropagation and activation functions", [1, 0, 2, 3], "Natural language processing", [0, 6, 14]),
    ("Deep learning", "bi-encoder dense embeddings versus cross-encoder reranking", [7, 8, 4, 6], "Haystack", [9, 10, 3]),
    ("Deep learning", "gpu vram mixed precision and model quantization", [9, 12, 6, 5], "Artificial intelligence", [8, 1, 11]),
    # Natural language processing (3)
    ("Natural language processing", "tokenization subword bpe stemming and lemmatization", [0, 3, 2, 1], "Data preprocessing", [3, 6, 4]),
    ("Natural language processing", "tf-idf sparse vectors jaccard and cosine similarity", [4, 10, 5, 7], "Information retrieval", [0, 6, 1]),
    ("Natural language processing", "contextual embeddings sentence splitting and lexical limits", [6, 13, 14, 8], "Deep learning", [7, 1, 10]),
    # Haystack (3)
    ("Haystack", "haystack inmemorydocumentstore and bm25 retriever pipeline", [0, 2, 3, 4], "Information retrieval", [0, 1, 14]),
    ("Haystack", "document chunking metadata filtering and duplicate policies", [5, 6, 11, 1], "Data preprocessing", [4, 1, 9]),
    ("Haystack", "haystack hybrid retrieval custom components and reranking", [9, 7, 10, 13], "Retrieval-Augmented Generation", [7, 9, 1]),
    # Information retrieval (3)
    ("Information retrieval", "okapi bm25 formula inverted index and passage retrieval", [0, 1, 12, 14], "Haystack", [3, 2, 8]),
    ("Information retrieval", "precision@k recall@k mrr and ndcg ranking evaluation", [2, 3, 4, 13], "Model evaluation", [2, 11, 3]),
    ("Information retrieval", "reciprocal rank fusion score normalization and hard negatives", [6, 9, 5, 11], "Data preprocessing", [7, 8, 12]),
    # Retrieval-Augmented Generation (3)
    ("Retrieval-Augmented Generation", "rag pipeline chunk size overlap and source citations", [0, 1, 2, 4], "Haystack", [5, 0, 8]),
    ("Retrieval-Augmented Generation", "evaluating rag faithfulness unanswerable queries and failures", [6, 5, 13, 3], "Model evaluation", [9, 14, 7]),
    ("Retrieval-Augmented Generation", "hybrid rag query rewriting and local offline rag", [7, 8, 11, 9], "Information retrieval", [5, 6, 12]),
    # FastAPI (3)
    ("FastAPI", "fastapi pydantic validation swagger docs and uvicorn", [0, 1, 2, 14], "Python programming", [1, 8, 11]),
    ("FastAPI", "fastapi dependency injection file uploads and cors", [3, 5, 7, 4], "Streamlit", [10, 5, 1]),
    ("FastAPI", "testing fastapi routes with testclient and middleware", [8, 9, 13, 10], "Python programming", [14, 6, 13]),
    # Streamlit (3)
    ("Streamlit", "streamlit caching cache_resource sidebar and layout", [0, 1, 2, 7], "FastAPI", [3, 0, 4]),
    ("Streamlit", "streamlit dataframe charts session_state and forms", [3, 4, 12, 9], "Data preprocessing", [11, 12, 5]),
    ("Streamlit", "streamlit headless startup verification and modular app", [8, 13, 6, 5], "Python programming", [5, 12, 14]),
    # Data preprocessing (3)
    ("Data preprocessing", "missing values median imputation and deduplication audit", [0, 1, 2, 4], "Machine learning", [9, 12, 8]),
    ("Data preprocessing", "feature engineering unique word ratio and outlier detection", [5, 6, 11, 12], "Natural language processing", [10, 4, 7]),
    ("Data preprocessing", "standardscaler minmaxscaler encoding and train-only pipeline", [7, 8, 10, 14], "Machine learning", [12, 5, 9]),
    # Model evaluation (3)
    ("Model evaluation", "confusion matrix precision recall f1 and imbalanced accuracy", [0, 1, 2, 3], "Machine learning", [8, 2, 10]),
    ("Model evaluation", "stratified k-fold cross-validation group split and calibration", [4, 5, 6, 12], "Data preprocessing", [14, 9, 0]),
    ("Model evaluation", "error analysis permutation importance and learning curves", [9, 10, 13, 7], "Artificial intelligence", [5, 7, 12]),
]


def build_documents_dataframe() -> pd.DataFrame:
    """Assemble the 180-row synthetic technical knowledge base DataFrame."""
    rows: List[Dict[str, str]] = []
    idx = 0
    for category, entries in DOCUMENTS_BY_CATEGORY.items():
        for title, content, keywords in entries:
            idx += 1
            doc_id = f"DOC_{idx:03d}"
            rows.append(
                {
                    "document_id": doc_id,
                    "title": title,
                    "content": content,
                    "category": category,
                    "source": "" if idx in MISSING_SOURCE_INDICES else SOURCE_LABEL,
                    "keywords": "" if idx in MISSING_KEYWORDS_INDICES else keywords,
                }
            )
    return pd.DataFrame(rows)


def build_relevance_pairs(docs_df: pd.DataFrame) -> pd.DataFrame:
    """Construct 360 curated query-document pairs (4 relevant, 3 hard neg, 3 easy neg per query)."""
    categories = list(DOCUMENTS_BY_CATEGORY.keys())
    cat_to_doc_ids: Dict[str, List[str]] = {
        cat: docs_df.loc[docs_df["category"] == cat, "document_id"].tolist()
        for cat in categories
    }

    rows: List[Dict[str, object]] = []
    pair_idx = 0

    for q_idx, (cat, query_text, rel_indices, hard_neg_cat, hard_neg_indices) in enumerate(
        QUERY_SPECS, start=1
    ):
        query_id = f"Q_{q_idx:03d}"

        # 4 relevant documents (same category, curated to match query concepts)
        for rel_i in rel_indices:
            pair_idx += 1
            doc_id = cat_to_doc_ids[cat][rel_i]
            rows.append(
                {
                    "pair_id": f"PAIR_{pair_idx:03d}",
                    "query_id": query_id,
                    "query": query_text,
                    "document_id": doc_id,
                    "relevance_label": 1,
                    "label_rationale": f"relevant_curated_match ({cat})",
                }
            )

        # 3 hard negatives (adjacent category with related terminology)
        for hn_i in hard_neg_indices:
            pair_idx += 1
            doc_id = cat_to_doc_ids[hard_neg_cat][hn_i]
            rows.append(
                {
                    "pair_id": f"PAIR_{pair_idx:03d}",
                    "query_id": query_id,
                    "query": query_text,
                    "document_id": doc_id,
                    "relevance_label": 0,
                    "label_rationale": f"hard_negative_adjacent_topic ({hard_neg_cat})",
                }
            )

        # 3 easy negatives (deterministic distant categories, excluding target & hard_neg)
        distant_cats = [c for c in categories if c not in (cat, hard_neg_cat)]
        for offset in range(3):
            pair_idx += 1
            easy_cat = distant_cats[(q_idx * 2 + offset * 3) % len(distant_cats)]
            easy_doc_idx = (q_idx + offset * 5) % len(cat_to_doc_ids[easy_cat])
            doc_id = cat_to_doc_ids[easy_cat][easy_doc_idx]
            rows.append(
                {
                    "pair_id": f"PAIR_{pair_idx:03d}",
                    "query_id": query_id,
                    "query": query_text,
                    "document_id": doc_id,
                    "relevance_label": 0,
                    "label_rationale": f"easy_negative_unrelated_topic ({easy_cat})",
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    docs_df = build_documents_dataframe()
    assert len(docs_df) == 180, f"Expected 180 documents, got {len(docs_df)}"
    assert docs_df["document_id"].nunique() == 180, "Duplicate document_ids detected!"
    assert docs_df["title"].nunique() == 180, "Duplicate titles detected!"
    assert docs_df["content"].nunique() == 180, "Duplicate contents detected!"

    pairs_df = build_relevance_pairs(docs_df)
    assert len(pairs_df) == 360, f"Expected 360 relevance pairs, got {len(pairs_df)}"
    assert pairs_df.duplicated(subset=["query_id", "document_id"]).sum() == 0, (
        "Duplicate (query_id, document_id) pairs detected!"
    )
    assert set(pairs_df["relevance_label"].unique()) == {0, 1}, (
        "Expected binary relevance labels {0, 1}!"
    )

    sample_path = DATA_DIR / "sample_dataset.csv"
    pairs_path = DATA_DIR / "relevance_pairs.csv"

    docs_df.to_csv(sample_path, index=False, encoding="utf-8")
    pairs_df.to_csv(pairs_path, index=False, encoding="utf-8")

    print(f"Saved {len(docs_df)} documents to {sample_path}")
    print(f"  Categories: {docs_df['category'].nunique()}")
    print(f"  Blank sources: {(docs_df['source'] == '').sum()}")
    print(f"  Blank keywords: {(docs_df['keywords'] == '').sum()}")
    print(f"Saved {len(pairs_df)} query-document pairs to {pairs_path}")
    print(
        f"  Label counts: {pairs_df['relevance_label'].value_counts().sort_index().to_dict()}"
    )


if __name__ == "__main__":
    main()
